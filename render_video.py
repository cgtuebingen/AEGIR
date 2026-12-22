#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr
#

import copy
import os
import subprocess
from argparse import ArgumentParser
from os import makedirs

import mitsuba
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render_ir as render
from scene import Scene
from train import compute_room_scale
from utils.general_utils import safe_state
from utils.mesh_extraction import resolve_mesh_tracer

mitsuba.set_variant('cuda_ad_rgb')


def create_video_from_frames(frame_dir, output_filename="video.mp4", fps=30):
    """Stitch numbered `%05d.png` frames in `frame_dir` into an MP4 with FFmpeg."""
    output_path = os.path.join(frame_dir, output_filename)

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(frame_dir, "%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        output_path,
    ]

    try:
        subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
        print(f" -> Video saved: {output_path}")
    except FileNotFoundError:
        print(" -> Warning: FFmpeg not found. Please install FFmpeg to stitch videos automatically.")
    except subprocess.CalledProcessError:
        print(f" -> Warning: FFmpeg failed while processing {frame_dir}.")


def generate_smooth_trajectory(c2w_keyframes, num_frames=300):
    """Interpolate [N, 4, 4] camera-to-world keyframes into [num_frames, 4, 4] poses.

    Translations follow a natural cubic spline, rotations are slerped.
    """
    if torch.is_tensor(c2w_keyframes):
        c2w_keyframes = c2w_keyframes.detach().cpu().numpy()

    N = len(c2w_keyframes)
    if N < 2:
        raise ValueError("At least 2 keyframes are required to generate a trajectory.")

    translations = c2w_keyframes[:, :3, 3]
    rot_matrices = c2w_keyframes[:, :3, :3]
    rotations = R.from_matrix(rot_matrices)

    key_times = np.linspace(0, 1, N)
    eval_times = np.linspace(0, 1, num_frames)

    cs = CubicSpline(key_times, translations, bc_type='natural')
    smooth_translations = cs(eval_times)

    slerp = Slerp(key_times, rotations)
    smooth_rotations = slerp(eval_times).as_matrix()

    smooth_c2w = np.zeros((num_frames, 4, 4))
    smooth_c2w[:, 3, 3] = 1.0
    smooth_c2w[:, :3, :3] = smooth_rotations
    smooth_c2w[:, :3, 3] = smooth_translations
    return smooth_c2w


def render_trajectory(model_path, name, iteration, base_cam, smooth_c2ws, gaussians, pipeline, background):
    """Render each pose of `smooth_c2ws` with the intrinsics of `base_cam` and stitch one MP4 per buffer."""
    path_prefix = os.path.join(model_path, name, f"trajectory_{iteration}")

    keys = ["render", "diffuse", "specular", "roughness", "metallic", "base_color",
            "rend_normal", "visibility", "light_direct", "light_indirect"]

    for key in keys:
        makedirs(os.path.join(path_prefix, key), exist_ok=True)

    scene_scale = compute_room_scale(gaussians.get_xyz)
    denoiser = mitsuba.OptixDenoiser((base_cam.image_width, base_cam.image_height))

    for idx, c2w in enumerate(tqdm(smooth_c2ws, desc="Rendering cinematic trajectory")):
        cam = copy.deepcopy(base_cam)

        # Cameras store the transposed world-to-camera matrix.
        w2c = np.linalg.inv(c2w)
        w2c_tensor = torch.tensor(w2c, dtype=torch.float32, device="cuda").transpose(0, 1)

        R_new = w2c[:3, :3]
        T_new = w2c[:3, 3]

        cam.R = torch.tensor(R_new, dtype=torch.float32, device='cuda')
        cam.T = torch.tensor(T_new, dtype=torch.float32, device='cuda')
        cam.world_view_transform = w2c_tensor
        cam.full_proj_transform = (w2c_tensor.unsqueeze(0).bmm(cam.projection_matrix.unsqueeze(0))).squeeze(0)
        cam.camera_center = torch.tensor(c2w[:3, 3], dtype=torch.float32, device="cuda")
        cam.c2w = cam.world_view_transform.transpose(0, 1).inverse()

        # Recompute the per-pixel world-space rays for the new pose.
        v, u = torch.meshgrid(torch.arange(cam.image_height, device='cuda'),
                              torch.arange(cam.image_width, device='cuda'), indexing="ij")

        focal_x = cam.image_width / (2 * np.tan(cam.FoVx * 0.5))
        focal_y = cam.image_height / (2 * np.tan(cam.FoVy * 0.5))

        rays_d_camera = torch.stack([(u - cam.image_width / 2 + 0.5) / focal_x,
                                     (v - cam.image_height / 2 + 0.5) / focal_y,
                                     torch.ones_like(u)], dim=-1).reshape(-1, 3)

        rays_d = rays_d_camera @ cam.world_view_transform[:3, :3].T

        cam.rays_d_unnormalized = rays_d
        cam.rays_d = F.normalize(rays_d, dim=-1)
        cam.rays_o = cam.camera_center[None].expand_as(cam.rays_d)
        cam.rays_d_hw = cam.rays_d.reshape(cam.image_height, cam.image_width, 3)
        cam.rays_d_hw_unnormalized = rays_d.reshape(cam.image_height, cam.image_width, 3)

        render_pkg = render(cam, gaussians, pipeline, background, scene_scale=scene_scale)

        for key in keys:
            if key not in render_pkg:
                continue

            out = render_pkg[key]
            # Normals are in [-1, 1]; remap to [0, 1] for saving.
            if 'normal' in key or 'position' in key:
                out = (out + 1) / 2
            if out.shape[0] == 1:
                out = out.repeat(3, 1, 1)

            out = torch.clamp(out, 0.0, 1.0)
            if 'render' in key:
                out = torch.from_numpy(denoiser(mitsuba.TensorXf(out.permute(1, 2, 0))).numpy()).permute(2, 0, 1)
            torchvision.utils.save_image(out, os.path.join(path_prefix, key, f"{idx:05d}.png"))

    print(f"\n[ITER {iteration}] Trajectory rendering complete. Saved to: {path_prefix}")

    print("\nStitching frames into MP4 videos...")
    for key in keys:
        key_dir = os.path.join(path_prefix, key)
        if os.path.exists(key_dir) and len(os.listdir(key_dir)) > 0:
            create_video_from_frames(key_dir, output_filename=f"{key}_video.mp4")


def render_sets(dataset: ModelParams, iteration: int, pipeline: PipelineParams, skip_train: bool, skip_test: bool, num_frames: int = 300):
    """Load a trained model and render a smooth camera path through its training views."""
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        # The emitter rho cap must be set before the emitters are built.
        if hasattr(pipeline, "sg_rho_max_softplus_pre"):
            gaussians.sg_rho_max_softplus_pre = pipeline.sg_rho_max_softplus_pre
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, skip_train=skip_train, skip_test=skip_test)
        # Visibility mesh for shadow and indirect rays.
        resolve_mesh_tracer(gaussians, scene=scene, pipe=pipeline)
        gaussians.env_map.update_pdf()

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        train_cams = scene.getTrainCameras()
        if len(train_cams) < 2:
            print("Not enough cameras found to generate a trajectory.")
            return

        # Up to 10 evenly spaced training views serve as keyframes.
        num_keyframes = min(10, len(train_cams))
        indices = np.linspace(0, len(train_cams) - 1, num_keyframes, dtype=int)

        c2w_list = []
        for idx in indices:
            # `world_view_transform` is the transposed world-to-camera matrix.
            w2c_transposed = train_cams[idx].world_view_transform
            w2c = w2c_transposed.transpose(0, 1).cpu().numpy()
            c2w_list.append(np.linalg.inv(w2c))

        print(f"Generating smooth path through {num_keyframes} keyframes...")

        # The default 300 frames give a 10-second clip at 30 fps.
        smooth_c2ws = generate_smooth_trajectory(np.stack(c2w_list), num_frames=num_frames)

        base_cam = train_cams[0]

        render_trajectory(dataset.model_path, "cinematic", scene.loaded_iter, base_cam, smooth_c2ws, gaussians, pipeline, background)


if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int)
    # Same flags as render.py; the path is built from the training cameras.
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no_save", default=False, action='store_true')
    parser.add_argument("--no_lpips", default=False, action='store_true')
    parser.add_argument("--num_frames", default=300, type=int, help="frames of the fly-through (30 fps)")
    args = get_combined_args(parser)
    print(f"Rendering Trajectory for {args.model_path}")

    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.num_frames)
