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

import json
import os
from argparse import ArgumentParser
from os import makedirs

import mitsuba
import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render_ir as render
from lpipsPyTorch import lpips
from scene import Scene
from train import compute_room_scale
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import ssim
from utils.mesh_extraction import resolve_mesh_tracer

mitsuba.set_variant('cuda_ad_rgb')


def render_set(model_path, name, iteration, views, gaussians, pipeline, background):
    """Render `views`, save the per-buffer PNGs and write PSNR/SSIM/LPIPS to `nvs_results.json`."""
    path_prefix = os.path.join(model_path, name, f"ours_{iteration}")
    gts_path = os.path.join(path_prefix, "gt")

    keys = ["render", "diffuse", "specular", "roughness", "metallic", "base_color",
            "rend_normal", "visibility", "light_direct", "light_indirect"]

    makedirs(gts_path, exist_ok=True)
    for key in keys:
        makedirs(os.path.join(path_prefix, key), exist_ok=True)

    denoiser = mitsuba.OptixDenoiser((views[0].image_width, views[0].image_height))

    psnr_avg = 0.0
    ssim_avg = 0.0
    lpips_avg = 0.0
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        scene_scale = compute_room_scale(gaussians.get_xyz)
        render_pkg = render(view, gaussians, pipeline, background, scene_scale=scene_scale)
        image = torch.clamp(render_pkg["render"], 0.0, 1.0)
        gt_image = torch.clamp(view.original_image.to("cuda"), 0.0, 1.0)

        psnr_avg += psnr(image, gt_image).mean().double().item()
        ssim_avg += ssim(image, gt_image).mean().double().item()
        if not args.no_lpips:
            lpips_avg += lpips(image, gt_image, net_type='vgg').mean().double().item()

        if args.no_save:
            continue

        torchvision.utils.save_image(gt_image, os.path.join(gts_path, f"{idx:05d}.png"))
        for key in keys:
            out = render_pkg[key]
            # Normals are in [-1, 1]; remap to [0, 1] for saving.
            if 'normal' in key or 'position' in key:
                out = (out + 1) / 2
            if out.shape[0] == 1:
                out = out.repeat(3, 1, 1)
            if view.mask is not None:
                out = out * view.mask.float().cuda()
            # Only the final render is denoised.
            if 'render' in key:
                out = torch.from_numpy(denoiser(mitsuba.TensorXf(out.permute(1, 2, 0))).numpy()).permute(2, 0, 1)
            torchvision.utils.save_image(out, os.path.join(path_prefix, key, f"{idx:05d}.png"))

    psnr_avg /= len(views)
    ssim_avg /= len(views)
    lpips_avg /= len(views)
    results_dict = {
        "psnr_avg": psnr_avg,
        "ssim_avg": ssim_avg,
        "lpips_avg": lpips_avg,
    }
    print(f"\n[ITER {iteration}] Evaluating {name} set: PSNR {psnr_avg} SSIM {ssim_avg} LPIPS {lpips_avg}")
    results_path = os.path.join(model_path, name, "nvs_results.json")
    with open(results_path, "w") as f:
        json.dump(results_dict, f, indent=4)
    print(f"Results saved to {results_path}")


def render_sets(dataset: ModelParams, iteration: int, pipeline: PipelineParams, skip_train: bool, skip_test: bool):
    """Load a trained model and render its train and/or test views."""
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

        if not skip_train:
            render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background)

        if not skip_test:
            # View i of the subset is frame i * stride of transforms_test.json.
            stride = max(1, int(getattr(render_sets, "test_stride", 1)))
            test_views = scene.getTestCameras()[::stride]
            # `test_stride.json` describes the images of this iteration folder and is read by
            # eval/eval_materials.py. It is removed before the images are overwritten and written
            # again once all of them are saved, so it never describes images of another run.
            meta_path = os.path.join(dataset.model_path, "test", f"ours_{scene.loaded_iter}", "test_stride.json")
            if not args.no_save and os.path.exists(meta_path):
                os.remove(meta_path)
            render_set(dataset.model_path, "test", scene.loaded_iter, test_views, gaussians, pipeline, background)
            if not args.no_save:
                with open(meta_path, "w") as f:
                    json.dump({"test_stride": stride, "n_views": len(test_views)}, f)


if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no_save", default=False, action='store_true')
    parser.add_argument("--no_lpips", default=False, action='store_true')
    parser.add_argument("--test_stride", default=1, type=int,
                        help="render every N-th test view only; 1 = all")
    args = get_combined_args(parser)
    print(f"Rendering {args.model_path}")

    safe_state(args.quiet)

    render_sets.test_stride = args.test_stride
    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test)
