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

import math
import os
from typing import NamedTuple

import cv2
import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from plyfile import PlyData

from utils.image_utils import load_envmap_hdr


def fibonacci_sphere_sampling(normals, sample_num, random_rotate=True):
    """Uniform Fibonacci hemisphere directions around each normal.

    Returns dirs [..., sample_num, 3] and the constant solid angle 2 pi as [..., sample_num, 1].
    """
    pre_shape = normals.shape[:-1]
    if len(pre_shape) > 1:
        normals = normals.reshape(-1, 3)
    delta = np.pi * (3.0 - np.sqrt(5.0))

    # Fibonacci spiral about +Z, kept at least 10 degrees above the horizon.
    idx = torch.arange(sample_num, dtype=torch.float, device='cuda')[None]
    z = (1 - 2 * idx / (2 * sample_num - 1)).clamp_min(np.sin(10 / 180 * np.pi))
    rad = torch.sqrt(1 - z ** 2)
    theta = delta * idx
    if random_rotate:
        theta = torch.rand(*pre_shape, 1, device='cuda') * 2 * np.pi + theta
    y = torch.cos(theta) * rad
    x = torch.sin(theta) * rad
    z_samples = torch.stack([x, y, z.expand_as(y)], dim=-2)

    # Rotate +Z onto each normal.
    rotation_matrix = rotation_between_z(normals)
    incident_dirs = rotation_matrix @ z_samples
    incident_dirs = F.normalize(incident_dirs, dim=-2).transpose(-1, -2)
    incident_areas = torch.ones_like(incident_dirs)[..., 0:1] * 2 * np.pi
    if len(pre_shape) > 1:
        incident_dirs = incident_dirs.reshape(*pre_shape, sample_num, 3)
        incident_areas = incident_areas.reshape(*pre_shape, sample_num, 1)
    return incident_dirs, incident_areas


def cosine_weighted_fibonacci_sampling(normals, sample_num, random_rotate=True):
    """Cosine-weighted Fibonacci hemisphere directions around each normal.

    Returns dirs [..., sample_num, 3] and their pdf cos(theta) / pi as [..., sample_num, 1].
    """
    pre_shape = normals.shape[:-1]
    if len(pre_shape) > 1:
        normals = normals.reshape(-1, 3)
    delta = np.pi * (3.0 - np.sqrt(5.0))

    idx = torch.arange(sample_num, dtype=torch.float, device=normals.device)[None]
    u = (idx + 0.5) / sample_num
    z = torch.sqrt(1.0 - u).clamp_min(1e-5)  # cos(theta)
    rad = torch.sqrt(u)

    theta = delta * idx
    if random_rotate:
        theta = torch.rand(normals.shape[0], 1, device=normals.device) * 2 * np.pi + theta

    y = torch.cos(theta) * rad
    x = torch.sin(theta) * rad
    z_samples = torch.stack([x, y, z.expand_as(y)], dim=-2)  # local frame, +Z is the normal

    rotation_matrix = rotation_between_z(normals)            # [N, 3, 3]
    incident_dirs = rotation_matrix @ z_samples              # [N, 3, sample_num]
    incident_dirs = F.normalize(incident_dirs, dim=-2).transpose(-1, -2)  # [N, sample_num, 3]

    pdf = z.expand_as(y).unsqueeze(-1) / np.pi

    if len(pre_shape) > 1:
        incident_dirs = incident_dirs.reshape(*pre_shape, sample_num, 3)
        pdf = pdf.reshape(*pre_shape, sample_num, 1)
    return incident_dirs, pdf


class BasicPointCloud(NamedTuple):
    """Point positions, colors and normals, [N, 3] each."""
    points: np.array
    colors: np.array
    normals: np.array


def geom_transform_points(points, transf_matrix):
    """Apply a transposed 4x4 transform to points [P, 3], with perspective division."""
    P, _ = points.shape
    ones = torch.ones(P, 1, dtype=points.dtype, device=points.device)
    points_hom = torch.cat([points, ones], dim=1)
    points_out = torch.matmul(points_hom, transf_matrix.unsqueeze(0))

    denom = points_out[..., 3:] + 0.0000001
    return (points_out[..., :3] / denom).squeeze(dim=0)


def getWorld2View(R, t):
    """4x4 world-to-camera matrix; `R` is stored transposed (camera-to-world rotation)."""
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return np.float32(Rt)


def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    """`getWorld2View` with the camera center translated and scaled."""
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)


def getProjectionMatrix(znear, zfar, fovX, fovY):
    """Perspective projection with a centered principal point, depth mapped to [0, 1]."""
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def getProjectionMatrixCorrect(znear, zfar, H, W, K):
    """Perspective projection using the principal point of the intrinsics `K`."""
    top = K[1, 2] / K[1, 1] * znear
    bottom = -(H - K[1, 2]) / K[1, 1] * znear
    right = K[0, 2] / K[0, 0] * znear
    left = -(W - K[0, 2]) / K[0, 0] * znear

    P = torch.zeros(4, 4)
    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def fov2focal(fov, pixels):
    """Focal length in pixels of a field of view in radians."""
    return pixels / (2 * math.tan(fov / 2))


def focal2fov(focal, pixels):
    """Field of view in radians of a focal length in pixels."""
    return 2 * math.atan(pixels / (2 * focal))


def rotation_between_z(vec):
    """Rotations [..., 3, 3] mapping +Z onto unit vectors `vec` [..., 3].

    Closed form from https://math.stackexchange.com/q/180418; -I when `vec` is -Z.
    """
    v1 = -vec[..., 1]
    v2 = vec[..., 0]
    v3 = torch.zeros_like(v1)
    v11 = v1 * v1
    v22 = v2 * v2
    v33 = v3 * v3
    v12 = v1 * v2
    v13 = v1 * v3
    v23 = v2 * v3
    cos_p_1 = (vec[..., 2] + 1).clamp_min(1e-7)
    R = torch.zeros(vec.shape[:-1] + (3, 3,), dtype=torch.float32, device="cuda")
    R[..., 0, 0] = 1 + (-v33 - v22) / cos_p_1
    R[..., 0, 1] = -v3 + v12 / cos_p_1
    R[..., 0, 2] = v2 + v13 / cos_p_1
    R[..., 1, 0] = v3 + v12 / cos_p_1
    R[..., 1, 1] = 1 + (-v33 - v11) / cos_p_1
    R[..., 1, 2] = -v1 + v23 / cos_p_1
    R[..., 2, 0] = -v2 + v13 / cos_p_1
    R[..., 2, 1] = v1 + v23 / cos_p_1
    R[..., 2, 2] = 1 + (-v22 - v11) / cos_p_1
    R = torch.where((vec[..., 2] + 1 > 0)[..., None, None], R,
                    -torch.eye(3, dtype=torch.float32, device="cuda").expand_as(R))
    return R


def rgb_to_srgb(img, clip=True):
    """Linear to sRGB transfer function for a numpy array or a tensor."""
    if isinstance(img, np.ndarray):
        img = np.where(img > 0.0031308, np.power(np.maximum(img, 0.0031308), 1.0 / 2.4) * 1.055 - 0.055, 12.92 * img)
        if clip:
            img = np.clip(img, 0.0, 1.0)
        return img
    elif isinstance(img, torch.Tensor):
        img = torch.where(img > 0.0031308, torch.pow(torch.max(img, torch.tensor(0.0031308)), 1.0 / 2.4) * 1.055 - 0.055, 12.92 * img)
        if clip:
            img = torch.clamp(img, 0.0, 1.0)
        return img
    else:
        raise TypeError("Unsupported input type. Supported types are numpy.ndarray and torch.Tensor.")


def srgb_to_rgb(img):
    """sRGB to linear transfer function for a numpy array or a tensor."""
    if isinstance(img, np.ndarray):
        return np.where(img <= 0.04045, img / 12.92, np.power((np.maximum(img, 0.04045) + 0.055) / 1.055, 2.4))
    elif isinstance(img, torch.Tensor):
        return torch.where(img <= 0.04045, img / 12.92, torch.pow((torch.max(img, torch.tensor(0.04045)) + 0.055) / 1.055, 2.4))
    else:
        raise TypeError("Unsupported input type. Supported types are numpy.ndarray and torch.Tensor.")


def get_envmap_sphere(envmap_path, radius=10.0, num_points=5000):
    """Plotly `Scatter3d` of an equirectangular panorama sampled on a Fibonacci sphere (Z up)."""
    if not envmap_path or not os.path.exists(envmap_path):
        print(f"Warning: Envmap not found at {envmap_path}, skipping background.")
        return None

    img = load_envmap_hdr(envmap_path)
    tex_data = np.array(Image.fromarray(img).resize((256, 128)))
    h, w, _ = tex_data.shape

    idx = np.arange(num_points, dtype=float)
    z = 1 - (2 * idx + 1) / num_points  # full sphere, z from 1 to -1
    r_xy = np.sqrt(1 - z ** 2) * radius
    z = z * radius

    delta = np.pi * (3.0 - 5.0 ** 0.5)  # golden angle
    theta = delta * idx
    # Same convention as `fibonacci_sphere_sampling`: x = sin(theta), y = cos(theta).
    x = np.sin(theta) * r_xy
    y = np.cos(theta) * r_xy

    # Equirectangular UV.
    u = (np.arctan2(y, x) / (2 * np.pi)) + 0.5
    v = np.arccos(np.clip(z / radius, -1.0, 1.0)) / np.pi

    px_u = (u * (w - 1)).astype(int)
    px_v = (v * (h - 1)).astype(int)
    colors = tex_data[px_v, px_u]

    colors_255 = np.clip(colors, 0, 255).astype(int)
    hex_colors = [f'rgb({c[0]},{c[1]},{c[2]})' for c in colors_255]

    return go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        marker=dict(size=5, color=hex_colors, opacity=0.4),
        name='Environment Background',
        hoverinfo='none',
    )


def visualize_virtual_light_sources(val_light, ply_path, envmap_path=None, output_path="val_visualization.html",
                                    ray_scale=0.5, max_points=150000, light_idx=None):
    """Write an interactive plotly HTML of the point cloud at `ply_path` and the emitters of `val_light`."""
    with torch.no_grad():
        params = val_light.get_params()
        pos, dirs, _, _, rgbs, _, _, _, scales, rots, _ = params

        pos = pos.cpu().numpy()
        rgbs = rgbs.cpu().numpy()
        scales = scales.cpu().numpy()
        rots = rots.cpu().numpy()
        if dirs is not None:
            dirs = dirs.cpu().numpy()

    if light_idx is not None:
        pos = pos[light_idx]
        rgbs = rgbs[light_idx]
        scales = scales[light_idx]
        rots = rots[light_idx]
        if dirs is not None:
            dirs = dirs[light_idx]

    # Double the emitter colors for display, capped at 1.
    val_display_colors = np.clip(rgbs * 2.0, 0, 1)
    val_hex_colors = [f'rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)})' for c in val_display_colors]

    print(f"\nLoading point cloud from {ply_path}...")
    try:
        plydata = PlyData.read(ply_path)

        pc_verts = np.stack((np.asarray(plydata.elements[0]["x"]),
                             np.asarray(plydata.elements[0]["y"]),
                             np.asarray(plydata.elements[0]["z"])), axis=1)

        if 'base_color_0' in plydata.elements[0].data.dtype.names:
            print("Detected PBR Base Color properties. Applying activation and visualizing Albedo...")
            bc = np.stack((np.asarray(plydata.elements[0]['base_color_0']),
                           np.asarray(plydata.elements[0]['base_color_1']),
                           np.asarray(plydata.elements[0]['base_color_2'])), axis=1)
            # Base-color activation of the Gaussian model: sigmoid mapped to [0.03, 0.80].
            bc = (1.0 / (1.0 + np.exp(-bc))) * 0.77 + 0.03
            rgb = np.clip(bc, 0.0, 1.0)

        elif 'f_dc_0' in plydata.elements[0].data.dtype.names:
            print("Base color not found. Falling back to Spherical Harmonics (f_dc)...")
            f_dc = np.stack((np.asarray(plydata.elements[0]['f_dc_0']),
                             np.asarray(plydata.elements[0]['f_dc_1']),
                             np.asarray(plydata.elements[0]['f_dc_2'])), axis=1)
            rgb = (f_dc * 0.28209) + 0.5  # SH DC coefficient to RGB
            rgb = np.clip(rgb, 0.0, 1.0)

        else:
            print("Warning: No color information found. Defaulting to gray.")
            rgb = np.full((pc_verts.shape[0], 3), 0.5)

    except Exception as e:
        print(f"Error loading PLY: {e}")
        return

    total_points = pc_verts.shape[0]
    if total_points > max_points:
        print(f"Downsampling from {total_points} to {max_points} points...")
        indices = np.random.choice(total_points, max_points, replace=False)
        pc_verts = pc_verts[indices]
        rgb = rgb[indices]

    rgb_255 = (rgb * 255).astype(np.uint8)
    pc_color_arg = [f'rgb({c[0]},{c[1]},{c[2]})' for c in rgb_255]

    data_traces = []

    # Optional background panorama sphere.
    if envmap_path:
        scene_max_dist = np.linalg.norm(pc_verts, axis=1).max() if len(pc_verts) > 0 else 5.0
        light_max_dist = np.linalg.norm(pos, axis=1).max() if len(pos) > 0 else 0.0
        bg_radius = max(scene_max_dist, light_max_dist) * 1.50

        try:
            env_trace = get_envmap_sphere(envmap_path, radius=bg_radius)
            if env_trace:
                data_traces.append(env_trace)
        except NameError:
            print("Warning: get_envmap_sphere not defined, skipping envmap visualization.")

    data_traces.append(go.Scatter3d(
        x=pc_verts[:, 0], y=pc_verts[:, 1], z=pc_verts[:, 2],
        mode='markers',
        marker=dict(size=1.5, color=pc_color_arg, opacity=0.9),
        name='Point Cloud',
    ))

    # One scaled, rotated and translated icosphere per emitter.
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    base_verts = sphere.vertices
    base_faces = sphere.faces

    print(f"Generating {len(pos)} emitter meshes...")
    for i in range(len(pos)):
        v = base_verts * scales[i]
        v = v @ rots[i].T
        v = v + pos[i]

        data_traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=base_faces[:, 0], j=base_faces[:, 1], k=base_faces[:, 2],
            color=val_hex_colors[i],
            opacity=0.9,
            name=f"Light {i}",
            showlegend=False,
        ))

    # Origin marker.
    data_traces.append(go.Scatter3d(
        x=[0], y=[0], z=[0], mode='markers',
        marker=dict(size=5, color='red', symbol='x'),
        name='Origin',
    ))

    no_axis_dict = dict(visible=False, showgrid=False, zeroline=False, showticklabels=False, showbackground=False)

    layout = go.Layout(
        title=dict(text="Scene Reconstruction + Area Emitters", font=dict(color="black")),
        scene=dict(aspectmode='data', xaxis=no_axis_dict, yaxis=no_axis_dict, zaxis=no_axis_dict, bgcolor='white'),
        paper_bgcolor='white',
        margin=dict(l=0, r=0, b=0, t=40),
        legend=dict(font=dict(color="black")),
    )

    fig = go.Figure(data=data_traces, layout=layout)
    print(f"Saving visualization to {output_path}...")
    fig.write_html(output_path)
    print("Done!")


def render_val_envmap(val_light, output_path="envmap.png", H=256, W=512, gamma=2.2, roughness=0.0, spp=1, device='cuda'):
    """Save a tone-mapped H x W panorama (Z up) of the radiance `val_light` sends to the origin.

    With `roughness > 0` and `spp > 1` the lookup directions are jittered and averaged.
    """
    # v = 0 is the top row (z = +1), v = 1 the bottom row (z = -1).
    v_range = torch.linspace(0, 1, H, device=device)
    u_range = torch.linspace(0, 1, W, device=device)
    grid_v, grid_u = torch.meshgrid(v_range, u_range, indexing='ij')

    # UV to unit direction: x = sin(theta), y = cos(theta), z = 1 - 2v.
    z = 1.0 - 2.0 * grid_v
    rad = torch.sqrt((1 - z ** 2).clamp(min=0))
    theta = grid_u * 2 * np.pi
    y = torch.cos(theta) * rad
    x = torch.sin(theta) * rad

    rays_d = torch.stack([x, y, z], dim=-1)
    rays_d_flat = rays_d.reshape(-1, 3).unsqueeze(1)  # [N, 1, 3]

    origin = torch.zeros(1, 3, device=device)
    accum_radiance = torch.zeros_like(rays_d_flat)

    with torch.no_grad():
        if roughness > 1e-4 and spp > 1:
            for i in range(spp):
                noise = torch.randn_like(rays_d_flat)
                sample_dirs = F.normalize(rays_d_flat + noise * roughness, dim=-1)
                rad = val_light(x=origin, l=sample_dirs)
                accum_radiance += rad
            radiance_flat = accum_radiance / spp
        else:
            dummy_r = torch.tensor([0.0], device=device)
            radiance_flat = val_light(x=origin, l=rays_d_flat, roughness=dummy_r)

    envmap_linear = radiance_flat.reshape(H, W, 3).cpu().numpy()
    # Reinhard tone mapping, then gamma.
    envmap_mapped = envmap_linear / (1.0 + envmap_linear)
    envmap_srgb = np.power(np.clip(envmap_mapped, 0, None), 1.0 / gamma)

    envmap_8bit = np.uint8(np.clip(envmap_srgb, 0, 1) * 255.0)
    cv2.imwrite(output_path, cv2.cvtColor(envmap_8bit, cv2.COLOR_RGB2BGR))
