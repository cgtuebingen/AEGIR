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

import os

import imageio.v2 as imageio
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch


def mse(img1, img2):
    """Per-image MSE, shape [B, 1]."""
    return ((img1 - img2) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)


def psnr(img1, img2):
    """Per-image PSNR for images in [0, 1], shape [B, 1]."""
    mse_val = ((img1 - img2) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse_val))


def psnr_ray(img1, img2):
    """Scalar PSNR over flat per-ray colors in [0, 1]."""
    mse_val = ((img1 - img2) ** 2).mean()
    return 20 * torch.log10(1.0 / torch.sqrt(mse_val))


def colormap(map, cmap="turbo"):
    """Apply a matplotlib colormap to a single-channel tensor."""
    colors = torch.tensor(plt.cm.get_cmap(cmap).colors).to(map.device)
    map = (map - map.min()) / (map.max() - map.min())
    map = (map * 255).round().long().squeeze()
    map = colors[map].permute(2, 0, 1)
    return map


def visualize_depth(depth, near=0.2, far=13):
    """Color a [1, H, W] depth map with a -log curve between `near` and `far` and the turbo colormap."""
    depth = depth[0].detach().cpu().numpy()
    cmap = matplotlib.colormaps['turbo']
    curve_fn = lambda x: -np.log(x + np.finfo(np.float32).eps)
    eps = np.finfo(np.float32).eps
    near = near if near else depth.min()
    far = far if far else depth.max()
    near -= eps
    far += eps
    near, far, depth = [curve_fn(x) for x in [near, far, depth]]
    depth = np.nan_to_num(
        np.clip((depth - np.minimum(near, far)) / np.abs(far - near), 0, 1))
    vis = cmap(depth)[:, :, :3]

    out_depth = np.clip(np.nan_to_num(vis), 0., 1.)
    return torch.from_numpy(out_depth).float().cuda().permute(2, 0, 1)


def load_envmap_hdr(envmap_path):
    """Load a panorama as a uint8 RGB image; HDR and EXR files are gamma-corrected (1 / 2.2)."""
    if not os.path.exists(envmap_path):
        raise FileNotFoundError(f"{envmap_path} not found.")

    ext = os.path.splitext(envmap_path)[1].lower()

    if ext in ['.hdr', '.exr']:
        img_data = imageio.imread(envmap_path, format='HDR-FI' if ext == '.hdr' else None)
        tex_data = img_data[..., :3]
        tex_data = np.uint8(np.clip(tex_data ** (1.0 / 2.2), 0, 1) * 255.0)
    else:
        img_data = imageio.imread(envmap_path)
        tex_data = np.uint8(img_data[..., :3])

    return tex_data
