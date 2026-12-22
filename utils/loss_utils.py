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

from math import exp

import torch
import torch.nn.functional as F
from kornia.filters import spatial_gradient
from torch.autograd import Variable

from utils.graphics_utils import srgb_to_rgb


def l1_loss(network_output, gt):
    """Mean absolute error."""
    return torch.abs(network_output - gt).mean()


def l2_loss(network_output, gt):
    """Mean squared error."""
    return ((network_output - gt) ** 2).mean()


def gaussian(window_size, sigma):
    """1D Gaussian kernel of size `window_size` that sums to 1."""
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def smooth_loss(disp, img):
    """Edge-aware second-order smoothness of `disp`, weighted by exp(-|grad img|)."""
    grad_disp_x = torch.abs(disp[:, 1:-1, :-2] + disp[:, 1:-1, 2:] - 2 * disp[:, 1:-1, 1:-1])
    grad_disp_y = torch.abs(disp[:, :-2, 1:-1] + disp[:, 2:, 1:-1] - 2 * disp[:, 1:-1, 1:-1])
    grad_img_x = torch.mean(torch.abs(img[:, 1:-1, :-2] - img[:, 1:-1, 2:]), 0, keepdim=True) * 0.5
    grad_img_y = torch.mean(torch.abs(img[:, :-2, 1:-1] - img[:, 2:, 1:-1]), 0, keepdim=True) * 0.5
    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()


def create_window(window_size, channel):
    """2D Gaussian window (sigma 1.5) of shape [channel, 1, window_size, window_size]."""
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    return Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())


def ssim(img1, img2, window_size=11, size_average=True):
    """Structural similarity of two [..., C, H, W] images."""
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


def first_order_edge_aware_loss(data, img):
    """First-order gradient magnitude of `data`, weighted by exp(-|grad img|)."""
    return (spatial_gradient(data[None], order=1)[0].abs()
            * torch.exp(-spatial_gradient(img[None], order=1)[0].abs())).sum(1).mean()


def tv_loss(depth):
    """Squared total variation of a [..., H, W] tensor."""
    h_tv = torch.square(depth[..., 1:, :] - depth[..., :-1, :]).mean()
    w_tv = torch.square(depth[..., :, 1:] - depth[..., :, :-1]).mean()
    return h_tv + w_tv


def edge_aware_total_variation_loss(rendered_map, mask=None, guide_map=None, edge_alpha=1.0):
    """Total variation of `rendered_map` [B, C, H, W], down-weighted at edges of `guide_map`.

    `mask` [B, 1, H, W] restricts the penalty to pixel pairs inside the foreground.
    """
    diff_h = torch.abs(rendered_map[..., :, :-1] - rendered_map[..., :, 1:])
    diff_v = torch.abs(rendered_map[..., :-1, :] - rendered_map[..., 1:, :])

    weight_h = torch.ones_like(diff_h)
    weight_v = torch.ones_like(diff_v)

    if guide_map is not None:
        guide_diff_h = torch.abs(guide_map[..., :, :-1] - guide_map[..., :, 1:]).mean(dim=1, keepdim=True)
        guide_diff_v = torch.abs(guide_map[..., :-1, :] - guide_map[..., 1:, :]).mean(dim=1, keepdim=True)
        weight_h = torch.exp(-edge_alpha * guide_diff_h)
        weight_v = torch.exp(-edge_alpha * guide_diff_v)

    if mask is not None:
        mask_h = mask[..., :, :-1] * mask[..., :, 1:]
        mask_v = mask[..., :-1, :] * mask[..., 1:, :]
        weight_h = weight_h * mask_h
        weight_v = weight_v * mask_v

    loss_h = (diff_h * weight_h).mean()
    loss_v = (diff_v * weight_v).mean()
    return loss_h + loss_v


def compute_rendered_smoothness_loss(kd_map, roughness_map, weights, mask=None, guide_map=None):
    """Weighted edge-aware TV of the rendered base-color and roughness maps."""
    l_s_kd = edge_aware_total_variation_loss(kd_map, mask, guide_map)
    l_s_rho = edge_aware_total_variation_loss(roughness_map, mask, guide_map)
    return weights['kd'] * l_s_kd + weights['rho'] * l_s_rho


def compute_roughness_prior_loss(rendered_roughness, target, mask=None):
    """L1 between the rendered roughness and a constant `target`."""
    target_t = torch.full_like(rendered_roughness, float(target))
    if mask is not None:
        return F.l1_loss(rendered_roughness * mask, target_t * mask)
    return F.l1_loss(rendered_roughness, target_t)


def compute_metallic_prior_loss(rendered_metallic, target, mask=None):
    """L1 between the rendered metallic and a constant `target`."""
    target_t = torch.full_like(rendered_metallic, float(target))
    if mask is not None:
        return F.l1_loss(rendered_metallic * mask, target_t * mask)
    return F.l1_loss(rendered_metallic, target_t)


def calculate_loss2(viewpoint_camera, pc, render_pkg, opt, iteration):
    """Training loss of one view: photometric terms plus material priors and regularizers.

    Each term is gated by its `opt.lambda_*` weight and iteration window, and masked by
    `viewpoint_camera.mask`. Returns the loss and a dict of logged scalars.
    """
    tb_dict = {"num_points": pc.get_xyz.shape[0]}

    gt_image = viewpoint_camera.original_image.cuda()
    gt_base_color = srgb_to_rgb(viewpoint_camera.base_color).cuda() if viewpoint_camera.base_color is not None else None
    gt_roughness = viewpoint_camera.roughness.cuda() if viewpoint_camera.roughness is not None else None
    gt_metallic = viewpoint_camera.metallic.cuda() if viewpoint_camera.metallic is not None else None

    if opt.focus_multiplier > 0.0:
        # Per-pixel weight emphasizing bright regions: luminance -> downsample ->
        # threshold -> dilate -> upsample -> square, offset by 1.
        weights = torch.tensor([0.299, 0.587, 0.114], device=gt_image.device).view(3, 1, 1)
        illum_map = (gt_image * weights).sum(dim=0, keepdim=True)

        illum_batched = illum_map.unsqueeze(0)  # [1, 1, H, W]
        _, _, H, W = illum_batched.shape

        scale_factor = 16
        small_H, small_W = max(H // scale_factor, 16), max(W // scale_factor, 16)
        illum_small = F.interpolate(illum_batched, size=(small_H, small_W), mode='bilinear', align_corners=False)
        illum_norm = illum_small / (illum_small.max() + 1e-8)

        threshold = 0.25
        lit_blobs = torch.clamp(illum_norm - threshold, min=0.0)

        # 5 px on the downsampled image is about 80 px at full resolution.
        dilation_kernel = 5
        lit_blobs = F.max_pool2d(lit_blobs, kernel_size=dilation_kernel, stride=1, padding=dilation_kernel // 2)

        lit_blobs = F.interpolate(lit_blobs, size=(H, W), mode='bilinear', align_corners=False)
        lit_blobs = lit_blobs / (lit_blobs.max() + 1e-8)
        lit_blobs = lit_blobs ** 2
        lit_blobs = lit_blobs.squeeze(0)  # [1, H, W]

        focus_map = 1.0 + (opt.focus_multiplier * lit_blobs)
        tb_dict["focus_map_mean"] = focus_map.mean().item()
    else:
        focus_map = None

    # The camera mask excludes background and mirror pixels.
    fg_mask = viewpoint_camera.mask.bool().cuda() if viewpoint_camera.mask is not None else None

    # Photometric L1 over the traced rays (`render_pkg["mask"]` selects their pixels).
    mask = render_pkg["mask"]
    ray_rgb_gt = gt_image.permute(1, 2, 0)[mask]
    ray_rgb = render_pkg["ray_rgb"]

    if fg_mask is not None:
        keep = fg_mask.squeeze(0)[mask]
        ray_rgb = ray_rgb[keep]
        ray_rgb_gt = ray_rgb_gt[keep]

    if focus_map is not None:
        # [1, H, W] -> [N, 1]
        ray_weights = focus_map.permute(1, 2, 0)[mask]
        if fg_mask is not None:
            ray_weights = ray_weights[keep]
        Ll1 = (torch.abs(ray_rgb - ray_rgb_gt) * ray_weights).mean()
    else:
        Ll1 = F.l1_loss(ray_rgb, ray_rgb_gt)

    tb_dict["loss_l1"] = Ll1.item()
    loss = Ll1

    if opt.lambda_sh > 0:
        rendered_image_sh = render_pkg["render_sh"]
        if fg_mask is not None:
            m = fg_mask.float()
            rendered_image_sh = rendered_image_sh * m
            gt_image_sh = gt_image * m
        else:
            gt_image_sh = gt_image
        loss_sh = (1.0 - opt.lambda_dssim) * l1_loss(rendered_image_sh, gt_image_sh) + opt.lambda_dssim * (1.0 - ssim(rendered_image_sh, gt_image_sh))
        loss += loss_sh

    # Base-color prior, compared in linear space.
    if (opt.lambda_base_color_l1 > 0
            and iteration > opt.base_color_loss_start
            and gt_base_color is not None
            and iteration <= opt.material_lr_decay_end):
        rendered_base_color = render_pkg["base_color_linear"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_base_color_l1 = F.l1_loss(rendered_base_color * image_mask, gt_base_color * image_mask)
        else:
            loss_base_color_l1 = F.l1_loss(rendered_base_color, gt_base_color)
        tb_dict["loss_base_color_l1"] = loss_base_color_l1.item()
        loss = loss + opt.lambda_base_color_l1 * loss_base_color_l1
    else:
        tb_dict["loss_base_color_l1"] = torch.zeros_like(loss)

    if (opt.lambda_roughness_l1 > 0
            and iteration > opt.roughness_loss_start
            and gt_roughness is not None
            and iteration <= opt.material_lr_decay_end):
        rendered_roughness = render_pkg["roughness"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_roughness_l1 = F.l1_loss(rendered_roughness * image_mask, gt_roughness * image_mask)
        else:
            loss_roughness_l1 = F.l1_loss(rendered_roughness, gt_roughness)
        tb_dict["loss_roughness_l1"] = loss_roughness_l1.item()
        loss = loss + opt.lambda_roughness_l1 * loss_roughness_l1
    else:
        tb_dict["loss_roughness_l1"] = torch.zeros_like(loss)

    # Constant roughness prior, independent of the per-pixel roughness maps.
    if (opt.lambda_roughness_prior > 0
            and iteration >= opt.roughness_prior_start
            and (opt.roughness_prior_end < 0 or iteration <= opt.roughness_prior_end)):
        rendered_roughness = render_pkg["roughness"]
        prior_mask = None
        if viewpoint_camera.mask is not None:
            prior_mask = viewpoint_camera.mask.float().cuda()
        loss_roughness_prior = compute_roughness_prior_loss(
            rendered_roughness, opt.roughness_prior_target, mask=prior_mask,
        )
        tb_dict["loss_roughness_prior"] = loss_roughness_prior.item()
        loss = loss + opt.lambda_roughness_prior * loss_roughness_prior
    else:
        tb_dict["loss_roughness_prior"] = torch.zeros_like(loss)

    if (opt.lambda_metallic_l1 > 0
            and iteration > opt.metallic_loss_start
            and gt_metallic is not None
            and iteration <= opt.material_lr_decay_end):
        rendered_metallic = render_pkg["metallic"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_metallic_l1 = F.l1_loss(rendered_metallic * image_mask, gt_metallic * image_mask)
        else:
            loss_metallic_l1 = F.l1_loss(rendered_metallic, gt_metallic)
        tb_dict["loss_metallic_l1"] = loss_metallic_l1.item()
        loss = loss + opt.lambda_metallic_l1 * loss_metallic_l1
    else:
        tb_dict["loss_metallic_l1"] = torch.zeros_like(loss)

    # Constant metallic prior, independent of the per-pixel metallic maps.
    if (opt.lambda_metallic_prior > 0
            and iteration >= opt.metallic_prior_start
            and (opt.metallic_prior_end < 0 or iteration <= opt.metallic_prior_end)):
        rendered_metallic = render_pkg["metallic"]
        prior_mask = None
        if viewpoint_camera.mask is not None:
            prior_mask = viewpoint_camera.mask.float().cuda()
        loss_metallic_prior = compute_metallic_prior_loss(
            rendered_metallic, opt.metallic_prior_target, mask=prior_mask,
        )
        tb_dict["loss_metallic_prior"] = loss_metallic_prior.item()
        loss = loss + opt.lambda_metallic_prior * loss_metallic_prior
    else:
        tb_dict["loss_metallic_prior"] = torch.zeros_like(loss)

    # Edge-aware TV of the rendered world-space normal.
    if (opt.lambda_normal_smooth > 0
            and iteration >= opt.normal_smooth_start
            and (opt.normal_smooth_end < 0 or iteration <= opt.normal_smooth_end)):
        normal_map_tv = render_pkg["rend_normal"].unsqueeze(0)
        guide_img_tv = gt_image.unsqueeze(0)
        mask_tv = None
        if viewpoint_camera.mask is not None:
            mask_tv = viewpoint_camera.mask.float().cuda().unsqueeze(0).unsqueeze(0)
        loss_normal_smooth = edge_aware_total_variation_loss(
            normal_map_tv, mask=mask_tv, guide_map=guide_img_tv,
        )
        tb_dict["loss_normal_smooth"] = loss_normal_smooth.item()
        loss = loss + opt.lambda_normal_smooth * loss_normal_smooth
    else:
        tb_dict["loss_normal_smooth"] = torch.zeros_like(loss)

    if viewpoint_camera.mask is not None and opt.lambda_mask_entropy > 0:
        rendered_opacity = render_pkg["rend_alpha"]
        image_mask = viewpoint_camera.mask.float()
        o = rendered_opacity.clamp(1e-6, 1 - 1e-6)
        loss_mask_entropy = -(image_mask * torch.log(o) + (1 - image_mask) * torch.log(1 - o)).mean()
        tb_dict["loss_mask_entropy"] = loss_mask_entropy.item()
        loss = loss + opt.lambda_mask_entropy * loss_mask_entropy
    else:
        tb_dict["loss_mask_entropy"] = torch.zeros_like(loss)

    if opt.lambda_base_color_smooth > 0 and iteration <= opt.material_lr_decay_end:
        rendered_base_color = render_pkg["base_color_linear"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_base_color_smooth = first_order_edge_aware_loss(rendered_base_color * image_mask, gt_image)
        else:
            loss_base_color_smooth = first_order_edge_aware_loss(rendered_base_color, gt_image)
        tb_dict["loss_base_color_smooth"] = loss_base_color_smooth.item()
        loss = loss + opt.lambda_base_color_smooth * loss_base_color_smooth

    if opt.lambda_metallic_smooth > 0 and iteration <= opt.material_lr_decay_end:
        rendered_metallic = render_pkg["metallic"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_metallic_smooth = first_order_edge_aware_loss(rendered_metallic * image_mask, gt_image)
        else:
            loss_metallic_smooth = first_order_edge_aware_loss(rendered_metallic, gt_image)
        tb_dict["loss_metallic_smooth"] = loss_metallic_smooth.item()
        loss = loss + opt.lambda_metallic_smooth * loss_metallic_smooth

    if opt.lambda_roughness_smooth > 0 and iteration <= opt.material_lr_decay_end:
        rendered_roughness = render_pkg["roughness"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_roughness_smooth = first_order_edge_aware_loss(rendered_roughness * image_mask, gt_image)
        else:
            loss_roughness_smooth = first_order_edge_aware_loss(rendered_roughness, gt_image)
        tb_dict["loss_roughness_smooth"] = loss_roughness_smooth.item()
        loss = loss + opt.lambda_roughness_smooth * loss_roughness_smooth

    # White-light prior: the direct light of each ray is pulled toward its channel mean.
    if opt.lambda_light > 0:
        light_direct = render_pkg["ray_light_direct"]
        mean_light = light_direct.mean(-1, keepdim=True).expand_as(light_direct)
        loss_light = F.l1_loss(light_direct, mean_light)
        tb_dict["loss_light"] = loss_light.item()
        loss = loss + opt.lambda_light * loss_light

    if opt.lambda_light_smooth > 0:
        env = render_pkg["env_only"]
        loss_light_smooth = tv_loss(env)
        loss = loss + opt.lambda_light_smooth * loss_light_smooth

    # Edge-aware TV of the rendered base-color and roughness maps.
    if (hasattr(opt, 'lambda_material_tv') and opt.lambda_material_tv > 0
            and iteration <= opt.material_lr_decay_end):
        kd_map_tv = render_pkg["base_color_linear"].unsqueeze(0)
        roughness_map_tv = render_pkg["roughness"].unsqueeze(0)
        guide_img_tv = gt_image.unsqueeze(0)

        mask_tv = None
        if viewpoint_camera.mask is not None:
            mask_tv = viewpoint_camera.mask.float().cuda().unsqueeze(0).unsqueeze(0)

        weights_tv = {
            'kd': getattr(opt, 'tv_weight_kd', 1.0),
            'rho': getattr(opt, 'tv_weight_rho', 1.0),
        }

        loss_material_tv = compute_rendered_smoothness_loss(
            kd_map_tv, roughness_map_tv, weights_tv, mask=mask_tv, guide_map=guide_img_tv,
        )
        tb_dict["loss_material_tv"] = loss_material_tv.item()
        loss = loss + opt.lambda_material_tv * loss_material_tv

    tb_dict["loss"] = loss.item()
    return loss, tb_dict
