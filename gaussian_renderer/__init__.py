#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr

import math

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from scene.gaussian_model import GaussianModel
from utils.graphics_utils import (
    cosine_weighted_fibonacci_sampling,
    rgb_to_srgb,
    rotation_between_z,
)
from utils.point_utils import depth_to_normal


def compute_2dgs_normal_and_regularizations(allmap, viewpoint_camera, pipe):
    """Split the 2DGS auxiliary buffer into alpha, normal, depth and distortion maps."""
    render_alpha = allmap[1:2]

    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1, 2, 0) @ (viewpoint_camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)

    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median / render_alpha, 0, 0)

    render_depth_expected = allmap[0:1]
    render_depth_expected = render_depth_expected / render_alpha
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)

    render_dist = allmap[6:7]

    # Surface depth: blend of expected and median depth.
    surf_depth = render_depth_expected * (1 - pipe.depth_ratio) + pipe.depth_ratio * render_depth_median

    # Normal from depth by finite differences.
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2, 0, 1)
    # Weight by alpha, since `render_normal` is unnormalized.
    surf_normal = surf_normal * render_alpha.detach()

    render_var = render_depth_median - render_depth_expected.square()
    return {
        'render_alpha': render_alpha,
        'render_normal': render_normal,
        'render_depth_median': render_depth_median,
        'render_depth_expected': render_depth_expected,
        'render_dist': render_dist,
        'surf_depth': surf_depth,
        'surf_normal': surf_normal,
        'render_var': render_var,
    }


def render_ir(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, scene_scale: float,
              scaling_modifier=1.0, override_color=None, opt=None, iteration=-1, training=False,
              relight=False, base_color_scale=None, material_only=False,
              light_indices=None, fast_preview=False):
    """Render one view: rasterize the 2D Gaussians and shade the foreground pixels.

    Returns a dict of [C, H, W] maps: "render" (sRGB), "diffuse", "specular", materials and
    2DGS geometry buffers, plus the flat "ray_rgb" when `training`.
    """
    # Zero tensor with grad, receives the screen-space mean gradients.
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    imH = int(viewpoint_camera.image_height)
    imW = int(viewpoint_camera.image_width)

    raster_settings = GaussianRasterizationSettings(
        image_height=imH,
        image_width=imW,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=torch.zeros_like(bg_color),
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    base_color = pc.get_base_color
    roughness = pc.get_rough
    metallic = pc.get_metallic

    scales = pc.get_scaling
    rotations = pc.get_rotation
    cov3D_precomp = None

    shs = pc.get_features
    colors_precomp = None

    # 3D covariance Sigma = (RS)(RS)^T; its six unique entries are rasterized as features.
    RS = pc.get_covariance(scaling_modifier)[:, :3, :3]
    cov3D = RS @ RS.transpose(1, 2)
    cov3D_flat = torch.stack([
        cov3D[:, 0, 0], cov3D[:, 1, 1], cov3D[:, 2, 2],
        cov3D[:, 0, 1], cov3D[:, 0, 2], cov3D[:, 1, 2],
    ], dim=-1)  # [N, 6]

    features = torch.cat([base_color, roughness, metallic, cov3D_flat], dim=-1)

    contrib, rendered_image, rendered_features, radii, allmap = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        features=features,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )

    # 2DGS auxiliary maps (alpha, normal, depths, distortion).
    render_alpha = allmap[1:2]

    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1, 2, 0) @ (viewpoint_camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)

    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    render_depth_expected = allmap[0:1]
    render_depth_expected = render_depth_expected / render_alpha
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)

    render_dist = allmap[6:7]

    surf_depth = render_depth_expected * (1 - pipe.depth_ratio) + pipe.depth_ratio * render_depth_median

    # Surface points from depth and per-pixel rays, [H, W, 3].
    points = surf_depth.permute(1, 2, 0) * viewpoint_camera.rays_d_hw_unnormalized + viewpoint_camera.camera_center

    # Surface normal by central differences in image space.
    surf_normal = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    surf_normal[1:-1, 1:-1, :] = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    surf_normal = surf_normal.permute(2, 0, 1)
    # Weight by alpha, since `render_normal` is unnormalized.
    surf_normal = surf_normal * render_alpha.detach()

    # Alpha-normalized shading normal in world space, [H, W, 3].
    normal_map = render_normal.permute(1, 2, 0)
    normal_map = normal_map / render_alpha.permute(1, 2, 0).clamp_min(1e-6)
    normal_map = F.normalize(normal_map, dim=-1)

    # Feature stack: base color (3), roughness (1), metallic (1), covariance (6).
    rendered_base_color, rendered_roughness, rendered_metallic, rendered_cov3D_flat = \
        rendered_features.split([3, 1, 1, 6], dim=0)
    if base_color_scale is not None:
        rendered_base_color = rendered_base_color * base_color_scale[:, None, None]

    if material_only:
        return {
            "roughness": rendered_roughness * render_alpha,
            "metallic": rendered_metallic * render_alpha,
            "base_color": rgb_to_srgb(rendered_base_color) * render_alpha,
            "base_color_linear": rendered_base_color * render_alpha,
            "viewspace_points": means2D,
            "visibility_filter": radii > 0,
            "radii": radii,
            'rend_alpha': render_alpha,
            'rend_normal': render_normal,
            'rend_dist': render_dist,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
        }

    # Foreground mask; in training a random pixel subset bounds the number of traced rays.
    if training:
        mask_alpha = render_alpha[0] > 0
        mask_sum = mask_alpha.sum()

        num_pixels = opt.trace_num_rays // (pipe.diffuse_sample_num + pipe.light_sample_num + pipe.specular_sample_num)
        if num_pixels > mask_sum:
            ray_ids = torch.arange(mask_sum, device='cuda')
        else:
            ray_ids = torch.multinomial(torch.ones(mask_sum, device=mask_sum.device), num_pixels, replacement=False)

        mask_ = mask_alpha[mask_alpha]
        mask_[ray_ids] = False
        mask = torch.zeros_like(mask_alpha)
        mask[mask_alpha] = ~mask_
    else:
        mask = render_alpha[0] > 0

    # Re-anchor the shading position on the visibility mesh (one camera ray per pixel).
    if pc.mesh_tracer is not None and not fast_preview:
        H_img, W_img = render_alpha.shape[-2:]
        rays_d_anchor = F.normalize(viewpoint_camera.rays_d_hw_unnormalized, dim=-1)
        rays_o_anchor = viewpoint_camera.camera_center.view(1, 1, 3).expand(H_img, W_img, 3)
        with torch.no_grad():
            anchor_pos, anchor_n, _, _ = pc.mesh_tracer.trace(
                rays_o_anchor.reshape(-1, 3),
                rays_d_anchor.reshape(-1, 3),
                double_sided=getattr(pc, "mesh_double_sided", False),
            )
        anchor_pos = anchor_pos.reshape(H_img, W_img, 3)
        anchor_n = anchor_n.reshape(H_img, W_img, 3)
        anchor_hit = anchor_n.norm(dim=-1) > 0.5
        replace = (anchor_hit & mask).unsqueeze(-1)
        points = torch.where(replace, anchor_pos, points)

    rays_d = viewpoint_camera.rays_d_hw
    w_o = -rays_d
    rendered_base_color_to_render = rendered_base_color.permute(1, 2, 0)[mask]
    rendered_roughness_to_render = rendered_roughness.permute(1, 2, 0)[mask]
    rendered_metallic_to_render = rendered_metallic.permute(1, 2, 0)[mask]
    rendered_normal_to_render = normal_map[mask]
    points_to_render = points[mask]

    # Build or refresh the Gaussian BVH used for shadow visibility.
    if getattr(pipe, "use_gaussian_raytracer", False) and not fast_preview:
        pc.setup_gaussian_raytracer(pipe, iteration=getattr(pipe, "_iteration", 0))

    if fast_preview:
        render_results = rendering_equation_fast(rendered_base_color_to_render, rendered_roughness_to_render, rendered_metallic_to_render, rendered_normal_to_render, points_to_render, w_o[mask], pc, pipe=pipe, camera_center=viewpoint_camera.camera_center, scene_scale=scene_scale)
    elif training:
        render_results = rendering_equation(rendered_base_color_to_render, rendered_roughness_to_render, rendered_metallic_to_render, rendered_normal_to_render, points_to_render, w_o[mask], pc, pipe=pipe, training=training, camera_center=viewpoint_camera.camera_center, light_indices=light_indices, scene_scale=scene_scale)
    else:
        render_results = rendering_equation_chunk(rendered_base_color_to_render, rendered_roughness_to_render, rendered_metallic_to_render, rendered_normal_to_render, points_to_render, w_o[mask], pc, pipe=pipe, training=training, relight=relight, camera_center=viewpoint_camera.camera_center, light_indices=light_indices, scene_scale=scene_scale)

    diffuse = render_results['diffuse']
    specular = render_results['specular']
    light_direct = render_results['light_direct']

    # Scatter the per-pixel results back to [H, W].
    rendered_diffuse = torch.zeros_like(rendered_image).permute(1, 2, 0)
    rendered_diffuse[mask] = diffuse
    rendered_diffuse = rendered_diffuse.permute(2, 0, 1)

    rendered_specular = torch.zeros_like(rendered_image).permute(1, 2, 0)
    rendered_specular[mask] = specular
    rendered_specular = rendered_specular.permute(2, 0, 1)

    rendered_full_linear = (rendered_diffuse + rendered_specular).clamp(min=0.0)
    rendered_full = rgb_to_srgb(rendered_full_linear)

    # Low-alpha pixels fall back to the SH-rasterized color.
    sh_render_srgb = rgb_to_srgb(rendered_image)
    final_image = rendered_full * render_alpha + sh_render_srgb * (1 - render_alpha)
    final_image_sh = rgb_to_srgb(rendered_image) + bg_color[:, None, None] * (1 - render_alpha)

    # Emitter radiance seen directly by the camera.
    direct_lights = rgb_to_srgb(pc.get_envmap(points, rays_d, scene_scale=scene_scale, light_indices=light_indices).permute(2, 0, 1))
    env_only = direct_lights

    results = {
        "render": final_image,
        "env_only": env_only,
        "render_sh": final_image_sh,
        "diffuse": rgb_to_srgb(rendered_diffuse),
        "specular": rgb_to_srgb(rendered_specular),
        "mask": mask,
        "roughness": rendered_roughness,
        "metallic": rendered_metallic,
        "base_color": rgb_to_srgb(rendered_base_color),
        "base_color_linear": rendered_base_color,
        "viewspace_points": means2D,
        "visibility_filter": radii > 0,
        "radii": radii,
        'rend_alpha': render_alpha,
        'rend_normal': render_normal,
        'rend_dist': render_dist,
        'surf_depth': surf_depth,
        'surf_normal': surf_normal,
        "ray_light_direct": light_direct,
    }

    if training:
        # Flat per-ray sRGB for the photometric loss.
        alpha = render_alpha.permute(1, 2, 0)[mask]
        full = (diffuse + specular).clamp(min=0.0)
        full = rgb_to_srgb(full)
        ray_rgb = full * alpha + bg_color[None, :] * (1 - alpha)
        results.update({"ray_rgb": ray_rgb})

    if not training:
        # Visualization buffers (visibility and light decompositions).
        visibility = render_results['visibility']
        light_shadow = render_results['light_shadow']
        light = render_results['light']
        light_indirect = render_results['light_indirect']

        rendered_visibility = torch.zeros_like(rendered_image[:1]).permute(1, 2, 0)
        rendered_visibility[mask] = visibility
        rendered_visibility = rendered_visibility.permute(2, 0, 1)

        rendered_light_shadow = torch.zeros_like(rendered_image[:1]).permute(1, 2, 0)
        rendered_light_shadow[mask] = light_shadow
        rendered_light_shadow = rendered_light_shadow.permute(2, 0, 1)

        rendered_light = torch.zeros_like(rendered_image).permute(1, 2, 0)
        rendered_light[mask] = light
        rendered_light = rendered_light.permute(2, 0, 1)

        rendered_light_indirect = torch.zeros_like(rendered_image).permute(1, 2, 0)
        rendered_light_indirect[mask] = light_indirect
        rendered_light_indirect = rendered_light_indirect.permute(2, 0, 1)

        rendered_light_direct = torch.zeros_like(rendered_image).permute(1, 2, 0)
        rendered_light_direct[mask] = light_direct
        rendered_light_direct = rendered_light_direct.permute(2, 0, 1)

        final_image_env = rendered_full * render_alpha + direct_lights * (1 - render_alpha)

        # Min-max normalize in unclipped sRGB so HDR buffers stay viewable.
        light_viz = rgb_to_srgb(rendered_light, clip=False)
        light_viz = (light_viz - light_viz.min()) / (light_viz.max() - light_viz.min() + 1e-6)
        light_direct_viz = rgb_to_srgb(rendered_light_direct, clip=False)
        light_direct_viz = (light_direct_viz - light_direct_viz.min()) / (light_direct_viz.max() - light_direct_viz.min() + 1e-6)
        light_indirect_viz = rgb_to_srgb(rendered_light_indirect, clip=False)
        light_indirect_viz = (light_indirect_viz - light_indirect_viz.min()) / (light_indirect_viz.max() - light_indirect_viz.min() + 1e-6)

        results.update({
            "render_env": final_image_env,
            "light_direct": light_direct_viz,
            "visibility": rendered_visibility,
            "light_shadow": rendered_light_shadow,
            "light": light_viz,
            "light_indirect": light_indirect_viz,
        })

    # Composite the outputs with the camera mask, which excludes background and mirror pixels.
    out_mask = getattr(viewpoint_camera, "mask", None)
    if out_mask is not None:
        out_mask = out_mask.to(final_image.device).float()
        if out_mask.dim() == 2:
            out_mask = out_mask.unsqueeze(0)
        _bg_fill = bg_color[:, None, None]
        for _k in ("render", "render_sh", "render_env", "diffuse", "specular", "base_color"):
            if _k in results and torch.is_tensor(results[_k]):
                results[_k] = results[_k] * out_mask + _bg_fill * (1.0 - out_mask)
        for _k in ("light", "light_direct", "light_indirect", "visibility", "light_shadow"):
            if _k in results and torch.is_tensor(results[_k]):
                results[_k] = results[_k] * out_mask

    return results


@torch.no_grad()
def rendering_equation_fast(base_color, roughness, metallic, normals, position, viewdirs, pc, pipe,
                            camera_center=None, scene_scale=None, **kwargs):
    """Preview shader: direct lighting by emitter sampling only (no MIS, no indirect)."""
    B = base_color.shape[0]
    envmap = pc.get_envmap
    f0 = pipe.fresnel_f0
    K = max(int(getattr(pipe, "fast_light_samples", 8)), 1)

    # Sample K points on the emitters per pixel.
    light_sample = envmap.sample_world_points(
        shading_pos=position, total_samples_per_pixel=K, batch_size=B, random_rotate=False)
    light_pts, _, _, light_lobe_indices = light_sample

    L_vec = light_pts - position.unsqueeze(1)
    light_dists = torch.norm(L_vec, dim=-1, keepdim=True)
    incident_dirs = L_vec / (light_dists + 1e-6)

    # Emitter radiance at each sample (per-sample lobe attribution).
    Le = envmap(position, incident_dirs, scene_scale=scene_scale, light_indices=light_lobe_indices)

    # Single-strategy weight: 1 / light_pdf.
    light_pdf = envmap.light_pdf(incident_dirs, shading_pos=position.unsqueeze(1))
    inv_pdf = 1.0 / light_pdf.clamp_min(1e-6)

    n_d_i = (normals[:, None] * incident_dirs).sum(-1, keepdim=True).clamp(min=0.0)

    # Shadow rays: Gaussian BVH transmittance if built, else the mesh tracer, else unshadowed.
    if bool(getattr(pipe, "fast_preview_shadows", True)):
        s_scale = scene_scale if scene_scale is not None else 1.0
        origin = position.unsqueeze(1).expand_as(incident_dirs)
        shadow_t_max = (light_dists - pipe.shadow_clearance * s_scale).clamp_min(1e-3 * s_scale)
        if pc.gaussian_raytracer is not None:
            t_eps = float(getattr(pipe, "gaussian_raytracer_t_eps", 2e-2)) * s_scale
            rays_n = normals.unsqueeze(1).expand_as(incident_dirs)
            V_bvh = pc.gaussian_raytracer.transmittance(
                rays_o=origin, rays_d=incident_dirs, rays_n=rays_n,
                t_max=shadow_t_max.squeeze(-1), t_eps=t_eps)
            V = V_bvh.unsqueeze(-1).clamp(0.0, 1.0)
        elif pc.mesh_tracer is not None:
            trace = pc.trace(origin, incident_dirs, t_min=1e-4 * s_scale, t_max=shadow_t_max.squeeze(-1))
            t_alpha = trace['alpha'][..., None]
            t_depth = trace['depth'][..., None]
            soft = torch.sigmoid((shadow_t_max - t_depth) * (pipe.blocker_sharpness / s_scale))
            V = (1.0 - t_alpha * soft).clamp(0.0, 1.0)
        else:
            V = torch.ones_like(inv_pdf)
    else:
        V = torch.ones_like(inv_pdf)

    direct = V * Le

    if metallic is None:
        f_d = base_color[:, None] / np.pi
    else:
        f_d = (base_color[:, None] * (1 - metallic[:, None])) / np.pi
    f_s = GGX_specular(normals, viewdirs, incident_dirs, base_color, roughness, metallic, fresnel_f0=f0)

    transport = direct * inv_pdf * n_d_i
    diffuse = (f_d * transport).mean(dim=-2)
    specular = (f_s * transport).mean(dim=-2)

    direct_mean = direct.mean(dim=1)
    vis_mean = V.mean(dim=1)
    return {
        "diffuse": diffuse,
        "specular": specular,
        "light_direct": direct_mean,
        "visibility": vis_mean,
        "light_shadow": vis_mean,
        "light": direct_mean,
        "light_indirect": torch.zeros_like(diffuse),
    }


def rendering_equation_chunk(base_color, roughness, metallic, normal, position, w_o, pc, pipe,
                             training=False, relight=False, chunk_size=2 ** 20,
                             camera_center=None, image_sh=None, light_indices=None,
                             scene_scale=None, **kwargs):
    """Run `rendering_equation` over chunks of pixels to bound peak memory."""
    # Rays per pixel over all sampling strategies.
    samples_per_pixel = pipe.diffuse_sample_num + pipe.light_sample_num + pipe.specular_sample_num
    chunk_size = chunk_size // samples_per_pixel
    if base_color.shape[0] <= chunk_size:
        return rendering_equation(base_color, roughness, metallic, normal, position, w_o, pc, pipe, training,
                                  relight=relight, camera_center=camera_center, light_indices=light_indices,
                                  scene_scale=scene_scale, **kwargs)
    else:
        results = []
        for i in range(0, base_color.shape[0], chunk_size):
            metallic_chunk = metallic[i:i + chunk_size] if metallic is not None else None
            results.append(rendering_equation(
                base_color[i:i + chunk_size], roughness[i:i + chunk_size], metallic_chunk,
                normal[i:i + chunk_size], position[i:i + chunk_size], w_o[i:i + chunk_size],
                pc, pipe, training, relight=relight, camera_center=camera_center,
                light_indices=light_indices, scene_scale=scene_scale, **kwargs))
        return {k: torch.cat([r[k] for r in results], 0) for k in results[0]}


def sample_incident_rays(normals, is_training=False, sample_num=24):
    """Cosine-weighted Fibonacci sampling. Returns (dirs [N, S, 3], pdfs [N, S, 1])."""
    incident_dirs, incident_pdfs = cosine_weighted_fibonacci_sampling(
        normals, sample_num, random_rotate=is_training)
    return incident_dirs, incident_pdfs


def _front_facing_normal(normal, viewdir):
    """Flip `normal` to face `viewdir` (shared by the specular sampler, pdf and BRDF)."""
    N = F.normalize(normal, dim=-1)
    NoV = (N * F.normalize(viewdir, dim=-1)).sum(dim=-1, keepdim=True)
    return torch.where(NoV < 0, -N, N)


def _tangent_frame(normals):
    """Per-pixel orthonormal tangent frame (T, B, N) in world space."""
    R = rotation_between_z(normals)
    return R[..., :, 0], R[..., :, 1], R[..., :, 2]


def sample_specular_rays(normals, viewdirs, roughness, training=False, sample_num=32):
    """GGX VNDF importance sampling (Heitz 2018, isotropic).

    normals, viewdirs: [N, 3] in world space; roughness: [N, 1].
    Returns directions [N, S, 3] and their solid-angle pdf [N, S, 1].
    """
    device = normals.device
    B_pix = normals.shape[0]
    S = sample_num

    N_world = _front_facing_normal(normals, viewdirs)
    V_world = F.normalize(viewdirs, dim=-1)

    T_axis, B_axis, N_axis = _tangent_frame(N_world)            # [B, 3]
    V_loc = torch.stack([
        (T_axis * V_world).sum(-1),
        (B_axis * V_world).sum(-1),
        (N_axis * V_world).sum(-1),
    ], dim=-1)                                                  # [B, 3]

    # Fibonacci/Kronecker 2D pattern, randomly rotated per pixel in training.
    golden = (math.sqrt(5.0) - 1.0) / 2.0                       # ~0.6180339
    idx = torch.arange(S, dtype=torch.float, device=device)
    u1 = ((idx + 0.5) / S).expand(B_pix, S)                     # [B, S]
    u2_base = (idx * golden) % 1.0
    if training:
        offset = torch.rand(B_pix, 1, device=device)
        u2 = (u2_base[None, :] + offset) % 1.0                  # [B, S]
    else:
        u2 = u2_base[None, :].expand(B_pix, S).contiguous()     # [B, S]

    # Roughness floor, shared with `specular_pdf` and `GGX_specular`.
    roughness = roughness.clamp(min=0.25)
    alpha = (roughness * roughness)                             # [B, 1]
    alpha_b = alpha[:, None, :]                                 # [B, 1, 1]

    # Heitz 2018: stretch V into the unit-sphere configuration.
    Vh = F.normalize(torch.stack([
        alpha[:, 0] * V_loc[:, 0],
        alpha[:, 0] * V_loc[:, 1],
        V_loc[:, 2],
    ], dim=-1), dim=-1)                                          # [B, 3]

    # Orthonormal basis (T1, T2, Vh) of the stretched space.
    lensq = Vh[:, 0] ** 2 + Vh[:, 1] ** 2                       # [B]
    inv_len = torch.rsqrt(lensq.clamp_min(1e-12))               # [B]
    T1_xy = torch.stack([-Vh[:, 1] * inv_len, Vh[:, 0] * inv_len, torch.zeros_like(inv_len)], dim=-1)
    T1_fallback = torch.tensor([1.0, 0.0, 0.0], device=device).expand_as(T1_xy)
    T1 = torch.where(lensq[:, None] > 1e-12, T1_xy, T1_fallback)  # [B, 3]
    T2 = torch.cross(Vh, T1, dim=-1)                              # [B, 3]

    # Polar-disk warp on the visible hemisphere.
    r = torch.sqrt(u1.clamp_min(0.0))                             # [B, S]
    phi = 2.0 * math.pi * u2                                      # [B, S]
    t1 = r * torch.cos(phi)                                       # [B, S]
    t2_pre = r * torch.sin(phi)                                   # [B, S]
    s = 0.5 * (1.0 + Vh[:, 2:3])                                  # [B, 1]
    t2 = (1.0 - s) * torch.sqrt((1.0 - t1 ** 2).clamp_min(0.0)) + s * t2_pre  # [B, S]

    # Half-vector in the stretched space.
    Nh_z = torch.sqrt((1.0 - t1 ** 2 - t2 ** 2).clamp_min(0.0))   # [B, S]
    Nh = (
        t1[..., None] * T1[:, None, :]
        + t2[..., None] * T2[:, None, :]
        + Nh_z[..., None] * Vh[:, None, :]
    )                                                             # [B, S, 3]

    # Unstretch back to the original GGX configuration.
    H_loc = F.normalize(torch.stack([
        alpha_b[..., 0] * Nh[..., 0],
        alpha_b[..., 0] * Nh[..., 1],
        Nh[..., 2].clamp_min(0.0),
    ], dim=-1), dim=-1)                                           # [B, S, 3]

    # Reflect V about H.
    V_loc_b = V_loc[:, None, :]                                   # [B, 1, 3]
    VdotH = (V_loc_b * H_loc).sum(-1, keepdim=True)               # [B, S, 1]
    L_loc = 2.0 * VdotH * H_loc - V_loc_b                         # [B, S, 3]

    # Keep below-horizon directions for MIS (their N.L is zero); floor z before renormalizing.
    L_loc = torch.cat([L_loc[..., :2], L_loc[..., 2:3].clamp_min(1e-6)], dim=-1)
    L_loc = F.normalize(L_loc, dim=-1)

    # Local to world.
    L_world = (
        L_loc[..., 0:1] * T_axis[:, None, :]
        + L_loc[..., 1:2] * B_axis[:, None, :]
        + L_loc[..., 2:3] * N_axis[:, None, :]
    )                                                             # [B, S, 3]
    L_world = F.normalize(L_world, dim=-1)

    # GGX VNDF density: pdf(L) = G1(V) * D(H) / (4 * NdotV).
    NdotV = V_loc[:, 2:3].clamp_min(1e-6)                         # [B, 1]
    NdotH = H_loc[..., 2:3].clamp_min(0.0)                        # [B, S, 1]
    alpha2 = alpha * alpha                                        # [B, 1]
    alpha2_b = alpha2[:, None, :]                                 # [B, 1, 1]
    D = alpha2_b / (math.pi * (NdotH * NdotH * (alpha2_b - 1.0) + 1.0) ** 2)
    G1 = 2.0 * NdotV / (NdotV + torch.sqrt(alpha2 + (1.0 - alpha2) * NdotV * NdotV))
    pdf = G1[:, None, :] * D / (4.0 * NdotV[:, None, :])          # [B, S, 1]
    return L_world, pdf


def specular_pdf(L, normals, viewdirs, roughness):
    """GGX VNDF density at world-space directions L [N, S, 3]; returns [N, S, 1], zero below the horizon."""
    N_world = _front_facing_normal(normals, viewdirs)
    V_world = F.normalize(viewdirs, dim=-1)
    L_unit = F.normalize(L, dim=-1)
    H = F.normalize(L_unit + V_world[:, None, :], dim=-1)         # [B, S, 3]

    NdotV = (N_world * V_world).sum(-1, keepdim=True)             # [B, 1]
    NdotH = (N_world[:, None, :] * H).sum(-1, keepdim=True)       # [B, S, 1]

    # NdotV as [B, 1, 1] to broadcast along the sample axis.
    valid = (NdotV[:, None, :] > 0.0) & (NdotH > 0.0)             # [B, S, 1]
    NdotV_c = NdotV.clamp_min(1e-6)
    NdotH_c = NdotH.clamp_min(0.0)

    # Roughness floor, as in `sample_specular_rays`.
    roughness = roughness.clamp(min=0.25)
    alpha = (roughness * roughness)                               # [B, 1]
    alpha2 = alpha * alpha                                        # [B, 1]
    alpha2_b = alpha2[:, None, :]                                 # [B, 1, 1]

    D = alpha2_b / (math.pi * (NdotH_c * NdotH_c * (alpha2_b - 1.0) + 1.0) ** 2)
    G1 = 2.0 * NdotV_c / (NdotV_c + torch.sqrt(alpha2 + (1.0 - alpha2) * NdotV_c * NdotV_c))
    pdf = G1[:, None, :] * D / (4.0 * NdotV_c[:, None, :])        # [B, S, 1]
    return pdf * valid.to(pdf.dtype)


def rendering_equation(base_color, roughness, metallic, normals, position, viewdirs, pc, pipe,
                       training=False, relight=False, camera_center=None,
                       light_indices=None, scene_scale=None,
                       **kwargs):
    """Monte Carlo estimate of the rendering equation with MIS (cosine, emitter, optional GGX VNDF).

    Per-pixel inputs: base_color [N, 3], roughness / metallic [N, 1], normals, position, viewdirs [N, 3].
    Returns "diffuse", "specular", "light_direct" [N, 3], plus visibility and light maps outside training.
    """
    B = base_color.shape[0]
    envmap = pc.get_envmap
    source_attributed_lights = light_indices is None
    f0 = pipe.fresnel_f0

    # Sample directions, pdfs and per-ray distances.
    incident_dists = None
    direct_areas = None
    diffuse_lobe_indices = diffuse_hit_mask = None
    light_lobe_indices = None
    use_specular_arm = False

    if pipe.diffuse_sample_num > 0 and pipe.light_sample_num == 0:
        # Cosine-weighted sampling only.
        incident_dirs, incident_pdfs = sample_incident_rays(normals, training, pipe.diffuse_sample_num)
        # Sample weight 1 / pdf, with a numerical floor.
        incident_areas = 1.0 / incident_pdfs.clamp_min(1e-6)
        diffuse_directions = incident_dirs
        if source_attributed_lights:
            incident_dists, diffuse_lobe_indices, diffuse_hit_mask = envmap.intersect_lobes(position, diffuse_directions)
        else:
            incident_dists = torch.full_like(incident_areas, 1e9)

    elif pipe.diffuse_sample_num > 0 and pipe.light_sample_num > 0:
        # MIS over cosine, emitter and optional GGX VNDF sampling.
        total_light_samples = pipe.light_sample_num
        total_diffuse_samples = pipe.diffuse_sample_num
        total_specular_samples = pipe.specular_sample_num
        use_specular_arm = total_specular_samples > 0

        # Balance heuristic: mixture weights from the sample counts of all active strategies.
        if use_specular_arm:
            denom = total_diffuse_samples + total_light_samples + total_specular_samples
            p_diffuse = total_diffuse_samples / denom
            p_light = total_light_samples / denom
            p_specular = total_specular_samples / denom
        else:
            denom = total_diffuse_samples + total_light_samples
            p_diffuse = total_diffuse_samples / denom
            p_light = total_light_samples / denom

        # Cosine-weighted samples.
        diffuse_directions, diffuse_pdfs_raw = sample_incident_rays(normals, training, total_diffuse_samples)
        diffuse_pdfs_diffuse = diffuse_pdfs_raw
        # Cosine samples are traced with an unbounded ray length.
        diffuse_dists = torch.full((B, total_diffuse_samples, 1), 1e9, device=position.device)

        # Emitter samples (world-space points); their density is the direction-independent
        # surrogate light pdf of `LocalAreaEmitters.light_pdf`.
        light_sample = envmap.sample_world_points(
            shading_pos=position,
            total_samples_per_pixel=total_light_samples,
            batch_size=B,
            random_rotate=training,
        )
        light_pts, _, _, light_lobe_indices = light_sample
        L_vec = light_pts - position.unsqueeze(1)
        light_dists = torch.norm(L_vec, dim=-1, keepdim=True)
        light_directions = L_vec / (light_dists + 1e-6)

        # GGX VNDF (specular) samples.
        if use_specular_arm:
            specular_directions, specular_pdfs_raw = sample_specular_rays(
                normals, viewdirs, roughness, training, total_specular_samples
            )
            specular_dists = torch.full((B, total_specular_samples, 1), 1e9, device=position.device)

        # Evaluate every direction under every active strategy.
        diffuse_pdfs_light = envmap.light_pdf(diffuse_directions, shading_pos=position.unsqueeze(1))
        light_pdfs_light = envmap.light_pdf(light_directions, shading_pos=position.unsqueeze(1))
        # Cosine-weighted pdf N.L / pi, Eq. (8).
        N_dot_L_light = torch.sum(normals.unsqueeze(1) * light_directions, dim=-1, keepdim=True).clamp(min=0.0)
        light_pdfs_diffuse = N_dot_L_light / np.pi

        if use_specular_arm:
            # Specular samples under the other two strategies.
            specular_pdfs_light = envmap.light_pdf(specular_directions, shading_pos=position.unsqueeze(1))
            N_dot_L_spec = torch.sum(normals.unsqueeze(1) * specular_directions, dim=-1, keepdim=True).clamp(min=0.0)
            specular_pdfs_diffuse = N_dot_L_spec / np.pi
            specular_pdfs_specular = specular_pdfs_raw
            # Specular pdf at the samples of the other two strategies.
            diffuse_pdfs_specular = specular_pdf(diffuse_directions, normals, viewdirs, roughness)
            light_pdfs_specular = specular_pdf(light_directions, normals, viewdirs, roughness)

        # Combined pdf of the balance heuristic: sum_k p_k * pdf_k.
        if use_specular_arm:
            diffuse_combined_pdf = (
                (diffuse_pdfs_diffuse * p_diffuse)
                + (diffuse_pdfs_light * p_light)
                + (diffuse_pdfs_specular * p_specular)
            )
            light_combined_pdf = (
                (light_pdfs_diffuse * p_diffuse)
                + (light_pdfs_light * p_light)
                + (light_pdfs_specular * p_specular)
            )
            specular_combined_pdf = (
                (specular_pdfs_diffuse * p_diffuse)
                + (specular_pdfs_light * p_light)
                + (specular_pdfs_specular * p_specular)
            )

            incident_dirs = torch.cat([diffuse_directions, light_directions, specular_directions], dim=1)
            incident_pdfs = torch.cat([diffuse_combined_pdf, light_combined_pdf, specular_combined_pdf], dim=1)
            # MIS weight: 1 / combined pdf.
            incident_areas = 1.0 / incident_pdfs.clamp_min(1e-6)
            incident_dists = torch.cat([diffuse_dists, light_dists, specular_dists], dim=1)
            # Direct light uses the emitter samples only, weight (denom / n_light) / light_pdf.
            if source_attributed_lights:
                direct_areas = torch.zeros_like(incident_areas)
                direct_areas[:, total_diffuse_samples:total_diffuse_samples + total_light_samples] = (
                    (denom / total_light_samples) / light_pdfs_light.clamp_min(1e-6)
                )
        else:
            diffuse_combined_pdf = (diffuse_pdfs_diffuse * p_diffuse) + (diffuse_pdfs_light * p_light)
            light_combined_pdf = (light_pdfs_diffuse * p_diffuse) + (light_pdfs_light * p_light)

            incident_dirs = torch.cat([diffuse_directions, light_directions], dim=1)
            incident_pdfs = torch.cat([diffuse_combined_pdf, light_combined_pdf], dim=1)
            # MIS weight: 1 / combined pdf.
            incident_areas = 1.0 / incident_pdfs.clamp_min(1e-6)
            incident_dists = torch.cat([diffuse_dists, light_dists], dim=1)
            # Direct light uses the emitter samples only, weight (denom / n_light) / light_pdf.
            if source_attributed_lights:
                direct_areas = torch.zeros_like(incident_areas)
                direct_areas[:, total_diffuse_samples:total_diffuse_samples + total_light_samples] = (
                    (denom / total_light_samples) / light_pdfs_light.clamp_min(1e-6)
                )

    else:
        raise NotImplementedError

    # Emitter radiance along each sampled direction, [N, S, 3].
    if source_attributed_lights:
        direct_chunks = []
        if diffuse_lobe_indices is not None:
            diffuse_direct = envmap(position, diffuse_directions, scene_scale=scene_scale,
                                    light_indices=diffuse_lobe_indices)
            diffuse_direct = diffuse_direct * diffuse_hit_mask.to(diffuse_direct.dtype)
        else:
            diffuse_direct = torch.zeros((B, pipe.diffuse_sample_num, 3), device=position.device, dtype=position.dtype)
        direct_chunks.append(diffuse_direct)

        if pipe.light_sample_num > 0:
            light_direct = envmap(position, light_directions, scene_scale=scene_scale,
                                  light_indices=light_lobe_indices)
            direct_chunks.append(light_direct)

        if use_specular_arm:
            specular_direct = torch.zeros((B, pipe.specular_sample_num, 3), device=position.device, dtype=position.dtype)
            direct_chunks.append(specular_direct)

        global_incident_lights = torch.cat(direct_chunks, dim=1)
    else:
        global_incident_lights = envmap(position, incident_dirs, scene_scale=scene_scale, light_indices=light_indices)
    if direct_areas is None:
        direct_areas = incident_areas

    # Shadow rays start at the shading point.
    trace_origin = position.unsqueeze(1).expand_as(incident_dirs)

    # Shadow rays and visibility.
    s_scale = scene_scale if scene_scale is not None else 1.0
    # Self-intersection offset.
    trace_t_eps = 1e-4 * s_scale

    # Stop each shadow ray just before its light sample.
    shadow_t_max = (incident_dists - pipe.shadow_clearance * s_scale).clamp_min(1e-3 * s_scale)

    if relight:
        # Inference path: the mesh trace returns per-face RGB and zero roughness in `feature`.
        trace_outputs = pc.trace(
            trace_origin, incident_dirs,
            t_min=trace_t_eps,
            t_max=shadow_t_max.squeeze(-1),
        )
        trace_alpha = trace_outputs['alpha'][..., None]
        trace_depth = trace_outputs['depth'][..., None]

        if (
            bool(getattr(pipe, "use_gaussian_raytracer", False))
            and pc.gaussian_raytracer is not None
        ):
            # Visibility from the Gaussian BVH transmittance; `t_eps` scales with the scene.
            t_eps_bvh = float(getattr(pipe, "gaussian_raytracer_t_eps", 2e-2)) * s_scale
            # Per-sample shading normal, for the normal-aware self-hit skip of the BVH.
            rays_n_bvh = normals.unsqueeze(1).expand_as(incident_dirs)
            V_bvh = pc.gaussian_raytracer.transmittance(
                rays_o=trace_origin,
                rays_d=incident_dirs,
                rays_n=rays_n_bvh,
                t_max=shadow_t_max.squeeze(-1),
                t_eps=t_eps_bvh,
            )
            V_bvh = V_bvh.unsqueeze(-1).clamp(0.0, 1.0)

            # Soft blocker mask: sigmoid of the distance difference.
            dist_diff = shadow_t_max - trace_depth
            soft_blocker_mask = torch.sigmoid(dist_diff * (pipe.blocker_sharpness / s_scale))
            sharp_blocker_mask = torch.sigmoid(dist_diff * (pipe.specular_blocker_sharpness / s_scale))
            effective_alpha_sharp = trace_alpha * sharp_blocker_mask
            mesh_v_sharp = (1.0 - effective_alpha_sharp).clamp(0.0, 1.0)
            # Diffuse uses the BVH visibility; specular also applies the sharp mesh cutoff.
            incident_visibility      = V_bvh
            incident_visibility_spec = V_bvh * mesh_v_sharp

        else:
            # Mesh-only visibility. Soft blocker mask: sigmoid of the distance difference.
            dist_diff = shadow_t_max - trace_depth
            soft_blocker_mask  = torch.sigmoid(dist_diff * (pipe.blocker_sharpness / s_scale))
            sharp_blocker_mask = torch.sigmoid(dist_diff * (pipe.specular_blocker_sharpness / s_scale))
            effective_alpha_soft  = trace_alpha * soft_blocker_mask
            effective_alpha_sharp = trace_alpha * sharp_blocker_mask
            incident_visibility      = (1.0 - effective_alpha_soft ).clamp(min=0.0, max=1.0)
            incident_visibility_spec = (1.0 - effective_alpha_sharp).clamp(min=0.0, max=1.0)

        # Indirect term at the mesh hit (its incoming light is zero on this path).
        trace_feature = trace_outputs['feature'] / trace_alpha.clamp_min(1e-6)
        trace_normal = F.normalize(trace_outputs['normal'], dim=-1)
        trace_base_color, trace_roughness = trace_feature.split([3, 1], dim=-1)

        trace_wi = -incident_dirs
        trace_NdotV = (trace_normal * trace_wi).sum(-1, keepdim=True).clamp(0, 1)
        trace_reflected = F.normalize(trace_NdotV * trace_normal * 2 - trace_wi, dim=-1)

        diffuse_light = torch.zeros_like(trace_normal)
        specular_light = torch.zeros_like(trace_reflected)
        trace_diffuse = trace_base_color * diffuse_light

        # Split-sum BRDF lookup.
        fg_uv = torch.cat([trace_NdotV, trace_roughness], -1).clamp(0, 1)
        fg = dr.texture(pc.FG_LUT, fg_uv.reshape(1, -1, 1, 2).contiguous(), filter_mode="linear", boundary_mode="clamp").reshape(*fg_uv.shape)
        trace_specular = specular_light * (f0 * fg[..., 0:1] + fg[..., 1:2])

        local_incident_lights = (trace_diffuse + trace_specular) * trace_alpha
        local_incident_lights = local_incident_lights * soft_blocker_mask

    else:
        # Training path: indirect light is the per-face color returned by the mesh trace.
        trace_outputs = pc.trace(
            trace_origin, incident_dirs,
            t_min=trace_t_eps,
            t_max=shadow_t_max.squeeze(-1),
        )

        trace_alpha = trace_outputs['alpha'][..., None]
        trace_depth = trace_outputs['depth'][..., None]

        if (
            bool(getattr(pipe, "use_gaussian_raytracer", False))
            and pc.gaussian_raytracer is not None
        ):
            # Visibility from the Gaussian BVH transmittance, as in the inference path.
            t_eps_bvh = float(getattr(pipe, "gaussian_raytracer_t_eps", 2e-2)) * s_scale
            rays_n_bvh = normals.unsqueeze(1).expand_as(incident_dirs)
            V_bvh = pc.gaussian_raytracer.transmittance(
                rays_o=trace_origin,
                rays_d=incident_dirs,
                rays_n=rays_n_bvh,
                t_max=shadow_t_max.squeeze(-1),
                t_eps=t_eps_bvh,
            )
            V_bvh = V_bvh.unsqueeze(-1).clamp(0.0, 1.0)

            dist_diff = shadow_t_max - trace_depth
            soft_blocker_mask  = torch.sigmoid(dist_diff * (pipe.blocker_sharpness / s_scale))
            sharp_blocker_mask = torch.sigmoid(dist_diff * (pipe.specular_blocker_sharpness / s_scale))
            effective_alpha_sharp = trace_alpha * sharp_blocker_mask
            mesh_v_sharp = (1.0 - effective_alpha_sharp).clamp(0.0, 1.0)
            # Diffuse uses the BVH visibility; specular also applies the sharp mesh cutoff.
            incident_visibility      = V_bvh
            incident_visibility_spec = V_bvh * mesh_v_sharp

        else:
            # Mesh-only visibility with the soft blocker mask.
            dist_diff = shadow_t_max - trace_depth
            soft_blocker_mask  = torch.sigmoid(dist_diff * (pipe.blocker_sharpness / s_scale))
            sharp_blocker_mask = torch.sigmoid(dist_diff * (pipe.specular_blocker_sharpness / s_scale))
            effective_alpha_soft  = trace_alpha * soft_blocker_mask
            effective_alpha_sharp = trace_alpha * sharp_blocker_mask
            incident_visibility      = (1.0 - effective_alpha_soft ).clamp(min=0.0, max=1.0)
            incident_visibility_spec = (1.0 - effective_alpha_sharp).clamp(min=0.0, max=1.0)

        local_incident_lights = trace_outputs['color']

    # Direct light gated by visibility, Eq. (5), plus the scaled one-bounce indirect light.
    direct_lights      = incident_visibility      * global_incident_lights
    direct_lights_spec = incident_visibility_spec * global_incident_lights
    indirect_lights = pipe.indirect_scale * local_incident_lights
    incident_lights      = direct_lights      + indirect_lights
    incident_lights_spec = direct_lights_spec + indirect_lights

    # BRDF integration.
    n_d_i = (normals[:, None] * incident_dirs).sum(-1, keepdim=True).clamp(min=0)
    if metallic is None:
        f_d = base_color[:, None] / np.pi
    else:
        f_d = (base_color[:, None] * (1 - metallic[:, None])) / np.pi
    f_s = GGX_specular(normals, viewdirs, incident_dirs, base_color, roughness, metallic, fresnel_f0=f0)

    # Transport [N, S, 3]; specular uses the sharp-blocker visibility.
    direct_transport      = direct_lights      * direct_areas   * n_d_i
    direct_transport_spec = direct_lights_spec * direct_areas   * n_d_i
    indirect_transport    = indirect_lights    * incident_areas * n_d_i
    transport      = direct_transport      + indirect_transport
    transport_spec = direct_transport_spec + indirect_transport
    diffuse  = (f_d * transport     ).mean(dim=-2)
    specular = (f_s * transport_spec).mean(dim=-2)

    if training:
        return {
            "diffuse": diffuse,
            "specular": specular,
            "light_direct": direct_lights.mean(dim=1),
        }
    # `light_shadow`: visibility of the emitter samples, weighted by their unoccluded direct transport.
    n_diffuse = pipe.diffuse_sample_num
    n_light = pipe.light_sample_num
    shadow_weight = (global_incident_lights * direct_areas * n_d_i).mean(dim=-1, keepdim=True).clamp_min(0.0)
    if n_light > 0:
        light_vis = incident_visibility[:, n_diffuse:n_diffuse + n_light]
        light_weight = shadow_weight[:, n_diffuse:n_diffuse + n_light].detach()
        weight_sum = light_weight.sum(dim=1)
        weighted_shadow = (light_vis * light_weight).sum(dim=1) / weight_sum.clamp_min(1e-8)
        mean_shadow = light_vis.mean(dim=1)
        light_shadow_val = torch.where(weight_sum > 1e-8, weighted_shadow, mean_shadow)
    else:
        light_shadow_val = incident_visibility.mean(dim=1)
    return {
        "diffuse": diffuse,
        "specular": specular,
        "visibility": incident_visibility.mean(dim=1),
        "light_shadow": light_shadow_val,
        "light": incident_lights.mean(dim=1),
        "light_indirect": local_incident_lights.mean(dim=1),
        "light_direct": direct_lights.mean(dim=1),
    }


def GGX_specular(normal, pts2c, pts2l, base_color, roughness, metallic, fresnel_f0):
    """GGX specular BRDF with Schlick Fresnel.

    normal, pts2c: [N, 3]; pts2l: [N, S, 3]. Returns [N, S, 3].
    """
    L = F.normalize(pts2l, dim=-1)
    V = F.normalize(pts2c, dim=-1)
    H = F.normalize((L + V[:, None, :]) / 2.0, dim=-1)
    N = _front_facing_normal(normal, pts2c)

    NoL = torch.sum(N[:, None, :] * L, dim=-1, keepdim=True).clamp_(1e-6, 1)
    NoV = torch.sum(N * V, dim=-1, keepdim=True).clamp_(1e-6, 1)
    NoH = torch.sum(N[:, None, :] * H, dim=-1, keepdim=True).clamp_(1e-6, 1)
    VoH = torch.sum(V[:, None, :] * H, dim=-1, keepdim=True).clamp_(1e-6, 1)

    # Roughness floor, shared with the specular sampler and pdf.
    roughness = roughness.clamp(min=0.25)
    alpha = roughness * roughness
    alpha2 = alpha * alpha
    k = (alpha + 2 * roughness + 1.0) / 8.0
    if metallic is None:
        # Spherical-Gaussian approximation of the Schlick Fresnel term.
        FMi = ((-5.55473) * VoH - 6.98316) * VoH
        frac0 = fresnel_f0 + (1 - fresnel_f0) * torch.pow(2.0, FMi)
    else:
        fresnel_f0 = fresnel_f0 * (1 - metallic[:, None]) + base_color[:, None] * metallic[:, None]
        frac0 = fresnel_f0 + (1 - fresnel_f0) * torch.pow((1 - VoH), 5)

    frac = frac0 * alpha2[:, None, :]
    nom0 = NoH * NoH * (alpha2[:, None, :] - 1) + 1
    nom1 = NoV * (1 - k) + k
    nom2 = NoL * (1 - k[:, None, :]) + k[:, None, :]
    nom = (4 * np.pi * nom0 * nom0 * nom1[:, None, :] * nom2).clamp_(1e-6, 4 * np.pi)
    return frac / nom
