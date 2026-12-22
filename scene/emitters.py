import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import DBSCAN

from utils.general_utils import load_checkpoint


class LocalAreaEmitters(torch.nn.Module):
    """Ellipsoidal area emitters with an anisotropic super-Gaussian angular emission profile.

    Per-emitter radiance, Eq. (1) of the paper:
        ``L_i(x, omega) = E_i * exp(-(sum_k (omega . k)^2 / sigma_k^2)^rho)``, k in {u, v, w}

    Learnable parameters:
        lobe_pos                      centre
        lobe_emission_params          log RGB emission E
        lobe_rot_params               quaternion [x, y, z, w] -> local basis {u, v, w}
        lobe_scale_params             log ellipsoid radii
        lobe_sigma_{u,v,w}_params     per-axis angular spread (softplus)
        lobe_rho_params               super-Gaussian power (1 + softplus)
    """

    def __init__(self, path=None, device=None, num_lights=32,
                 pc_xyz=None, light_scale=(0.4, 0.4, 0.4), min_roughness=0.08, max_roughness=0.5,
                 activation='exp', init_value=1.0,
                 images=None, depths=None, intrinsics=None, c2w_poses=None, use_image_init=False,
                 light_masks=None, extra_unmasked_lights=0,
                 extra_unmasked_emission_scale=0.08, mask_min_view_support=0.70,
                 rho_max_softplus_pre=-6.0):
        super().__init__()
        self.device = device if device is not None else 'cuda'

        # Upper bound on the pre-softplus rho parameter (rho = 1 + softplus(.)).
        self._rho_max_pre = float(rho_max_softplus_pre)

        # Pad the scale to three ellipsoid radii.
        self.init_light_scale = torch.tensor(light_scale, device=self.device).float()
        if self.init_light_scale.numel() == 1:
            self.init_light_scale = self.init_light_scale.repeat(3)
        elif self.init_light_scale.numel() == 2:
            self.init_light_scale = torch.cat([self.init_light_scale, self.init_light_scale[..., -1:]], dim=-1)

        self.min_roughness = min_roughness
        self.max_roughness = max_roughness
        self.activation_name = activation
        self.area_light_data = None

        if use_image_init and images is not None:
            init_pos, init_quats, init_scales, init_mask_flags, init_emission_color, actual_num_lights, used_mask_init = self._initialize_from_images(
                images, depths, intrinsics, c2w_poses, max_lights=num_lights,
                light_masks=light_masks,
                pc_xyz=pc_xyz,
                extra_unmasked_lights=extra_unmasked_lights,
                extra_unmasked_emission_scale=extra_unmasked_emission_scale,
                mask_min_view_support=mask_min_view_support,
            )
        else:
            init_pos, actual_num_lights = self._initialize_dense_geometry_aware(num_lights, pc_xyz)

            init_quats = torch.zeros((actual_num_lights, 4), device=self.device)
            init_quats[:, 1] = 1.0

            init_scales = torch.log(self.init_light_scale).unsqueeze(0).repeat(actual_num_lights, 1)
            init_mask_flags = torch.zeros((actual_num_lights,), dtype=torch.bool, device=self.device)
            init_emission_color = torch.ones((actual_num_lights, 3), device=self.device)
            used_mask_init = False

        self.num_lobes = actual_num_lights

        self.lobe_pos = nn.Parameter(init_pos, requires_grad=True)
        self.lobe_rot_params = nn.Parameter(init_quats, requires_grad=True)
        self.register_buffer("lobe_init_pos", init_pos.detach().clone())
        self.register_buffer("lobe_mask_init", init_mask_flags.detach().clone().bool())

        init_multiplier = 1.0 if used_mask_init else 10.0
        safe_init = (init_value / max(1, self.num_lobes)) * init_multiplier
        self.lobe_emission_params = nn.Parameter(
            torch.log(torch.full((self.num_lobes, 3), safe_init, device=self.device)
                      * init_emission_color.clamp_min(1e-4) + 1e-6),
            requires_grad=True,
        )

        self.lobe_scale_params = nn.Parameter(init_scales, requires_grad=True)

        # Per-axis angular spread (pre-softplus), initialised broad.
        self.lobe_sigma_u_params = nn.Parameter(torch.full((self.num_lobes, 1), 6.0, device=self.device), requires_grad=True)
        self.lobe_sigma_v_params = nn.Parameter(torch.full((self.num_lobes, 1), 6.0, device=self.device), requires_grad=True)
        self.lobe_sigma_w_params = nn.Parameter(torch.full((self.num_lobes, 1), 6.0, device=self.device), requires_grad=True)

        # Super-Gaussian power, initialised at its upper bound (near-Gaussian falloff).
        self.lobe_rho_params = nn.Parameter(
            torch.full((self.num_lobes, 1), self._rho_max_pre, device=self.device),
            requires_grad=True,
        )

        if path is not None:
            self.load_vpls(path)

    def _initialize_from_images(self, images, depths, intrinsics, c2w_poses,
                                N_c=1000, K=5000, delta_e=0.9,
                                dbscan_eps=0.2, dbscan_min_samples=10,
                                min_points_per_light=50,
                                surface_offset=0.05,
                                mask_surface_offset=0.005,
                                min_axis_radius=0.05,
                                mask_min_axis_radius=0.02,
                                mask_min_normal_radius=0.01,
                                max_lights=None,
                                light_masks=None,
                                pc_xyz=None,
                                extra_unmasked_lights=0,
                                extra_unmasked_emission_scale=0.08,
                                mask_min_view_support=0.70):
        """Initialise emitters from posed images and depths.

        Emitter pixels (from ``light_masks`` if given, otherwise the brightest pixels) are
        unprojected and clustered; each cluster gives a centre, a PCA orientation and radii.
        """
        def rotmat_to_quat(R):
            m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
            m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
            m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
            tr = m00 + m11 + m22
            if tr > 0:
                S = np.sqrt(tr + 1.0) * 2.0
                qw = 0.25 * S
                qx = (m21 - m12) / S
                qy = (m02 - m20) / S
                qz = (m10 - m01) / S
            elif (m00 > m11) and (m00 > m22):
                S = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
                qw = (m21 - m12) / S
                qx = 0.25 * S
                qy = (m01 + m10) / S
                qz = (m02 + m20) / S
            elif m11 > m22:
                S = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
                qw = (m02 - m20) / S
                qx = (m01 + m10) / S
                qy = 0.25 * S
                qz = (m12 + m21) / S
            else:
                S = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
                qw = (m10 - m01) / S
                qx = (m02 + m20) / S
                qy = (m12 + m21) / S
                qz = 0.25 * S
            # Quaternion order is [x, y, z, w].
            q = np.array([qx, qy, qz, qw], dtype=np.float32)
            return q / (np.linalg.norm(q) + 1e-8)

        if light_masks is None:
            light_masks = [None] * len(images)
        elif len(light_masks) != len(images):
            light_masks = list(light_masks)[:len(images)]
            light_masks.extend([None] * (len(images) - len(light_masks)))
        mask_guided_mode = any(m is not None for m in light_masks)

        def robust_rgb_prior(rgb_values):
            if rgb_values is None or len(rgb_values) == 0:
                return np.ones(3, dtype=np.float32)
            rgb_values = np.asarray(rgb_values, dtype=np.float32)
            rgb_values = np.clip(rgb_values[..., :3], 0.0, 1.0)
            luminance = rgb_values.mean(axis=-1)
            valid = luminance > max(1e-4, float(np.percentile(luminance, 25)))
            if valid.sum() < 8:
                valid = luminance > 1e-4
            if valid.sum() == 0:
                return np.ones(3, dtype=np.float32)
            rgb_valid = rgb_values[valid]
            lum_valid = luminance[valid]
            cutoff = float(np.percentile(lum_valid, 65))
            bright = lum_valid >= cutoff
            if bright.sum() >= 8:
                rgb_valid = rgb_valid[bright]
                lum_valid = lum_valid[bright]
            weights = np.maximum(lum_valid, 1e-4)
            color = np.average(rgb_valid, axis=0, weights=weights)
            color = np.clip(color, 1e-4, 1.0)
            # Unit-mean colour: only the chromaticity is seeded.
            return (color / max(float(color.mean()), 1e-4)).astype(np.float32)

        def connected_components(mask_np):
            mask_np = np.asarray(mask_np, dtype=bool)
            Hm, Wm = mask_np.shape
            visited = np.zeros_like(mask_np, dtype=bool)
            comps = []
            for yy in range(Hm):
                for xx in range(Wm):
                    if visited[yy, xx] or not mask_np[yy, xx]:
                        continue
                    stack = [(yy, xx)]
                    visited[yy, xx] = True
                    pixels = []
                    while stack:
                        cy, cx = stack.pop()
                        pixels.append(cy * Wm + cx)
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if dy == 0 and dx == 0:
                                    continue
                                ny, nx = cy + dy, cx + dx
                                if 0 <= ny < Hm and 0 <= nx < Wm and (not visited[ny, nx]) and mask_np[ny, nx]:
                                    visited[ny, nx] = True
                                    stack.append((ny, nx))
                    comps.append(np.asarray(pixels, dtype=np.int64))
            return comps

        all_3d_light_points = []
        all_points_from_mask = []
        all_point_rgbs = []
        cluster_pts = []
        mask_component_records = []
        mask_view_count = sum(m is not None for m in light_masks)
        for view_idx, (img, depth, intrinsic, c2w, light_mask) in enumerate(zip(images, depths, intrinsics, c2w_poses, light_masks)):
            if not torch.is_tensor(img):
                img = torch.tensor(img, device=self.device)
            if not torch.is_tensor(depth):
                depth = torch.tensor(depth, device=self.device)
            if not torch.is_tensor(intrinsic):
                intrinsic = torch.tensor(intrinsic, device=self.device)
            if not torch.is_tensor(c2w):
                c2w = torch.tensor(c2w, device=self.device)

            illum_map = img.mean(dim=-1)
            H, W = illum_map.shape
            flat_illum, flat_depth = illum_map.view(-1), depth.view(-1)

            def brightness_fallback_indices():
                rand_indices = torch.randint(0, H * W, size=(K, N_c), device=self.device)
                best_pixel_idx = rand_indices[torch.arange(K, device=self.device), flat_illum[rand_indices].argmax(dim=1)]
                unique_idx = torch.unique(best_pixel_idx)
                valid_bright = (flat_illum[unique_idx] > delta_e) & (flat_depth[unique_idx] > 0)
                return unique_idx[valid_bright]

            if light_mask is not None:
                if not torch.is_tensor(light_mask):
                    light_mask = torch.tensor(light_mask, device=self.device)
                flat_mask = light_mask.to(self.device).reshape(-1)
                if flat_mask.numel() != flat_depth.numel():
                    mask_2d = light_mask.to(self.device).float()
                    while mask_2d.dim() > 2:
                        mask_2d = mask_2d.squeeze(0)
                    mask_2d = F.interpolate(mask_2d[None, None], size=(H, W), mode='nearest')[0, 0]
                    flat_mask = mask_2d.reshape(-1)
                valid_mask = ((flat_mask > 0.5) & (flat_depth > 0)).reshape(H, W)
                for comp_flat_np in connected_components(valid_mask.detach().cpu().numpy()):
                    if comp_flat_np.size < min_points_per_light:
                        continue
                    comp_idx = torch.tensor(comp_flat_np, dtype=torch.long, device=self.device)
                    if comp_idx.numel() > K:
                        perm = torch.randperm(comp_idx.numel(), device=self.device)[:K]
                        comp_idx = comp_idx[perm]

                    fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
                    y_coords, x_coords, d = comp_idx // W, comp_idx % W, flat_depth[comp_idx]
                    camera_coords = torch.stack([(x_coords - cx) * d / fx, (y_coords - cy) * d / fy, d, torch.ones_like(d)], dim=0)
                    points_3d = (c2w @ camera_coords)[:3, :].T.detach().cpu().numpy()
                    if points_3d.shape[0] < min_points_per_light:
                        continue
                    rgbs = img.reshape(-1, img.shape[-1])[comp_idx][..., :3].detach().cpu().numpy()
                    mask_component_records.append({
                        "view_idx": view_idx,
                        "points": points_3d,
                        "rgbs": rgbs,
                        "center": points_3d.mean(axis=0),
                    })
                continue
            elif mask_guided_mode:
                continue
            else:
                valid_idx = brightness_fallback_indices()
                selected_from_mask = False
            if len(valid_idx) == 0:
                continue

            fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
            y_coords, x_coords, d = valid_idx // W, valid_idx % W, flat_depth[valid_idx]

            camera_coords = torch.stack([(x_coords - cx) * d / fx, (y_coords - cy) * d / fy, d, torch.ones_like(d)], dim=0)
            points_3d = (c2w @ camera_coords)[:3, :].T.cpu().numpy()
            all_3d_light_points.append(points_3d)
            all_points_from_mask.append(
                np.full((points_3d.shape[0],), selected_from_mask, dtype=bool)
            )
            all_point_rgbs.append(img.reshape(-1, img.shape[-1])[valid_idx][..., :3].detach().cpu().numpy())

        if mask_component_records:
            component_centers = np.stack([r["center"] for r in mask_component_records], axis=0)
            component_labels = DBSCAN(eps=dbscan_eps, min_samples=1).fit(component_centers).labels_
            support_frac = float(np.clip(mask_min_view_support, 0.0, 1.0))
            min_supported_views = max(1, int(np.ceil(support_frac * max(1, mask_view_count))))
            mask_groups = []
            rejected_same_view_merge = 0
            rejected_low_support = 0
            for label in sorted(set(component_labels)):
                records = [r for r, lbl in zip(mask_component_records, component_labels) if lbl == label]
                supported_views = {r["view_idx"] for r in records}
                # Reject groups that merge several mask components of the same view.
                if len(records) != len(supported_views):
                    rejected_same_view_merge += 1
                    continue
                if len(supported_views) < min_supported_views:
                    rejected_low_support += 1
                    continue
                pts = np.concatenate([r["points"] for r in records], axis=0)
                rgbs = np.concatenate([r["rgbs"] for r in records], axis=0)
                if pts.shape[0] >= min_points_per_light:
                    mask_groups.append((pts, True, rgbs, len(supported_views)))

            if max_lights is not None and len(mask_groups) > max_lights:
                mask_groups = sorted(mask_groups, key=lambda item: len(item[0]), reverse=True)[:max_lights]
            cluster_pts = [(pts, from_mask, rgbs) for pts, from_mask, rgbs, _ in mask_groups]
            if cluster_pts:
                all_3d_light_points = []
            print(
                "[emitters] mask init: "
                f"components={len(mask_component_records)}, accepted={len(cluster_pts)}, "
                f"required_views={min_supported_views}/{max(1, mask_view_count)}, "
                f"rejected_same_view_merge={rejected_same_view_merge}, "
                f"rejected_low_support={rejected_low_support}"
            )

        if not all_3d_light_points and mask_guided_mode and not cluster_pts and not mask_component_records:
            for img, depth, intrinsic, c2w in zip(images, depths, intrinsics, c2w_poses):
                if not torch.is_tensor(img):
                    img = torch.tensor(img, device=self.device)
                if not torch.is_tensor(depth):
                    depth = torch.tensor(depth, device=self.device)
                if not torch.is_tensor(intrinsic):
                    intrinsic = torch.tensor(intrinsic, device=self.device)
                if not torch.is_tensor(c2w):
                    c2w = torch.tensor(c2w, device=self.device)

                illum_map = img.mean(dim=-1)
                H, W = illum_map.shape
                flat_illum, flat_depth = illum_map.view(-1), depth.view(-1)
                rand_indices = torch.randint(0, H * W, size=(K, N_c), device=self.device)
                best_pixel_idx = rand_indices[torch.arange(K, device=self.device), flat_illum[rand_indices].argmax(dim=1)]
                unique_idx = torch.unique(best_pixel_idx)
                valid_bright = (flat_illum[unique_idx] > delta_e) & (flat_depth[unique_idx] > 0)
                valid_idx = unique_idx[valid_bright]
                if len(valid_idx) == 0:
                    continue

                fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
                y_coords, x_coords, d = valid_idx // W, valid_idx % W, flat_depth[valid_idx]
                camera_coords = torch.stack([(x_coords - cx) * d / fx, (y_coords - cy) * d / fy, d, torch.ones_like(d)], dim=0)
                points_3d = (c2w @ camera_coords)[:3, :].T.cpu().numpy()
                all_3d_light_points.append(points_3d)
                all_points_from_mask.append(np.zeros((points_3d.shape[0],), dtype=bool))
                all_point_rgbs.append(img.reshape(-1, img.shape[-1])[valid_idx][..., :3].detach().cpu().numpy())

        if not all_3d_light_points and not cluster_pts:
            return (torch.zeros((1, 3), device=self.device),
                    torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=self.device),
                    torch.log(self.init_light_scale).unsqueeze(0),
                    torch.zeros((1,), dtype=torch.bool, device=self.device),
                    torch.ones((1, 3), device=self.device),
                    1, False)

        if all_3d_light_points:
            all_3d_light_points = np.concatenate(all_3d_light_points, axis=0)
            all_points_from_mask = np.concatenate(all_points_from_mask, axis=0)
            all_point_rgbs = np.concatenate(all_point_rgbs, axis=0)
            labels = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples).fit(all_3d_light_points).labels_

            # Pose and scale are fit after merging, on the merged points.
            cluster_pts = []
            for label in set(labels):
                if label == -1:
                    continue
                pts = all_3d_light_points[labels == label]
                if len(pts) < min_points_per_light:
                    continue
                cluster_mask_frac = float(np.mean(all_points_from_mask[labels == label]))
                rgbs = all_point_rgbs[labels == label]
                cluster_pts.append((pts, cluster_mask_frac > 0.5, rgbs))

            if max_lights is not None and len(cluster_pts) > max_lights:
                cluster_pts = self._merge_smallest_clusters(cluster_pts, max_lights)

        init_pos, init_quats, init_scales, init_mask_flags, init_emission_colors = [], [], [], [], []
        used_mask_init = False
        for cluster_points, cluster_from_mask, cluster_rgbs in cluster_pts:
            used_mask_init = used_mask_init or cluster_from_mask
            center = np.mean(cluster_points, axis=0)
            centered = cluster_points - center
            U, S, Vt = np.linalg.svd(centered, full_matrices=False)
            right, up = Vt[0, :], Vt[1, :]
            normal = np.cross(right, up)

            if normal[1] > 0:
                normal, up = -normal, -up
            offset = mask_surface_offset if cluster_from_mask else surface_offset
            center = center + (normal * offset)

            quat = rotmat_to_quat(np.column_stack((right, up, normal)))

            # Radii along the PCA axes, floored to avoid near-zero-area emitters.
            if cluster_from_mask:
                # Robust percentiles limit the effect of outlier mask/depth pixels.
                proj_x = centered @ right
                proj_y = centered @ up
                proj_z = centered @ normal
                rad_x = max(float((np.percentile(proj_x, 98) - np.percentile(proj_x, 2)) / 2.0), mask_min_axis_radius)
                rad_y = max(float((np.percentile(proj_y, 98) - np.percentile(proj_y, 2)) / 2.0), mask_min_axis_radius)
                rad_z = max(float((np.percentile(proj_z, 98) - np.percentile(proj_z, 2)) / 2.0), mask_min_normal_radius)
            else:
                rad_x = max(float(np.ptp(centered @ right) / 2.0), min_axis_radius)
                rad_y = max(float(np.ptp(centered @ up) / 2.0), min_axis_radius)
                rad_z = max(float(np.ptp(centered @ normal) / 2.0), min_axis_radius)
            init_scales.append(np.log([rad_x, rad_y, rad_z]))

            init_pos.append(center)
            init_quats.append(quat)
            init_mask_flags.append(cluster_from_mask)
            init_emission_colors.append(robust_rgb_prior(cluster_rgbs) if cluster_from_mask else np.ones(3, dtype=np.float32))

        if not init_pos:
            return (torch.zeros((1, 3), device=self.device),
                    torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=self.device),
                    torch.log(self.init_light_scale).unsqueeze(0),
                    torch.zeros((1,), dtype=torch.bool, device=self.device),
                    torch.ones((1, 3), device=self.device),
                    1, False)

        # Extra dim emitters on unmasked geometry, placed by farthest-point selection.
        if used_mask_init and pc_xyz is not None and extra_unmasked_lights > 0:
            remaining = int(extra_unmasked_lights)
            if max_lights is not None:
                remaining = min(remaining, max(0, int(max_lights) - len(init_pos)))

            if remaining > 0:
                pc = pc_xyz.detach() if torch.is_tensor(pc_xyz) else torch.tensor(pc_xyz, device=self.device)
                pc = pc.to(self.device, dtype=torch.float32)
                if pc.numel() > 0:
                    pool_n = min(int(pc.shape[0]), 20000)
                    perm = torch.randperm(pc.shape[0], device=self.device)[:pool_n]
                    candidates = pc[perm]

                    bounds_src = pc if pc.shape[0] <= 200000 else candidates
                    lo = torch.quantile(bounds_src, 0.02, dim=0)
                    hi = torch.quantile(bounds_src, 0.98, dim=0)
                    in_bounds = ((candidates >= lo) & (candidates <= hi)).all(dim=-1)
                    candidates = candidates[in_bounds]

                    if candidates.shape[0] > 0:
                        existing = torch.tensor(np.array(init_pos), dtype=torch.float32, device=self.device)
                        scene_diag = torch.norm(hi - lo).clamp_min(1e-6)
                        min_sep = torch.clamp(scene_diag * 0.08, min=0.10)
                        extra_radius = float(torch.clamp(scene_diag * 0.03, min=0.08, max=0.25).item())
                        extra_normal_radius = float(torch.clamp(scene_diag * 0.005, min=0.015, max=0.04).item())

                        local_pool_n = min(int(pc.shape[0]), 50000)
                        local_pool = pc[torch.randperm(pc.shape[0], device=self.device)[:local_pool_n]]

                        for _ in range(remaining):
                            nearest_existing = torch.cdist(candidates, existing).min(dim=1)[0]
                            best_idx = torch.argmax(nearest_existing)
                            if nearest_existing[best_idx] < min_sep:
                                break

                            center_t = candidates[best_idx]
                            neighbor_count = min(64, int(local_pool.shape[0]))
                            neighbor_dist = torch.norm(local_pool - center_t[None], dim=-1)
                            nn_idx = torch.topk(neighbor_dist, k=neighbor_count, largest=False).indices
                            local_points = local_pool[nn_idx].detach().cpu().numpy()

                            center = center_t.detach().cpu().numpy()
                            centered_local = local_points - local_points.mean(axis=0, keepdims=True)
                            try:
                                _, _, Vt_local = np.linalg.svd(centered_local, full_matrices=False)
                                right = Vt_local[0]
                                normal = Vt_local[-1]
                                up = np.cross(normal, right)
                                up = up / (np.linalg.norm(up) + 1e-8)
                                normal = normal / (np.linalg.norm(normal) + 1e-8)
                                if normal[1] > 0:
                                    normal, up = -normal, -up
                            except Exception:
                                right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                                up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                                normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)

                            center = center + normal * min(float(surface_offset), 0.02)
                            quat = rotmat_to_quat(np.column_stack((right, up, normal)))

                            init_pos.append(center)
                            init_quats.append(quat)
                            init_scales.append(np.log([extra_radius, extra_radius, extra_normal_radius]))
                            init_mask_flags.append(False)
                            init_emission_colors.append(np.full(3, float(extra_unmasked_emission_scale), dtype=np.float32))

                            existing = torch.cat([existing, center_t[None]], dim=0)

        actual_num = len(init_pos)
        print(f"[emitters] initialized {actual_num} emitters from images")
        return (torch.tensor(np.array(init_pos), dtype=torch.float32, device=self.device),
                torch.tensor(np.array(init_quats), dtype=torch.float32, device=self.device),
                torch.tensor(np.array(init_scales), dtype=torch.float32, device=self.device),
                torch.tensor(np.array(init_mask_flags), dtype=torch.bool, device=self.device),
                torch.tensor(np.array(init_emission_colors), dtype=torch.float32, device=self.device),
                actual_num, used_mask_init)

    @staticmethod
    def _merge_smallest_clusters(cluster_pts, max_lights):
        """Merge the smallest cluster into its nearest larger neighbour until ``max_lights`` remain."""
        clusters = list(cluster_pts)
        carries_mask_flag = bool(clusters) and isinstance(clusters[0], tuple)

        def _points(cluster):
            return cluster[0] if carries_mask_flag else cluster

        while len(clusters) > max_lights:
            sizes = np.array([len(_points(c)) for c in clusters])
            small_idx = int(sizes.argmin())
            small_size = int(sizes[small_idx])
            small_center = _points(clusters[small_idx]).mean(axis=0)

            cand_idx = [i for i in range(len(clusters))
                        if i != small_idx and sizes[i] > small_size]
            if not cand_idx:
                cand_idx = [i for i in range(len(clusters)) if i != small_idx]

            centers = np.stack([_points(clusters[i]).mean(axis=0) for i in cand_idx], axis=0)
            dists = np.linalg.norm(centers - small_center[None], axis=-1)
            target_idx = cand_idx[int(dists.argmin())]

            if carries_mask_flag:
                target_pts, target_from_mask, target_rgb = clusters[target_idx]
                small_pts, small_from_mask, small_rgb = clusters[small_idx]
                clusters[target_idx] = (
                    np.concatenate([target_pts, small_pts], axis=0),
                    target_from_mask or small_from_mask,
                    np.concatenate([target_rgb, small_rgb], axis=0),
                )
            else:
                clusters[target_idx] = np.concatenate([clusters[target_idx], clusters[small_idx]], axis=0)
            clusters.pop(small_idx)
        return clusters

    def _initialize_dense_geometry_aware(self, requested_num_lights, xyz, ceiling_margin=0.2, geometry_tolerance=0.4):
        """Place emitters on an XY grid near scene geometry, just below the upper scene height."""
        if xyz is None:
            raise ValueError("pc_xyz required")
        min_xy, max_xy = xyz[:, :2].min(dim=0)[0], xyz[:, :2].max(dim=0)[0]
        grid_res = int(np.sqrt(requested_num_lights * 3)) + 5
        x = torch.linspace(min_xy[0].item(), max_xy[0].item(), grid_res, device=self.device)
        y = torch.linspace(min_xy[1].item(), max_xy[1].item(), grid_res, device=self.device)
        xx, yy = torch.meshgrid(x, y, indexing='ij')
        candidate_xy = torch.stack([xx.flatten(), yy.flatten()], dim=-1)

        scene_xy = xyz[torch.randperm(xyz.shape[0], device=self.device)[:50000], :2]
        dist_matrix = torch.cdist(candidate_xy, scene_xy)
        valid_xy = candidate_xy[dist_matrix.min(dim=1)[0] < geometry_tolerance]

        actual_num_lights = len(valid_xy)
        if actual_num_lights >= requested_num_lights:
            valid_xy = valid_xy[torch.randperm(actual_num_lights, device=self.device)[:requested_num_lights]]
            actual_num_lights = requested_num_lights

        z_height = torch.full((actual_num_lights, 1), torch.quantile(xyz[:, 2].float(), 0.85).item() - ceiling_margin, device=self.device)
        return torch.cat([valid_xy, z_height], dim=-1), actual_num_lights

    def _quaternion_to_matrix(self, q):
        """Rotation matrices from [x, y, z, w] quaternions."""
        x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        xx, yy, zz = x*x, y*y, z*z
        xy, xz, yz = x*y, x*z, y*z
        wx, wy, wz = w*x, w*y, w*z
        row0 = torch.stack([1 - 2*(yy + zz), 2*(xy - wz), 2*(xz + wy)], dim=-1)
        row1 = torch.stack([2*(xy + wz), 1 - 2*(xx + zz), 2*(yz - wx)], dim=-1)
        row2 = torch.stack([2*(xz - wy), 2*(yz + wx), 1 - 2*(xx + yy)], dim=-1)
        return torch.stack([row0, row1, row2], dim=-2)

    @torch.no_grad()
    def clamp_safe_parameters(self):
        """Clamp learnable parameters into ranges that keep activations stable."""
        self.lobe_scale_params.clamp_(min=-4.6, max=0.916)
        self.lobe_emission_params.clamp_(min=-10.0, max=10.0)
        # Lower bound keeps the angular widths from collapsing.
        self.lobe_sigma_u_params.clamp_(min=0.0, max=10.0)
        self.lobe_sigma_v_params.clamp_(min=0.0, max=10.0)
        self.lobe_sigma_w_params.clamp_(min=0.0, max=10.0)
        # rho <= 1 + softplus(self._rho_max_pre)
        self.lobe_rho_params.data.clamp_(max=self._rho_max_pre)

    def get_params(self):
        """Return activated ``(pos, w_axis, u_axis, v_axis, emission, sigma_u, sigma_v,
        sigma_w, scales, rot_mats, rho)``; ``rot_mats`` columns are ``(u, v, w)``.
        """
        pos = self.lobe_pos
        emission = torch.exp(self.lobe_emission_params)
        scales = torch.exp(self.lobe_scale_params)
        rot_mats = self._quaternion_to_matrix(F.normalize(self.lobe_rot_params, dim=-1))
        u_axis = rot_mats[..., 0]
        v_axis = rot_mats[..., 1]
        w_axis = rot_mats[..., 2]
        sigma_u_pre = self.lobe_sigma_u_params.clamp(min=0.0, max=10.0)
        sigma_v_pre = self.lobe_sigma_v_params.clamp(min=0.0, max=10.0)
        sigma_w_pre = self.lobe_sigma_w_params.clamp(min=0.0, max=10.0)
        # sigma_k = softplus(.) + eps
        sigma_u = F.softplus(sigma_u_pre) + 0.001
        sigma_v = F.softplus(sigma_v_pre) + 0.001
        sigma_w = F.softplus(sigma_w_pre) + 0.001
        rho_pre = self.lobe_rho_params.clamp(max=self._rho_max_pre)
        # rho = 1 + softplus(.) >= 1
        rho = 1.0 + F.softplus(rho_pre)
        return pos, w_axis, u_axis, v_axis, emission, sigma_u, sigma_v, sigma_w, scales, rot_mats, rho

    def __call__(self, x, l=None, light_indices=None, mode='direct', **kwargs):
        """Radiance reaching ``x`` from the emitters: ``E_i * SG_i(omega) * attenuation(dist)``.

        Summed over emitters, or one emitter per direction when ``light_indices`` matches ``l``.
        """
        if l is None: raise ValueError("Incident direction 'l' required")
        if x.dim() == 2: x = x.unsqueeze(1)
        rays_o = x.expand(l.shape)

        pos, w_axis, u_axis, v_axis, emission, sigma_u, sigma_v, sigma_w, scales, _, rho = self.get_params()

        # Per-sample emitter indices: evaluate one emitter per direction.
        if torch.is_tensor(light_indices):
            sample_indices = light_indices.to(device=self.device, dtype=torch.long)
            if sample_indices.dim() == l.dim() and sample_indices.shape[-1] == 1:
                sample_indices = sample_indices.squeeze(-1)
            if tuple(sample_indices.shape) == tuple(l.shape[:-1]):
                if x.dim() == 2:
                    rays_o_sel = x.unsqueeze(1).expand_as(l)
                else:
                    rays_o_sel = x.expand_as(l)

                sample_indices = sample_indices.clamp(0, pos.shape[0] - 1)
                pos_sel = pos[sample_indices]
                emission_sel = emission[sample_indices]
                u_sel = u_axis[sample_indices]
                v_sel = v_axis[sample_indices]
                w_sel = w_axis[sample_indices]
                sigma_u_sel = sigma_u[sample_indices]
                sigma_v_sel = sigma_v[sample_indices]
                sigma_w_sel = sigma_w[sample_indices]
                scales_sel = scales[sample_indices]
                rho_sel = rho[sample_indices]

                to_surface = rays_o_sel - pos_sel
                dist_sq = torch.sum(to_surface ** 2, dim=-1, keepdim=True)
                dist = torch.sqrt(dist_sq + 1e-6)
                omega = to_surface / dist

                dot_u = torch.sum(omega * u_sel, dim=-1, keepdim=True)
                dot_v = torch.sum(omega * v_sel, dim=-1, keepdim=True)
                dot_w = torch.sum(omega * w_sel, dim=-1, keepdim=True)
                core = ((dot_u ** 2) / (sigma_u_sel ** 2)
                        + (dot_v ** 2) / (sigma_v_sel ** 2)
                        + (dot_w ** 2) / (sigma_w_sel ** 2))
                sg_intensity = torch.exp(-torch.pow(core + 1e-7, rho_sel))

                s_scale = kwargs.get('scene_scale', None) or 1.0
                light_radius = torch.max(scales_sel, dim=-1, keepdim=True)[0]
                normalized_dist_sq = dist_sq / (s_scale ** 2)
                clamped_radius_sq = ((light_radius / s_scale) ** 2).clamp(min=(0.05 / s_scale) ** 2)
                attenuation = 1.0 / (normalized_dist_sq + clamped_radius_sq + 1e-8)
                return emission_sel * sg_intensity * attenuation

        if light_indices is not None:
            pos, emission = pos[light_indices], emission[light_indices]
            w_axis, u_axis, v_axis = w_axis[light_indices], u_axis[light_indices], v_axis[light_indices]
            sigma_u, sigma_v, sigma_w = sigma_u[light_indices], sigma_v[light_indices], sigma_w[light_indices]
            scales = scales[light_indices]
            rho = rho[light_indices]

        num_lights = emission.shape[0]
        pos = pos.view(1, 1, num_lights, 3)
        emission = emission.view(1, 1, num_lights, 3)
        w_axis = w_axis.view(1, 1, num_lights, 3)
        u_axis = u_axis.view(1, 1, num_lights, 3)
        v_axis = v_axis.view(1, 1, num_lights, 3)
        sigma_u = sigma_u.view(1, 1, num_lights, 1)
        sigma_v = sigma_v.view(1, 1, num_lights, 1)
        sigma_w = sigma_w.view(1, 1, num_lights, 1)
        rho = rho.view(1, 1, num_lights, 1)

        # omega: unit direction from each emitter centre to the shading point.
        to_surface = rays_o.unsqueeze(-2) - pos
        dist_sq = torch.sum(to_surface ** 2, dim=-1, keepdim=True)
        dist = torch.sqrt(dist_sq + 1e-6)
        omega = to_surface / dist

        dot_u = torch.sum(omega * u_axis, dim=-1, keepdim=True)
        dot_v = torch.sum(omega * v_axis, dim=-1, keepdim=True)
        dot_w = torch.sum(omega * w_axis, dim=-1, keepdim=True)

        # Anisotropic super-Gaussian profile, Eq. (1) of the paper; 1e-7 guards 0^rho.
        core = ((dot_u ** 2) / (sigma_u ** 2)
                + (dot_v ** 2) / (sigma_v ** 2)
                + (dot_w ** 2) / (sigma_w ** 2))
        sg_intensity = torch.exp(-torch.pow(core + 1e-7, rho))

        # Smooth 1/r^2 distance attenuation, clamped by the largest emitter radius.
        s_scale = kwargs.get('scene_scale', None) or 1.0
        light_radius = torch.max(scales, dim=-1)[0].view(1, 1, num_lights, 1)
        normalized_dist_sq = dist_sq / (s_scale ** 2)
        clamped_radius_sq = ((light_radius / s_scale) ** 2).clamp(min=(0.05 / s_scale) ** 2)
        attenuation = 1.0 / (normalized_dist_sq + clamped_radius_sq + 1e-8)

        radiance = emission * sg_intensity * attenuation
        return torch.sum(radiance, dim=-2)

    def capture(self):
        """Return the state consumed by ``restore``."""
        return {
            "state_dict": self.state_dict(),
            "num_lights": self.num_lobes,
            "light_scale": self.init_light_scale,
            "min_roughness": self.min_roughness,
            "max_roughness": self.max_roughness,
            "activation": self.activation_name,
        }

    def restore(self, model_args):
        """Recreate the parameter tensors with the saved emitter count, then load the weights."""
        self.num_lobes = model_args['num_lights']
        self.init_light_scale = model_args.get('light_scale', torch.tensor([0.25, 0.25, 0.25]))
        self.lobe_pos = nn.Parameter(torch.zeros(self.num_lobes, 3, device=self.device))
        self.lobe_rot_params = nn.Parameter(torch.zeros(self.num_lobes, 4, device=self.device))
        self.lobe_emission_params = nn.Parameter(torch.zeros(self.num_lobes, 3, device=self.device))
        self.lobe_scale_params = nn.Parameter(torch.zeros(self.num_lobes, 3, device=self.device))
        self.lobe_sigma_u_params = nn.Parameter(torch.full((self.num_lobes, 1), 6.0, device=self.device))
        self.lobe_sigma_v_params = nn.Parameter(torch.full((self.num_lobes, 1), 6.0, device=self.device))
        self.lobe_sigma_w_params = nn.Parameter(torch.full((self.num_lobes, 1), 6.0, device=self.device))
        self.lobe_rho_params = nn.Parameter(torch.full((self.num_lobes, 1), self._rho_max_pre, device=self.device))
        self.lobe_init_pos = torch.zeros(self.num_lobes, 3, device=self.device)
        self.lobe_mask_init = torch.zeros(self.num_lobes, dtype=torch.bool, device=self.device)
        self.load_state_dict(model_args['state_dict'], strict=False)

    def load_vpls(self, path):
        """Load emitter parameters from a checkpoint file, if it exists."""
        if not os.path.exists(path):
            return
        checkpoint = load_checkpoint(path, map_location=self.device)
        if 'state_dict' in checkpoint:
            self.restore(checkpoint)
        else:
            self.load_state_dict(checkpoint, strict=False)

    def update_pdf(self):
        """Cache the flux-importance PMF ``P(i) ~ mean(E_i) * area_i`` used to sample emitters."""
        with torch.no_grad():
            _, _, _, _, emission, _, _, _, scales, _, _ = self.get_params()
            radiance = emission.mean(dim=-1)
            # Ellipsoid area approximated as 4 pi (s_x s_y s_z)^(2/3).
            area = 4 * np.pi * (scales[:, 0] * scales[:, 1] * scales[:, 2]) ** (2.0 / 3.0)
            # 1e-12 keeps the PMF strictly positive.
            w = radiance * area + 1e-12
            self._pdf = w / w.sum()

    def _fibonacci_sphere_pts(self, n):
        """Golden-ratio spiral on the unit sphere -> [n, 3]."""
        delta = np.pi * (3.0 - np.sqrt(5.0))
        idx = torch.arange(n, dtype=torch.float32, device=self.device)
        z = 1.0 - 2.0 * (idx + 0.5) / float(n)
        r = torch.sqrt((1.0 - z * z).clamp(min=0.0))
        theta = delta * idx
        return torch.stack([r * torch.cos(theta), r * torch.sin(theta), z], dim=-1)

    def _random_so3_matrices(self, B):
        """Uniform random rotations (Shoemake) -> [B, 3, 3]."""
        u = torch.rand(B, 3, device=self.device)
        s1 = torch.sqrt(1.0 - u[:, 0])
        s2 = torch.sqrt(u[:, 0])
        two_pi = 2.0 * np.pi
        quat = torch.stack([
            s1 * torch.sin(two_pi * u[:, 1]),
            s1 * torch.cos(two_pi * u[:, 1]),
            s2 * torch.sin(two_pi * u[:, 2]),
            s2 * torch.cos(two_pi * u[:, 2]),
        ], dim=-1)
        # Quaternion order is (x, y, z, w).
        return self._quaternion_to_matrix(quat)

    def sample_world_points(self, shading_pos=None, total_samples_per_pixel=1, batch_size=None,
                            random_rotate=None):
        """Sample points on the emitter ellipsoids, with emitters chosen by flux importance.

        Returns positions, outward normals, emission and emitter indices per sample.
        """
        if batch_size is None:
            return None

        # Refresh the PMF shared with ``light_pdf``.
        self.update_pdf()

        pos, _, _, _, emission, _, _, _, scales, rot_mats, _ = self.get_params()
        total = int(total_samples_per_pixel)

        # Stratified inverse-CDF emitter selection.
        pdf = self._pdf
        cdf = torch.cumsum(pdf, dim=0)
        cdf[-1] = 1.0
        strata = torch.arange(total, dtype=pdf.dtype, device=self.device)
        # Jitter only in training so that inference is deterministic.
        if random_rotate is None:
            random_rotate = self.training
        if random_rotate:
            u = (strata.unsqueeze(0) + torch.rand(batch_size, 1, device=self.device, dtype=pdf.dtype)) / float(total)
        else:
            u = ((strata + 0.5) / float(total)).unsqueeze(0).expand(batch_size, -1)
        sample_idx = torch.searchsorted(cdf, u.contiguous()).clamp(max=pos.shape[0] - 1)
        sel_pos = pos[sample_idx]
        sel_scales = scales[sample_idx]
        sel_rot = rot_mats[sample_idx]
        sel_emission = emission[sample_idx]

        sphere_pts = self._fibonacci_sphere_pts(total)  # [total, 3]

        if random_rotate:
            R = self._random_so3_matrices(batch_size)  # [B, 3, 3]
            local_u = torch.einsum('bij, tj -> bti', R, sphere_pts)
        else:
            local_u = sphere_pts.unsqueeze(0).expand(batch_size, -1, -1)

        local_offset = local_u * sel_scales
        world_offset = torch.matmul(sel_rot, local_offset.unsqueeze(-1)).squeeze(-1)
        pos_batch = sel_pos + world_offset

        # Outward normal = normalize(R (u / s)).
        local_normal = local_u / (sel_scales + 1e-6)
        world_normal_unnorm = torch.matmul(sel_rot, local_normal.unsqueeze(-1)).squeeze(-1)
        G = torch.sqrt(torch.sum(world_normal_unnorm * world_normal_unnorm, dim=-1, keepdim=True) + 1e-12)
        normals_batch = world_normal_unnorm / G

        return pos_batch, normals_batch, sel_emission, sample_idx

    def light_pdf(self, direction, shading_pos=None):
        """Direction-independent surrogate pdf for MIS:
        ``sum_i P(i) * ||x - c_i||^2 / area_i`` -> [..., 1].
        """
        if not hasattr(self, '_pdf'):
            self.update_pdf()

        prefix = direction.shape[:-1]
        N = direction.reshape(-1, 3).shape[0]

        pos, _, _, _, _, _, _, _, scales, _, _ = self.get_params()
        # Same area approximation as ``update_pdf``.
        area = 4.0 * np.pi * (scales[:, 0] * scales[:, 1] * scales[:, 2]) ** (2.0 / 3.0)

        if shading_pos is not None:
            x_flat = shading_pos.expand(*direction.shape).reshape(-1, 3)  # [N, 3]
            diff = x_flat.unsqueeze(1) - pos.unsqueeze(0)  # [N, M, 3]
            dist_sq = torch.sum(diff * diff, dim=-1)  # [N, M]
        else:
            dist_sq = torch.sum(pos ** 2, dim=-1).unsqueeze(0).expand(N, -1)

        pdf_lobe = dist_sq / (area.unsqueeze(0) + 1e-8)  # [N, M]
        pdf = torch.sum(self._pdf.unsqueeze(0) * pdf_lobe, dim=-1)  # [N]
        return pdf.reshape(*prefix, 1)

    def compute_regularization_loss(self, lambda_sparsity=1e-3, lambda_area=1e-4, lambda_repulsion=1e-3,
                                    lambda_surface_snap=1e-2, lambda_white=1e-3, lambda_downward=0.0,
                                    lambda_bounds=1e-2, lambda_mask_anchor=0.0, mask_anchor_radius=0.15,
                                    lambda_balance=0.0, lobe_cap_ratio=3.0,
                                    room_bounds=None, gaussians=None):
        """Sum of the soft emitter priors; returns None when the total is zero."""
        pos, _, _, _, emission, _, _, _, scales, _, _ = self.get_params()
        loss = torch.tensor(0.0, device=self.device)

        if lambda_sparsity > 0:
            loss += lambda_sparsity * emission.mean(dim=-1).sum()

        if lambda_area > 0:
            loss += lambda_area * (scales ** 2).sum(dim=-1).mean()

        if lambda_surface_snap > 0 and gaussians is not None:
            scene_xyz = gaussians.get_xyz.detach()
            samp = scene_xyz[torch.randint(0, scene_xyz.shape[0], (min(5000, scene_xyz.shape[0]),), device=self.device)]
            min_dists = torch.cdist(pos.unsqueeze(0), samp.unsqueeze(0)).squeeze(0).min(dim=1)[0]
            max_scale = scales.max(dim=-1)[0]
            loss += lambda_surface_snap * ((min_dists - (max_scale + 0.05)) ** 2).mean()

        if lambda_repulsion > 0 and pos.shape[0] > 1:
            dist_sq = torch.sum((pos.unsqueeze(1) - pos.unsqueeze(0)) ** 2, dim=-1)
            loss += lambda_repulsion * (torch.exp(-dist_sq / (2 * 0.2 ** 2)) * (1 - torch.eye(pos.shape[0], device=pos.device))).mean()

        if lambda_white > 0:
            # Small spread across channels, i.e. near-white emission.
            loss += lambda_white * (emission.max(dim=-1)[0] - emission.min(dim=-1)[0]).mean()

        if lambda_bounds > 0 and room_bounds is not None:
            min_b, max_b = torch.tensor(room_bounds[0], device=self.device), torch.tensor(room_bounds[1], device=self.device)
            loss += lambda_bounds * (F.relu(min_b - pos) + F.relu(pos - max_b)).sum(dim=-1).mean()

        if lambda_mask_anchor > 0 and hasattr(self, "lobe_mask_init"):
            mask_init = self.lobe_mask_init
            if mask_init.numel() == pos.shape[0] and mask_init.any():
                anchor_radius = max(float(mask_anchor_radius), 1e-6)
                delta = (pos[mask_init] - self.lobe_init_pos[mask_init]) / anchor_radius
                loss += lambda_mask_anchor * torch.sum(delta * delta, dim=-1).mean()

        # Penalise emitters whose flux exceeds lobe_cap_ratio times the detached mean flux.
        if lambda_balance > 0 and emission.shape[0] > 1:
            per_lobe_flux = emission.sum(dim=-1)  # [N]
            cap = lobe_cap_ratio * per_lobe_flux.mean().detach()
            excess = (per_lobe_flux - cap).clamp(min=0.0)
            loss += lambda_balance * excess.mean()

        return loss if loss > 0 else None

    def _surgery_optimizer(self, optimizer, new_params_map, mask_keep, mask_split):
        """Swap resized emitter parameters into the optimizer, carrying over the Adam moments."""
        param_id_to_name = {id(getattr(self, k)): k for k in new_params_map.keys()}
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if id(p) in param_id_to_name:
                    name = param_id_to_name[id(p)]
                    new_data = new_params_map[name]
                    stored = optimizer.state.get(p, None)
                    if stored is not None:
                        for k in ["exp_avg", "exp_avg_sq"]:
                            if k in stored:
                                old_st = stored[k]
                                stored[k] = torch.cat([old_st[mask_keep], old_st[mask_split], old_st[mask_split]], dim=0) if mask_split.any() else old_st[mask_keep]
                        del optimizer.state[p]
                        new_param = nn.Parameter(new_data.requires_grad_(True))
                        optimizer.state[new_param] = stored
                        group['params'][i] = new_param
                        setattr(self, name, new_param)
                    else:
                        new_param = nn.Parameter(new_data.requires_grad_(True))
                        group['params'][i] = new_param
                        setattr(self, name, new_param)

    @torch.no_grad()
    def step_adaptive_control(self, optimizer, room_bounds=None, prune_energy_threshold=0.001,
                              split_energy_threshold=0.5, split_size_threshold=1.0, max_lights=64,
                              bounds_margin=0.05, mask_bounds_margin=0.15, verbose=True):
        """Prune dim or out-of-bounds emitters and split bright or oversized ones along the major axis."""
        pos = self.lobe_pos.data
        emission_log = self.lobe_emission_params.data
        scale = self.lobe_scale_params.data
        rot = self.lobe_rot_params.data
        sigma_u = self.lobe_sigma_u_params.data
        sigma_v = self.lobe_sigma_v_params.data
        sigma_w = self.lobe_sigma_w_params.data
        rho = self.lobe_rho_params.data

        # Gamma-corrected mean emission per emitter.
        energy = torch.exp(emission_log).mean(dim=-1).pow(1.0 / 2.2)
        lin_scale = torch.exp(scale)
        max_dim = lin_scale.max(dim=-1)[0] * 2.0

        is_oob = torch.zeros(pos.shape[0], dtype=torch.bool, device=self.device)
        if room_bounds is not None:
            min_b, max_b = torch.tensor(room_bounds[0], device=self.device), torch.tensor(room_bounds[1], device=self.device)
            room_extents = max_b - min_b
            room_max_extent = torch.norm(room_extents)
            margin = float(bounds_margin) * room_max_extent
            per_lobe_margin = torch.full((pos.shape[0], 1), margin, device=self.device, dtype=pos.dtype)
            if hasattr(self, "lobe_mask_init") and self.lobe_mask_init.shape[0] == pos.shape[0]:
                mask_margin = torch.full_like(per_lobe_margin, float(mask_bounds_margin))
                per_lobe_margin = torch.where(self.lobe_mask_init[:, None], torch.maximum(per_lobe_margin, mask_margin), per_lobe_margin)
            is_oob = ~((pos >= (min_b - per_lobe_margin)) & (pos <= (max_b + per_lobe_margin))).all(dim=-1)
            effective_size_threshold = room_max_extent * split_size_threshold
        else:
            # Without room bounds the size threshold is absolute.
            effective_size_threshold = split_size_threshold

        prune_protected = torch.zeros(pos.shape[0], dtype=torch.bool, device=self.device)
        if hasattr(self, "lobe_mask_init") and self.lobe_mask_init.shape[0] == pos.shape[0]:
            prune_protected = self.lobe_mask_init.bool()

        to_prune = ((energy < prune_energy_threshold) | is_oob) & (~prune_protected)
        to_split = ((energy > split_energy_threshold) | (max_dim > effective_size_threshold)) & (~to_prune)

        if pos.shape[0] + to_split.sum().item() > max_lights:
            allowed = max(0, max_lights - pos.shape[0])
            to_split[:] = False
            if allowed > 0:
                to_split[torch.topk(max_dim + energy, allowed)[1]] = True

        if not to_prune.any() and not to_split.any():
            return
        if verbose:
            print(f"[emitters] prune {to_prune.sum().item()}, split {to_split.sum().item()}")

        mask_keep = (~to_prune) & (~to_split)

        pos_keep = pos[mask_keep]
        emission_keep = emission_log[mask_keep]
        scale_keep = scale[mask_keep]
        rot_keep = rot[mask_keep]
        sigma_u_keep, sigma_v_keep, sigma_w_keep = sigma_u[mask_keep], sigma_v[mask_keep], sigma_w[mask_keep]
        rho_keep = rho[mask_keep]
        has_anchor_buffers = (
            hasattr(self, "lobe_init_pos")
            and hasattr(self, "lobe_mask_init")
            and self.lobe_init_pos.shape[0] == pos.shape[0]
            and self.lobe_mask_init.shape[0] == pos.shape[0]
        )
        if has_anchor_buffers:
            init_pos_keep = self.lobe_init_pos[mask_keep]
            mask_init_keep = self.lobe_mask_init[mask_keep]

        if to_split.any():
            pos_split = pos[to_split]
            emission_split = emission_log[to_split]
            scale_split = scale[to_split]
            rot_split = rot[to_split]
            sigma_u_split, sigma_v_split, sigma_w_split = sigma_u[to_split], sigma_v[to_split], sigma_w[to_split]
            rho_split = rho[to_split]

            major_axis_idx = torch.argmax(torch.exp(scale_split), dim=-1)

            # Children are offset along the major axis, on either side of the parent centre.
            offsets_local = torch.zeros_like(scale_split)
            max_vals = torch.exp(scale_split).gather(1, major_axis_idx.unsqueeze(1))
            offsets_local.scatter_(1, major_axis_idx.unsqueeze(1), max_vals * 0.5)

            rot_mats = self._quaternion_to_matrix(F.normalize(rot_split, dim=-1))
            offsets_world = torch.bmm(rot_mats, offsets_local.unsqueeze(-1)).squeeze(-1)

            child_a = pos_split + offsets_world * 0.5
            child_b = pos_split - offsets_world * 0.5
            # log(2) offset: the two children sum to the parent emission.
            emission_child = emission_split - np.log(2.0)

            # Halve the major axis (log-space).
            scale_child = scale_split.clone()
            scale_child.scatter_(1, major_axis_idx.unsqueeze(1),
                                 scale_split.gather(1, major_axis_idx.unsqueeze(1)) - np.log(2.0))

            new_pos = torch.cat([pos_keep, child_a, child_b], dim=0)
            new_emission = torch.cat([emission_keep, emission_child, emission_child], dim=0)
            new_scale = torch.cat([scale_keep, scale_child, scale_child], dim=0)
            new_rot = torch.cat([rot_keep, rot_split, rot_split], dim=0)
            new_sigma_u = torch.cat([sigma_u_keep, sigma_u_split, sigma_u_split], dim=0)
            new_sigma_v = torch.cat([sigma_v_keep, sigma_v_split, sigma_v_split], dim=0)
            new_sigma_w = torch.cat([sigma_w_keep, sigma_w_split, sigma_w_split], dim=0)
            new_rho = torch.cat([rho_keep, rho_split, rho_split], dim=0)
            if has_anchor_buffers:
                mask_init_split = self.lobe_mask_init[to_split]
                new_init_pos = torch.cat([init_pos_keep, child_a.detach(), child_b.detach()], dim=0)
                new_mask_init = torch.cat([mask_init_keep, mask_init_split, mask_init_split], dim=0)
        else:
            new_pos = pos_keep
            new_emission = emission_keep
            new_scale = scale_keep
            new_rot = rot_keep
            new_sigma_u, new_sigma_v, new_sigma_w = sigma_u_keep, sigma_v_keep, sigma_w_keep
            new_rho = rho_keep
            if has_anchor_buffers:
                new_init_pos = init_pos_keep
                new_mask_init = mask_init_keep

        self._surgery_optimizer(optimizer, {
            'lobe_pos': new_pos,
            'lobe_emission_params': new_emission,
            'lobe_scale_params': new_scale,
            'lobe_rot_params': new_rot,
            'lobe_sigma_u_params': new_sigma_u,
            'lobe_sigma_v_params': new_sigma_v,
            'lobe_sigma_w_params': new_sigma_w,
            'lobe_rho_params': new_rho,
        }, mask_keep, to_split)
        self.num_lobes = new_pos.shape[0]
        if has_anchor_buffers:
            self.lobe_init_pos = new_init_pos.detach().clone()
            self.lobe_mask_init = new_mask_init.detach().clone().bool()

    @torch.no_grad()
    def intersect_lobes(self, trace_origins, trace_dirs):
        """Closest emitter-ellipsoid hit along each ray.

        Returns distance, emitter index and hit mask; misses get distance 1e9 and index 0.
        """
        if trace_origins.dim() == 2 and trace_dirs.dim() > 2:
            trace_origins = trace_origins.unsqueeze(1).expand_as(trace_dirs)

        orig_shape = trace_dirs.shape
        O = trace_origins.reshape(-1, 3)
        D = F.normalize(trace_dirs.reshape(-1, 3), dim=-1)
        N_rays = O.shape[0]

        pos, _, _, _, _, _, _, _, scales, rot_mats, _ = self.get_params()
        M = self.num_lobes

        O_exp = O.unsqueeze(1)  # [N_rays, 1, 3]
        D_exp = D.unsqueeze(1).expand(N_rays, M, 3)  # [N_rays, M, 3]
        pos_exp = pos.unsqueeze(0)  # [1, M, 3]

        # World -> local: translate, then rotate by R^T.
        O_shifted = O_exp - pos_exp
        O_local = torch.einsum('nmi, mij -> nmj', O_shifted, rot_mats)
        D_local = torch.einsum('nmi, mij -> nmj', D_exp, rot_mats)

        # Inverse scaling maps the ellipsoid to a unit sphere.
        S_inv = 1.0 / (scales.unsqueeze(0) + 1e-6)
        O_local = O_local * S_inv
        D_local = D_local * S_inv

        # Ray-sphere quadratic a t^2 + b t + c = 0.
        a = torch.sum(D_local ** 2, dim=-1)
        b = 2.0 * torch.sum(O_local * D_local, dim=-1)
        c = torch.sum(O_local ** 2, dim=-1) - 1.0

        discriminant = b ** 2 - 4 * a * c
        valid_mask = discriminant >= 0
        sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=0.0))

        # Entry distance is the smaller root; an origin inside the ellipsoid (c < 0) hits at 0.
        t1 = (-b - sqrt_disc) / (2 * a + 1e-6)
        t_hit = torch.where(c < 0, torch.zeros_like(t1), t1)

        # Discard misses and hits behind the ray origin.
        valid_hit = valid_mask & (t_hit >= 0)
        t_hit[~valid_hit] = 1e9

        closest_t, closest_idx = torch.min(t_hit, dim=-1)
        hit_any = closest_t < 1e8

        out_shape = list(orig_shape)
        out_shape[-1] = 1
        idx_shape = list(orig_shape[:-1])

        return (
            closest_t.reshape(out_shape),
            closest_idx.reshape(idx_shape),
            hit_any.reshape(out_shape),
        )
