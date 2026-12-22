"""Helpers for the controlled relighting evaluation (`eval/eval_relighting.py`).

Builds `LocalAreaEmitters` from an emitter specification, bakes per-face
materials on the visibility mesh, and provides the light-independent geometry
pass and the one-bounce indirect estimator used to shade a relit view.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from gaussian_renderer import GGX_specular, render_ir, sample_incident_rays
from scene.emitters import LocalAreaEmitters


def _rotmat_to_quat_xyzw(R):
    """3x3 rotation matrix (columns u, v, w) to quaternion [x, y, z, w]."""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw, qx = 0.25 * S, (m21 - m12) / S
        qy, qz = (m02 - m20) / S, (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw, qx = (m21 - m12) / S, 0.25 * S
        qy, qz = (m01 + m10) / S, (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw, qx = (m02 - m20) / S, (m01 + m10) / S
        qy, qz = 0.25 * S, (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw, qx = (m10 - m01) / S, (m02 + m20) / S
        qy, qz = (m12 + m21) / S, 0.25 * S
    q = np.array([qx, qy, qz, qw], dtype=np.float32)
    return q / (np.linalg.norm(q) + 1e-8)


def make_lights_from_spec(specs, device="cuda", emission_scale=1.0):
    """Build a multi-lobe `LocalAreaEmitters` from a list of emitter specs.

    Each spec holds a world-space "center", "axes" (3x3, rows u, v, w), "radii" and RGB "radiance".
    """
    n = len(specs)
    if n == 0:
        raise ValueError("make_lights_from_spec: empty emitter list")

    dummy_xyz = torch.randn(2048, 3, device=device) * 0.3
    light = LocalAreaEmitters(num_lights=n, pc_xyz=dummy_xyz, device=device)

    pos = torch.tensor([s["center"] for s in specs],
                       dtype=torch.float32, device=device)
    radii = torch.tensor([s["radii"] for s in specs],
                         dtype=torch.float32, device=device).clamp_min(1e-3)
    emis = torch.tensor([s["radiance"] for s in specs],
                        dtype=torch.float32, device=device)
    emis = (emis * float(emission_scale)).clamp_min(1e-6)

    quats = []
    for s in specs:
        # Spec axes are rows (u, v, w); the lobe frame takes them as columns.
        R = np.asarray(s["axes"], dtype=np.float64).T
        quats.append(_rotmat_to_quat_xyzw(R))
    quats = torch.tensor(np.stack(quats), dtype=torch.float32, device=device)

    state = {
        "lobe_pos": pos,
        "lobe_rot_params": quats,
        "lobe_emission_params": torch.log(emis),
        "lobe_scale_params": torch.log(radii),
        "lobe_sigma_u_params": torch.full((n, 1), 10.0, device=device),
        "lobe_sigma_v_params": torch.full((n, 1), 10.0, device=device),
        "lobe_sigma_w_params": torch.full((n, 1), 10.0, device=device),
        "lobe_rho_params": torch.full((n, 1), -6.0, device=device),
        "lobe_init_pos": pos.clone(),
        "lobe_mask_init": torch.ones(n, dtype=torch.bool, device=device),
    }
    light.restore({
        "state_dict": state,
        "num_lights": n,
        "light_scale": radii.mean(dim=0),
    })
    light.eval()
    light.update_pdf()
    return light


def setup_tracer_with_mesh(pc, mesh, pipe, colour_path):
    """Attach an already-loaded trimesh to `pc`: mesh ray tracer and per-face color table."""
    import raytracing

    pc.mesh_tracer = raytracing.RayTracer(mesh.vertices, mesh.faces)
    pc.mesh_double_sided = bool(
        getattr(pipe, "mesh_double_sided", False))
    face_rgb = pc._bake_face_rgb_from_gaussians(mesh, colour_path)
    pc.mesh_face_rgb = torch.from_numpy(face_rgb).float().cuda()


def _smooth_face_materials(mesh, face_mat, iterations):
    """Average a per-face material table over face adjacency (geometry is unchanged)."""
    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if adj.size == 0 or iterations <= 0:
        return face_mat
    M, C = face_mat.shape
    deg = np.bincount(adj.reshape(-1), minlength=M).astype(np.float64)
    out = face_mat.astype(np.float64)
    for _ in range(int(iterations)):
        acc = np.stack([
            np.bincount(adj[:, 0], weights=out[adj[:, 1], c], minlength=M)
            + np.bincount(adj[:, 1], weights=out[adj[:, 0], c], minlength=M)
            for c in range(C)
        ], axis=-1)
        out = (out + acc) / (1.0 + deg)[:, None]
    return out.astype(np.float32)


@torch.no_grad()
def bake_face_materials(pc, mesh, k=16, cutoff_scale=4.0, smooth_iters=8):
    """Bake a per-face material table [M, 5] (base color, roughness, metallic) from the Gaussians.

    Inverse-distance k-NN transfer; faces far from every Gaussian get a neutral material.
    """
    from scipy.spatial import cKDTree

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_centroids = verts[faces].mean(axis=1)                # (M, 3)
    n_faces = len(faces)

    g_xyz = pc.get_xyz.detach().cpu().numpy().astype(np.float64)
    base = pc.get_base_color.detach().cpu().numpy().astype(np.float32)
    rough = pc.get_rough.detach().cpu().numpy().astype(np.float32)
    metal = pc.get_metallic.detach().cpu().numpy().astype(np.float32)
    g_mat = np.concatenate([base, rough, metal], axis=-1)     # (N, 5)

    tree = cKDTree(g_xyz)
    n_g = len(g_xyz)
    # Median nearest-neighbour spacing sets the orphan cutoff.
    if n_g >= 2:
        self_nn, _ = tree.query(g_xyz, k=2)
        spacing = float(np.median(self_nn[:, 1]))
    else:
        spacing = 0.0
    cutoff = cutoff_scale * spacing if spacing > 0 else float("inf")

    k_eff = min(k, n_g)
    dists, idxs = tree.query(face_centroids, k=k_eff)
    if k_eff == 1:
        dists, idxs = dists[:, None], idxs[:, None]

    weights = 1.0 / (dists + 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)
    face_mat = (g_mat[idxs]
                * weights[..., None].astype(np.float32)).sum(axis=1)

    orphan = dists[:, 0] > cutoff
    face_mat[orphan] = np.array(
        [0.5, 0.5, 0.5, 1.0, 0.0], dtype=np.float32)

    face_mat = _smooth_face_materials(mesh, face_mat, smooth_iters)

    face_mat[:, :3] = face_mat[:, :3].clip(0.0, 1.0)
    face_mat[:, 3:] = face_mat[:, 3:].clip(0.0, 1.0)

    print(f"[relight_ball] baked per-face materials "
          f"(M={n_faces}, N_g={n_g}, k={k_eff}, "
          f"orphans={int(orphan.sum())}, smooth_iters={smooth_iters})")
    return torch.from_numpy(face_mat).float().cuda()


@torch.no_grad()
def relight_geometry_pass(viewpoint_camera, pc, pipe, scene_scale):
    """Rasterize and mesh-anchor one view (independent of the lighting).

    Returns the masks and the packed per-foreground-pixel shading inputs.
    """
    if pc.mesh_tracer is None:
        raise RuntimeError(
            "relight_geometry_pass: mesh tracer not set up. Call "
            "setup_tracer_with_mesh first.")

    bg = torch.zeros(3, device="cuda")
    mat = render_ir(viewpoint_camera, pc, pipe, bg, scene_scale,
                    material_only=True)

    render_alpha = mat["rend_alpha"]                        # (1, H, W)
    alpha_hw = render_alpha.permute(1, 2, 0).clamp_min(1e-6)

    base_color = mat["base_color_linear"].permute(1, 2, 0) / alpha_hw
    roughness = mat["roughness"].permute(1, 2, 0) / alpha_hw
    metallic = mat["metallic"].permute(1, 2, 0) / alpha_hw

    normal_map = mat["rend_normal"].permute(1, 2, 0) / alpha_hw
    normal_map = F.normalize(normal_map, dim=-1)

    H = int(viewpoint_camera.image_height)
    W = int(viewpoint_camera.image_width)

    surf_depth = mat["surf_depth"]                          # (1, H, W)
    points = (surf_depth.permute(1, 2, 0)
              * viewpoint_camera.rays_d_hw_unnormalized
              + viewpoint_camera.camera_center)             # (H, W, 3)

    mask = render_alpha[0] > 0                              # (H, W)

    # Re-anchor the shading position on the mesh surface.
    rays_d_anchor = F.normalize(
        viewpoint_camera.rays_d_hw_unnormalized, dim=-1)
    rays_o_anchor = viewpoint_camera.camera_center.view(1, 1, 3).expand(
        H, W, 3)
    anchor_pos, anchor_n, _, _ = pc.mesh_tracer.trace(
        rays_o_anchor.reshape(-1, 3),
        rays_d_anchor.reshape(-1, 3),
        double_sided=getattr(pc, "mesh_double_sided", False),
    )
    anchor_pos = anchor_pos.reshape(H, W, 3)
    anchor_hit = anchor_n.reshape(H, W, 3).norm(dim=-1) > 0.5
    replace = (anchor_hit & mask).unsqueeze(-1)
    points = torch.where(replace, anchor_pos, points)

    # Gaussian BVH for shadow visibility.
    pc.setup_gaussian_raytracer(pipe)

    rays_d = viewpoint_camera.rays_d_hw

    return {
        "H": H, "W": W,
        "mask": mask,                        # (H, W) bool
        "render_alpha": render_alpha,        # (1, H, W)
        # Packed per-foreground-pixel tensors.
        "base_color": base_color[mask],      # (B, 3) linear
        "roughness": roughness[mask],        # (B, 1)
        "metallic": metallic[mask],          # (B, 1)
        "normal": normal_map[mask],          # (B, 3)
        "position": points[mask],            # (B, 3) mesh-anchored
        "w_o": -rays_d[mask],                # (B, 3)
    }


@torch.no_grad()
def one_bounce_indirect(geom, pc, pipe, lights, scene_scale, face_mats,
                        sample_num=32, chunk_rays=2 ** 20, jitter_seed=1234):
    """One-bounce indirect light from `lights`, evaluated on the visibility mesh.

    Cosine-sampled rays hit the mesh; each hit is lit through one shadow ray and scattered back
    as a Lambertian bounce. Returns "diffuse" and "specular" [B, 3].
    """
    position = geom["position"]
    normals = geom["normal"]
    base_color = geom["base_color"]
    roughness = geom["roughness"]
    metallic = geom["metallic"]
    w_o = geom["w_o"]

    B = position.shape[0]
    S = int(sample_num)
    s_scale = scene_scale if scene_scale is not None else 1.0
    trace_t_eps = 1e-4 * s_scale
    f0 = pipe.fresnel_f0
    indirect_scale = float(getattr(pipe, "indirect_scale", 1.0))

    # The shadow ray at each hit is aimed at the centre of emitter 0.
    light_center = lights.lobe_pos.detach()[0]

    diffuse_out = torch.zeros_like(base_color)
    specular_out = torch.zeros_like(base_color)

    # Fixed seed: the same sample rotation for every view.
    if jitter_seed is not None:
        torch.manual_seed(int(jitter_seed))

    chunk = max(chunk_rays // max(S, 1), 1)
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        pos_c, n_c = position[sl], normals[sl]
        base_c, rough_c = base_color[sl], roughness[sl]
        metal_c = metallic[sl]
        w_o_c = w_o[sl]
        b = pos_c.shape[0]

        dirs, pdfs = sample_incident_rays(
            n_c, is_training=True, sample_num=S)
        inv_pdf = 1.0 / pdfs.clamp_min(1e-6)                # (b, S, 1)

        origins = pos_c.unsqueeze(1) + dirs * trace_t_eps
        hit_pos, hit_n, _, prim_idx = pc.mesh_tracer.trace(
            origins.reshape(-1, 3).contiguous(),
            dirs.reshape(-1, 3).contiguous(),
            double_sided=getattr(pc, "mesh_double_sided", False),
        )
        hit = hit_n.norm(dim=-1) > 0.5                      # (b*S,)

        L_ind = torch.zeros(b * S, 3, device=pos_c.device)
        if hit.any():
            y = hit_pos[hit]                                # (K, 3)
            n_y = F.normalize(hit_n[hit], dim=-1)
            d_in = dirs.reshape(-1, 3)[hit]
            # Face the normal against the incoming bounce ray.
            facing = -(n_y * d_in).sum(-1, keepdim=True)
            n_y = torch.where(facing < 0, -n_y, n_y)

            hit_faces = prim_idx.reshape(-1)[hit].clamp_min(0).long()
            mats = face_mats[hit_faces]
            a_y, metal_y = mats[:, :3], mats[:, 4:5]

            to_light = light_center.view(1, 3) - y
            d_light = to_light.norm(dim=-1, keepdim=True)   # (K, 1)
            w_light = to_light / d_light.clamp_min(1e-6)
            cos_y = (n_y * w_light).sum(-1, keepdim=True).clamp_min(0.0)

            # Emitted radiance and light-sampling weight at the hit.
            Le = lights(y, w_light.unsqueeze(1),
                        scene_scale=scene_scale)[:, 0]      # (K, 3)
            inv_p_light = 1.0 / lights.light_pdf(
                w_light.unsqueeze(1), shading_pos=y.unsqueeze(1)
            )[:, 0].clamp_min(1e-6)                         # (K, 1)

            # Shadow ray. Soft blocker mask: sigmoid of the distance difference.
            t_max = (d_light - pipe.shadow_clearance * s_scale)
            t_max = t_max.clamp_min(1e-3 * s_scale)
            tr = pc.trace(y.unsqueeze(1), w_light.unsqueeze(1),
                          t_min=trace_t_eps, t_max=t_max)
            # `depth` and `alpha` are [K, 1].
            soft = torch.sigmoid(
                (t_max - tr["depth"])
                * (pipe.blocker_sharpness / s_scale))
            V = (1.0 - tr["alpha"] * soft).clamp(0.0, 1.0)  # (K, 1)

            direct_y = Le * inv_p_light * cos_y * V         # (K, 3)
            L_ind[hit] = (a_y * (1.0 - metal_y) / math.pi) * direct_y

        L_ind = L_ind.reshape(b, S, 3)

        n_d_i = (n_c.unsqueeze(1) * dirs).sum(-1, keepdim=True)
        n_d_i = n_d_i.clamp_min(0.0)
        transport = L_ind * inv_pdf * n_d_i                 # (b, S, 3)

        f_d = (base_c.unsqueeze(1)
               * (1.0 - metal_c.unsqueeze(1))) / math.pi
        f_s = GGX_specular(n_c, w_o_c, dirs, base_c, rough_c, metal_c,
                           fresnel_f0=f0)

        diffuse_out[sl] = indirect_scale * (f_d * transport).mean(dim=-2)
        specular_out[sl] = (indirect_scale
                            * (f_s * transport).mean(dim=-2))

    return {"diffuse": diffuse_out, "specular": specular_out}
