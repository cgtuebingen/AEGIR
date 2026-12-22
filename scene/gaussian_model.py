import math
import os
from typing import Optional, Tuple

import numpy as np
import torch
import trimesh
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from torch import nn

import raytracing
from utils.general_utils import (
    build_scaling_rotation,
    get_expon_lr_func,
    inverse_sigmoid,
    load_checkpoint,
    to_builtin,
)
from utils.graphics_utils import BasicPointCloud
from utils.sh_utils import RGB2SH, SH2RGB
from utils.system_utils import mkdir_p

from scene.emitters import LocalAreaEmitters


CHECKPOINT_MAP = {
    "pipeline": {
        "xyz": "_model.gauss_params.means",
        "rotation": "_model.gauss_params.quats",
        "scaling": "_model.gauss_params.scales",
        "opacity": "_model.gauss_params.opacities",
        "features_dc": "_model.gauss_params.features_dc",
        "features_rest": "_model.gauss_params.features_rest",
        "normal1": "_model.gauss_params.normals",
    },
    "splats": {
        "xyz": "means",
        "rotation": "quats",
        "scaling": "scales",
        "opacity": "opacities",
        "features_dc": "sh0",
        "features_rest": "shN",
        "normal1": "normals",
    }
}


# Thin-axis convention. Quaternions are WXYZ (Hamilton product) and R(q) has the
# local axes as columns. A checkpoint with three scales may have the thin axis in
# any column, while the rasterizer expects it in column 2. Swapping scale columns
# (k, 2) and right-multiplying q by a +90 degree local rotation keeps the
# covariance R diag(s^2) R^T unchanged (the column sign flip cancels in s^2):
#   thin axis 0: scales (s2, s1, s0), q * q_y90, q_y90 = (sqrt(1/2), 0, sqrt(1/2), 0)
#   thin axis 1: scales (s0, s2, s1), q * q_x90, q_x90 = (sqrt(1/2), sqrt(1/2), 0, 0)

_SQRT_HALF = math.sqrt(0.5)


def _quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of two WXYZ quaternions, broadcasting on the last dim."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def _permute_thin_axis_to_z(
    scales_log: torch.Tensor,
    quats_wxyz: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reorder (N, 3) log-scales and (N, 4) WXYZ quaternions so the thin axis is
    scale column 2, keeping the covariance unchanged."""
    if scales_log.shape[-1] != 3:
        return scales_log, quats_wxyz

    n = scales_log.shape[0]
    thin = scales_log.exp().argmin(dim=-1)  # (N,)

    is_k0 = (thin == 0).unsqueeze(-1)
    is_k1 = (thin == 1).unsqueeze(-1)
    scales_swap_k0 = scales_log[:, [2, 1, 0]]
    scales_swap_k1 = scales_log[:, [0, 2, 1]]
    scales_perm = torch.where(
        is_k0,
        scales_swap_k0,
        torch.where(is_k1, scales_swap_k1, scales_log),
    )

    q_y90 = quats_wxyz.new_tensor([_SQRT_HALF, 0.0, _SQRT_HALF, 0.0])
    q_x90 = quats_wxyz.new_tensor([_SQRT_HALF, _SQRT_HALF, 0.0, 0.0])
    q_id = quats_wxyz.new_tensor([1.0, 0.0, 0.0, 0.0])
    is_k0_q = is_k0.to(quats_wxyz.device)
    is_k1_q = is_k1.to(quats_wxyz.device)
    q_swap = torch.where(
        is_k0_q,
        q_y90.unsqueeze(0).expand(n, 4),
        torch.where(
            is_k1_q,
            q_x90.unsqueeze(0).expand(n, 4),
            q_id.unsqueeze(0).expand(n, 4),
        ),
    )
    quats_perm = _quat_mul_wxyz(quats_wxyz, q_swap)

    return scales_perm, quats_perm


def adapt_checkpoint_to_pbr_args(pipeline_params, device="cuda", spatial_lr_scale=0.0):
    """Convert a DN-Splatter / Splatfacto checkpoint into the 14-tuple of Gaussian parameters
    unpacked by `GaussianModel.restore_from_refgs`, with default-initialised PBR fields."""

    def get_tensor(key):
        return pipeline_params[key].to(device).contiguous()

    def to_param(tensor):
        if isinstance(tensor, torch.Tensor):
            return nn.Parameter(tensor.requires_grad_(True))
        return tensor

    # Nerfstudio checkpoints nest the parameters under 'pipeline', gsplat ones under 'splats'.
    if 'pipeline' in list(pipeline_params.keys()):
        key_map = CHECKPOINT_MAP['pipeline']
        pipeline_params = pipeline_params['pipeline']
    else:
        key_map = CHECKPOINT_MAP['splats']
        pipeline_params = pipeline_params['splats']

    xyz = to_param(get_tensor(key_map['xyz']))
    n_points = xyz.shape[0]

    # Move the thin axis to scale column 2 before the tensors become leaf parameters.
    raw_scales = get_tensor(key_map['scaling'])
    raw_rotation = get_tensor(key_map['rotation'])
    if raw_scales.dim() == 2 and raw_scales.shape[1] == 3:
        with torch.no_grad():
            thin_axis = raw_scales.exp().argmin(dim=1)
            axis_0_frac = (thin_axis == 0).float().mean().item()
            axis_1_frac = (thin_axis == 1).float().mean().item()
            axis_2_frac = (thin_axis == 2).float().mean().item()
            permuted_frac = axis_0_frac + axis_1_frac
            raw_scales, raw_rotation = _permute_thin_axis_to_z(raw_scales, raw_rotation)
        print(
            f"[adapt_checkpoint] thin-axis distribution: "
            f"{axis_0_frac:.1%} / {axis_1_frac:.1%} / {axis_2_frac:.1%}; "
            f"permuted {permuted_frac:.1%} of Gaussians."
        )
    elif raw_scales.dim() == 2 and raw_scales.shape[1] == 2:
        print(
            "[adapt_checkpoint] _scaling has 2 columns — skipping thin-axis "
            "permutation (assumed already in AEGIR convention)."
        )

    rotation = to_param(raw_rotation.contiguous())
    scaling = to_param(raw_scales[:, :2].contiguous())
    if len(pipeline_params[key_map['opacity']].shape) == 1:
        opacity = to_param(get_tensor(key_map['opacity']).unsqueeze(-1).contiguous())
    else:
        opacity = to_param(get_tensor(key_map['opacity']).contiguous())

    features_dc = get_tensor(key_map['features_dc'])
    features_rest = get_tensor(key_map['features_rest'])

    if features_dc.dim() == 2:
        features_dc = features_dc.unsqueeze(1)

    if features_dc.shape[2] == 1 and features_rest.shape[2] == 3:
        features_dc = features_dc.repeat(1, 1, 3)

    if features_rest.dim() == 2:
        features_rest = features_rest.reshape(n_points, -1, 3)

    features_dc = to_param(features_dc.contiguous())
    features_rest = to_param(features_rest.contiguous())

    metallic = to_param(torch.zeros((n_points, 1), device=device).contiguous())
    # Roughness 0.5 keeps the GGX gradient away from zero at the start.
    roughness = to_param(torch.full((n_points, 1), 0.5, device=device).contiguous())
    base_color = to_param(torch.zeros((n_points, 3), device=device).contiguous())

    xyz_gradient_accum = torch.zeros((n_points, 1), device=device).contiguous()
    denom = torch.zeros((n_points, 1), device=device).contiguous()
    max_radii2D = torch.zeros((n_points), device=device).contiguous()

    active_sh_degree = 3

    model_args = (
        active_sh_degree,
        xyz,
        metallic,
        roughness,
        base_color,
        features_dc,
        features_rest,
        scaling,
        rotation,
        opacity,
        max_radii2D,
        xyz_gradient_accum,
        denom,
        spatial_lr_scale
    )

    return model_args


class GaussianModel:
    """2D Gaussian scene model: geometry, SH features, PBR materials and local area emitters."""

    def setup_functions(self):
        """Bind the activation and inverse-activation functions of each parameter."""

        def build_covariance_from_scaling_rotation(center, scaling, scaling_modifier, rotation):
            RS = build_scaling_rotation(torch.cat([scaling * scaling_modifier, torch.ones_like(scaling)], dim=-1), rotation).permute(0, 2, 1)
            trans = torch.zeros((center.shape[0], 4, 4), dtype=torch.float, device="cuda")
            trans[:, :3, :3] = RS
            trans[:,  3, :3] = center
            trans[:,  3,  3] = 1
            return trans

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        # Base color is mapped to [0.03, 0.80].
        self.base_color_activation = lambda x: torch.sigmoid(x) * 0.77 + 0.03
        self.inverse_base_color_activation = lambda x: inverse_sigmoid(x - 0.03) / 0.77

        self.metallic_activation = torch.sigmoid
        self.inverse_metallic_activation = inverse_sigmoid

        self.roughness_activation = torch.sigmoid
        self.inverse_roughness_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree: int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._base_color = torch.empty(0)
        self._metallic = torch.empty(0)
        self._roughness = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)

        self.optimizer = None
        self.spatial_lr_scale = 0
        self.init_roughness_value = 0.5
        self.init_metallic_value = 0.5
        self.init_base_color_value = 0.5

        self.env_map = None
        # Upper bound on the pre-softplus falloff power of the emitters (LocalAreaEmitters).
        self.sg_rho_max_softplus_pre = -6.0
        # Triangle-BVH tracer and its per-face RGB table, built by setup_mesh_tracer.
        self.mesh_tracer = None
        # Intersect back faces too when True.
        self.mesh_double_sided = False
        self.mesh_face_rgb: Optional[torch.Tensor] = None
        # Disk-BVH tracer over the Gaussians for shadow visibility, built by setup_gaussian_raytracer.
        self.gaussian_raytracer = None
        self._gaussian_raytracer_iter = -1
        self.setup_functions()

        # Split-sum BRDF lookup table (Karis), [1, 256, 256, 2] over (NdotV, roughness).
        self.FG_LUT = torch.from_numpy(np.fromfile(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "bsdf_256_256.bin"), dtype=np.float32).reshape(1, 256, 256, 2)).cuda()

    def capture(self):
        """Return the checkpoint tuple: Gaussian parameters, optimizer state, emitter state
        and spatial_lr_scale, in the order unpacked by `restore`."""
        return (
            self.active_sh_degree,
            self._xyz,
            self._metallic,
            self._roughness,
            self._base_color,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.env_map.capture(),
            self.spatial_lr_scale,
        )

    def restore(self, model_args, training_args=None):
        """Load a tuple produced by `capture`; rebuild the optimizer when `training_args` is given."""
        (self.active_sh_degree,
        self._xyz,
        self._metallic,
        self._roughness,
        self._base_color,
        self._features_dc,
        self._features_rest,
        self._scaling,
        self._rotation,
        self._opacity,
        self.max_radii2D,
        xyz_gradient_accum,
        denom,
        opt_dict,
        env_dict,
        self.spatial_lr_scale) = model_args
        self.env_map.restore(env_dict)
        if training_args is not None:
            self.training_setup(training_args)
            self.xyz_gradient_accum = xyz_gradient_accum
            self.denom = denom
            # Loaded by `load_optimizer_state` once the optimizer has its final parameter groups.
            self._saved_optimizer_state = opt_dict

    def load_optimizer_state(self):
        """Load the optimizer state of the restored checkpoint, if its parameter groups match."""
        state = getattr(self, "_saved_optimizer_state", None)
        self._saved_optimizer_state = None
        if state is None:
            return
        saved = [g.get("name") for g in state["param_groups"]]
        current = [g.get("name") for g in self.optimizer.param_groups]
        if saved == current:
            self.optimizer.load_state_dict(state)
        else:
            print(f"[Warning] optimizer state not restored: checkpoint groups {saved}, current groups {current}")

    def restore_from_refgs(self, checkpoint_args, viewpoint_cams, training_args=None):
        """Initialise from a DN-Splatter geometry checkpoint and create the emitters from the training views."""

        if isinstance(checkpoint_args, tuple):
            checkpoint_args = checkpoint_args[0]

        model_args = adapt_checkpoint_to_pbr_args(
            checkpoint_args,
            device="cuda",
            spatial_lr_scale=self.spatial_lr_scale)

        (self.active_sh_degree,
        self._xyz,
        self._metallic,
        self._roughness,
        self._base_color,
        self._features_dc,
        self._features_rest,
        self._scaling,
        self._rotation,
        self._opacity,
        self.max_radii2D,
        xyz_gradient_accum,
        denom,
        self.spatial_lr_scale) = model_args

        self._base_color.data[:] = self.inverse_base_color_activation(torch.full_like(self._base_color.data, self.init_base_color_value))
        self._metallic.data[:] = self.inverse_metallic_activation(torch.full_like(self._metallic.data, self.init_metallic_value))
        self._roughness.data[:] = self.inverse_roughness_activation(torch.full_like(self._roughness.data, self.init_roughness_value))

        sg_kwargs = {"rho_max_softplus_pre": self.sg_rho_max_softplus_pre}
        if training_args is not None:
            sg_kwargs = {
                **sg_kwargs,
                "extra_unmasked_lights": getattr(training_args, "extra_unmasked_lights", 0),
                "extra_unmasked_emission_scale": getattr(training_args, "extra_unmasked_emission_scale", 0.08),
                "mask_min_view_support": getattr(training_args, "light_mask_min_view_support", 0.70),
            }
        if bool(getattr(training_args, "use_light_mask_init", False)):
            light_masks = [getattr(viewpoint_cams[i], "light_mask", None)
                           for i in range(len(viewpoint_cams))]
            if any(m is not None for m in light_masks):
                light_masks = [m.squeeze(0) if (m is not None and m.dim() == 3) else m
                               for m in light_masks]
                sg_kwargs = {**sg_kwargs, "light_masks": light_masks}

        try:
            images = [viewpoint_cams[i].original_image.permute(1, 2, 0) for i in range(len(viewpoint_cams))]
            depths = [viewpoint_cams[i].depth.permute(1, 2, 0).squeeze(-1) for i in range(len(viewpoint_cams))]
            c2w_poses = [viewpoint_cams[i].c2w for i in range(len(viewpoint_cams))]
            intrinsics = [viewpoint_cams[i].get_intrinsics() for i in range(len(viewpoint_cams))]

            self.env_map = LocalAreaEmitters(
                num_lights=32,
                pc_xyz=self._xyz,
                device='cuda',
                images=images,
                depths=depths,
                c2w_poses=c2w_poses,
                intrinsics=intrinsics,
                use_image_init=True,
                **sg_kwargs,
            )
        except:
            self.env_map = LocalAreaEmitters(
                num_lights=32,
                pc_xyz=self._xyz,
                device='cuda',
                **sg_kwargs,
            )

        if training_args is not None:
            self.training_setup(training_args)
            self.xyz_gradient_accum = xyz_gradient_accum
            self.denom = denom

    @property
    def get_scaling(self):
        """In-plane scales after exp, (N, 2)."""
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        """Unit WXYZ quaternions, (N, 4)."""
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        """Gaussian centres, (N, 3)."""
        return self._xyz

    @property
    def get_opacity(self):
        """Opacity in [0, 1], (N, 1)."""
        return self.opacity_activation(self._opacity)

    @property
    def get_metallic(self):
        """Metallic in [0, 1], (N, 1)."""
        return self.metallic_activation(self._metallic)

    @property
    def get_rough(self):
        """Roughness in [0, 1], (N, 1)."""
        return self.roughness_activation(self._roughness)

    @property
    def get_base_color(self):
        """Base color in [0.03, 0.80], (N, 3)."""
        return self.base_color_activation(self._base_color)

    @property
    def get_features(self):
        """SH coefficients, (N, (max_sh_degree + 1)^2, 3)."""
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_envmap(self):
        """The LocalAreaEmitters of the scene."""
        return self.env_map

    def get_covariance(self, scaling_modifier = 1):
        """Per-Gaussian 4x4 surfel transform (2DGS convention)."""
        return self.covariance_activation(self.get_xyz, self.get_scaling, scaling_modifier, self._rotation)

    def setup_mesh_tracer(self, path, pipe=None, cameras=None):
        """Build the triangle-BVH tracer and its per-face RGB table, from a mesh extracted from
        the Gaussians over `cameras` (`pipe.estimate_mesh`) or loaded from `path`."""
        estimate_mesh = bool(getattr(pipe, "estimate_mesh", False))

        if estimate_mesh:
            if cameras is None:
                raise RuntimeError(
                    "setup_mesh_tracer: `estimate_mesh=True` requires a non-empty "
                    "`cameras` list (training viewpoints to TSDF-integrate over)."
                )
            # Imported here so the extraction dependencies load only when needed.
            from utils.mesh_extraction import extract_mesh_from_gaussians

            mesh = extract_mesh_from_gaussians(self, cameras, pipe=pipe)
            # Not a .ply path, so the raw-PLY colour fallback stays unused.
            colour_path = "<estimated-from-gaussians>"
        else:
            if not path:
                raise RuntimeError(
                    "setup_mesh_tracer: with --no_estimate_mesh a mesh is required. "
                    "Provide --mesh_path or place scene.obj / scene.ply in the scene folder."
                )
            mesh = trimesh.load(path, process=False)
            colour_path = path

        self.mesh_tracer = raytracing.RayTracer(mesh.vertices, mesh.faces)
        self.mesh_double_sided = bool(getattr(pipe, "mesh_double_sided", False))

        # Face colours come from the Gaussians; on-disk vertex colours are the fallback.
        face_rgb = self._bake_face_rgb_from_gaussians(mesh, colour_path)
        self.mesh_face_rgb = torch.from_numpy(face_rgb).float().cuda()

    def setup_gaussian_raytracer(self, pipe, iteration: int = 0, force: bool = False):
        """Build the disk-BVH ray tracer over the Gaussians, or rebuild it once it is
        `pipe.gaussian_raytracer_refresh_every` iterations old (always when `force`)."""
        if not bool(getattr(pipe, "use_gaussian_raytracer", False)):
            return

        refresh = int(getattr(pipe, "gaussian_raytracer_refresh_every", 200))
        if (
            not force
            and self.gaussian_raytracer is not None
            and (iteration - self._gaussian_raytracer_iter) < refresh
        ):
            return

        from raytracing import DiskRayTracer

        # Scales are [N, 2]; the tracer expects opacity as a flat [N] vector.
        positions = self._xyz
        scales = self.get_scaling
        rotations = self.get_rotation
        opacities = self.get_opacity.squeeze(-1)

        # Drop low-opacity Gaussians, whose absorption accumulates along long shadow rays.
        opacity_floor = float(getattr(pipe, "gaussian_raytracer_opacity_floor", 0.0))
        if opacity_floor > 0.0:
            keep_mask = opacities.detach() >= opacity_floor
            n_kept = int(keep_mask.sum().item())
            n_total = int(opacities.shape[0])
            if n_kept == 0:
                # A floor that removes every Gaussian is ignored.
                print(
                    f"[setup_gaussian_raytracer] WARNING: opacity_floor "
                    f"{opacity_floor:.3f} would drop all {n_total} disks; "
                    f"using unfiltered set"
                )
            else:
                positions = positions[keep_mask]
                scales = scales[keep_mask]
                rotations = rotations[keep_mask]
                opacities = opacities[keep_mask]
                if n_kept < n_total:
                    print(
                        f"[setup_gaussian_raytracer] opacity_floor "
                        f"{opacity_floor:.3f}: kept {n_kept}/{n_total} disks "
                        f"({100.0 * n_kept / n_total:.1f}%)"
                    )

        self.gaussian_raytracer = DiskRayTracer(
            positions=positions,
            scales=scales,
            rotations=rotations,
            opacities=opacities,
        )
        self._gaussian_raytracer_iter = int(iteration)
        print(
            f"[setup_gaussian_raytracer] built DiskBVH over "
            f"{int(positions.shape[0])} disks "
            f"(rebuild interval {refresh}; iter {iteration})"
        )

    @staticmethod
    def _is_colored_table(arr: np.ndarray) -> bool:
        """Whether a float [N, 3] colour table in [0, 1] holds real colours rather than
        a uniform or grey placeholder."""
        tol = 1.0 / 255.0
        if arr.std(axis=0).max() <= tol:
            return False
        if (bool(np.all(arr[:, 0] == arr[:, 1]))
                and bool(np.all(arr[:, 1] == arr[:, 2]))
                and arr.std() < tol):
            return False
        return True

    def _read_vertex_colors(self, mesh, path) -> np.ndarray:
        """Per-vertex RGB ([N, 3] float32 in [0, 1]) from trimesh or the raw PLY
        `color_*` / `vertex_color_*` attributes; mid-grey when neither has colours."""
        n_verts = len(mesh.vertices)
        n_faces = len(mesh.faces)

        vertex_colors = None
        if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
            vc = np.asarray(mesh.visual.vertex_colors)
            if vc.ndim == 2 and vc.shape[1] >= 3 and vc.shape[0] == n_verts:
                vc_rgb = vc[:, :3].astype(np.float32) / 255.0
                if self._is_colored_table(vc_rgb):
                    vertex_colors = vc_rgb

        if vertex_colors is None and isinstance(path, str) and path.lower().endswith(".ply"):
            # Mitsuba writes float `color_*` / `vertex_color_*` vertex properties that trimesh ignores.
            try:
                from plyfile import PlyData
                vert = PlyData.read(path)["vertex"]
                prop_names = [p.name for p in vert.properties]
                for prefix in ("color", "vertex_color"):
                    triplet = [f"{prefix}_{i}" for i in range(3)]
                    if all(name in prop_names for name in triplet):
                        arr = np.stack(
                            [np.asarray(vert[name], dtype=np.float32) for name in triplet],
                            axis=-1,
                        )
                        if arr.max() > 1.5:  # uint8 range
                            arr = arr / 255.0
                        if self._is_colored_table(arr):
                            vertex_colors = arr.clip(0.0, 1.0)
                            break
            except ImportError:
                pass
            except Exception:  # noqa: BLE001 - raw PLY is best-effort
                pass

        if vertex_colors is None:
            print(f"[setup_mesh_tracer] WARNING: no usable per-vertex colours "
                  f"(path={path}, V={n_verts}, F={n_faces}); "
                  f"falling back to mid-grey [0.5, 0.5, 0.5].")
            vertex_colors = np.full((n_verts, 3), 0.5, dtype=np.float32)

        return vertex_colors

    def _bake_face_rgb_from_gaussians(
        self,
        mesh,
        path,
        k: int = 4,
        cutoff_scale: float = 4.0,
    ) -> np.ndarray:
        """Per-face RGB [M, 3]: inverse-distance blend of the DC colours of the `k` Gaussians nearest
        to each face centroid; faces beyond `cutoff_scale` median spacings get mid-grey."""
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        n_faces = len(faces)

        def _ondisk_fallback(reason: str) -> np.ndarray:
            print(
                f"[setup_mesh_tracer] face-RGB bake from Gaussians skipped "
                f"({reason}); falling back to on-disk vertex colours."
            )
            vertex_colors = self._read_vertex_colors(mesh, path)
            return vertex_colors[faces].mean(axis=1).astype(np.float32)

        if not isinstance(self._xyz, torch.Tensor) or self._xyz.numel() == 0:
            return _ondisk_fallback("Gaussian field is empty / not loaded")

        try:
            from scipy.spatial import cKDTree
        except ImportError:
            return _ondisk_fallback("scipy is not available")

        g_xyz = self._xyz.detach().cpu().numpy().astype(np.float64)
        dc = self._features_dc.detach().cpu().numpy()
        # _features_dc is (N, 1, 3).
        if dc.ndim == 3 and dc.shape[1] == 1:
            dc = dc.squeeze(1)
        g_color = np.clip(SH2RGB(dc), 0.0, 1.0).astype(np.float32)

        face_centroids = verts[faces].mean(axis=1)  # (M, 3)

        tree = cKDTree(g_xyz)
        # Median nearest-neighbour spacing; k=2 because the first match is the point itself.
        n_g = len(g_xyz)
        if n_g >= 2:
            self_nn_dists, _ = tree.query(g_xyz, k=2)
            spacing = float(np.median(self_nn_dists[:, 1]))
        else:
            spacing = 0.0
        cutoff = cutoff_scale * spacing if spacing > 0 else float("inf")

        k_eff = min(k, n_g)
        dists, idxs = tree.query(face_centroids, k=k_eff)
        if k_eff == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        eps = 1e-6
        weights = 1.0 / (dists + eps)
        weights /= weights.sum(axis=1, keepdims=True)
        face_rgb = (g_color[idxs] * weights[..., None].astype(np.float32)
                    ).sum(axis=1)  # (M, 3)

        orphan = dists[:, 0] > cutoff
        face_rgb[orphan] = 0.5
        face_rgb = face_rgb.clip(0.0, 1.0).astype(np.float32)

        print(
            f"[setup_mesh_tracer] baked per-face RGB from Gaussians "
            f"(M={n_faces}, N_g={n_g}, k={k_eff}, "
            f"spacing={spacing:.4g}, cutoff={cutoff:.4g}, "
            f"orphans={int(orphan.sum())}/{n_faces} "
            f"[{100.0 * orphan.mean():.1f}%])"
        )
        return face_rgb

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, args):
        """Initialise the Gaussians and default emitters from a point cloud."""
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        sh_features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        sh_features[:, :3, 0 ] = fused_color
        sh_features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 2)
        rots = torch.rand((fused_point_cloud.shape[0], 4), device="cuda")

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        base_color = self.inverse_base_color_activation(torch.full_like(fused_point_cloud, self.init_base_color_value))
        metallic = self.inverse_metallic_activation(torch.full_like(opacities, self.init_metallic_value))
        roughness = self.inverse_roughness_activation(torch.full_like(opacities,  self.init_roughness_value))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._base_color = nn.Parameter(base_color.requires_grad_(True))
        self._roughness = nn.Parameter(roughness.requires_grad_(True))
        self._metallic = nn.Parameter(metallic.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._features_dc = nn.Parameter(sh_features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(sh_features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))

        self.env_map = LocalAreaEmitters(
            num_lights=32,
            pc_xyz=self._xyz,
            device='cuda',
            rho_max_softplus_pre=self.sg_rho_max_softplus_pre,
        )
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def _freeze_geometry(self):
        """Disable gradients for positions, scales, rotations, opacities and SH coefficients."""
        for name in ("_xyz", "_scaling", "_rotation", "_opacity",
                     "_features_dc", "_features_rest"):
            p = getattr(self, name, None)
            if isinstance(p, nn.Parameter):
                p.requires_grad_(False)

    def training_setup(self, training_args):
        """Build the optimizer and LR schedules for the emitters and materials; geometry starts frozen."""
        self._freeze_geometry()

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': self.env_map.parameters(), 'lr': training_args.envmap_cubemap_lr, "name": "env"},
            {'params': [self._base_color], 'lr': training_args.base_color_lr, "name": "base_color"},
            {'params': [self._roughness], 'lr': training_args.roughness_lr, "name": "roughness"},
            {'params': [self._metallic], 'lr': training_args.metallic_lr, "name": "metallic"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.lr_schedulers = {}
        mat_steps = training_args.material_lr_decay_end - training_args.material_lr_decay_start
        self.lr_schedulers["base_color"] = get_expon_lr_func(lr_init=training_args.base_color_lr, lr_final=0.0, max_steps=mat_steps)
        self.lr_schedulers["roughness"] = get_expon_lr_func(lr_init=training_args.roughness_lr, lr_final=0.0, max_steps=mat_steps)
        self.lr_schedulers["metallic"] = get_expon_lr_func(lr_init=training_args.metallic_lr, lr_final=0.0, max_steps=mat_steps)

        light_steps = training_args.light_lr_decay_end - training_args.light_lr_decay_start
        self.lr_schedulers["env"] = get_expon_lr_func(lr_init=training_args.envmap_cubemap_lr, lr_final=training_args.envmap_cubemap_lr * 0.1, max_steps=light_steps)

    GEOMETRY_GROUPS = ("xyz", "scaling", "rotation", "opacity")

    def enable_geometry_optimization(self, training_args, extent):
        """Add positions, scales, rotations and opacities to the optimizer for the joint stage,
        with learning rates decaying over `optimize_geometry_until` iterations."""
        steps = int(getattr(training_args, "optimize_geometry_until", 0))
        if steps <= 0:
            return
        scale = float(self.spatial_lr_scale) if float(self.spatial_lr_scale) > 0 else float(extent)
        specs = [
            ("xyz", self._xyz, training_args.position_lr_init * scale, training_args.position_lr_final * scale),
            ("scaling", self._scaling, training_args.scaling_lr, 0.0),
            ("rotation", self._rotation, training_args.rotation_lr, 0.0),
            ("opacity", self._opacity, training_args.opacity_lr, 0.0),
        ]
        for name, param, lr0, lr1 in specs:
            param.requires_grad_(True)
            self.optimizer.add_param_group({'params': [param], 'lr': lr0, "name": name})
            self.lr_schedulers[name] = get_expon_lr_func(lr_init=lr0, lr_final=lr1, max_steps=steps)
        print(f"[geometry] optimizing xyz/scaling/rotation/opacity for {steps} iters "
              f"(xyz lr {specs[0][2]:.2e} -> {specs[0][3]:.2e}, spatial scale {scale:.3f})")

    def freeze_geometry_groups(self):
        """Zero the geometry learning rates and stop their gradients (end of the joint stage)."""
        for param_group in self.optimizer.param_groups:
            if param_group["name"] in self.GEOMETRY_GROUPS:
                param_group['lr'] = 0.0
                for p in param_group['params']:
                    p.requires_grad_(False)
                    p.grad = None

    def update_learning_rate(self, iteration, update_group):
        """Apply the scheduled learning rate to the parameter groups named in `update_group`."""
        for param_group in self.optimizer.param_groups:
            name = param_group["name"]
            if name in self.lr_schedulers and name in update_group:
                new_lr = self.lr_schedulers[name](iteration)
                param_group['lr'] = new_lr

    def construct_list_of_attributes(self):
        """PLY vertex property names, in save order."""
        l = ['x', 'y', 'z']
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append(f'f_dc_{i}')
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append(f'f_rest_{i}')
        l.append('opacity')
        l.append('metallic')
        l.append('roughness')
        for i in range(self._base_color.shape[1]):
            l.append(f'base_color_{i}')
        for i in range(self._scaling.shape[1]):
            l.append(f'scale_{i}')
        for i in range(self._rotation.shape[1]):
            l.append(f'rot_{i}')
        return l

    def save_ply(self, path):
        """Write the Gaussians to a PLY and the emitters to `<name>1.map` next to it."""
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()

        metallic = self._metallic.detach().cpu().numpy()
        roughness = self._roughness.detach().cpu().numpy()
        base_color = self._base_color.detach().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, f_dc, f_rest, opacities, metallic, roughness, base_color, scale, rotation), axis=1)

        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

        if self.env_map is not None:
            save_path = path.replace('.ply', '1.map')
            torch.save(to_builtin(self.env_map.capture()), save_path)

    def load_ply(self, path):
        """Load the Gaussians from a PLY and the emitters from `<name>1.map` when present."""
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        base_color = np.stack((np.asarray(plydata.elements[0]['base_color_0']),
                              np.asarray(plydata.elements[0]['base_color_1']),
                              np.asarray(plydata.elements[0]['base_color_2'])),  axis=1)

        roughness = np.asarray(plydata.elements[0]["roughness"])[..., np.newaxis]
        metallic = np.asarray(plydata.elements[0]["metallic"])[..., np.newaxis]
        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # (P, 3 * C) -> (P, 3, C), C = number of SH coefficients without DC
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))
        self.active_sh_degree = self.max_sh_degree

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        # Three scale columns: move the thin axis to column 2 and keep the in-plane pair.
        if scales.shape[1] == 3:
            scales_t = torch.from_numpy(scales).to(torch.float32)
            rots_t = torch.from_numpy(rots).to(torch.float32)
            with torch.no_grad():
                thin_axis = scales_t.exp().argmin(dim=1)
                axis_0_frac = (thin_axis == 0).float().mean().item()
                axis_1_frac = (thin_axis == 1).float().mean().item()
                axis_2_frac = (thin_axis == 2).float().mean().item()
                permuted_frac = axis_0_frac + axis_1_frac
                scales_t, rots_t = _permute_thin_axis_to_z(scales_t, rots_t)
            scales = scales_t[:, :2].contiguous().cpu().numpy()
            rots = rots_t.contiguous().cpu().numpy()
            print(
                f"[load_ply] thin-axis distribution: "
                f"{axis_0_frac:.1%} / {axis_1_frac:.1%} / {axis_2_frac:.1%}; "
                f"permuted {permuted_frac:.1%} of Gaussians."
            )
        elif scales.shape[1] == 2:
            print(
                "[load_ply] _scaling has 2 columns — skipping thin-axis "
                "permutation (assumed already in AEGIR convention)."
            )

        # Geometry is loaded frozen; materials stay trainable.
        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(False))
        self._metallic = nn.Parameter(torch.tensor(metallic, dtype=torch.float, device="cuda").requires_grad_(True))
        self._roughness = nn.Parameter(torch.tensor(roughness, dtype=torch.float, device="cuda").requires_grad_(True))
        self._base_color = nn.Parameter(torch.tensor(base_color, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(False))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(False))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(False))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(False))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(False))

        map_path = path.replace('.ply', '1.map')
        if os.path.exists(map_path):
            map_ckpt = load_checkpoint(map_path)
            self.env_map = LocalAreaEmitters(
                num_lights=32,
                pc_xyz=self._xyz,
                device='cuda',
                rho_max_softplus_pre=self.sg_rho_max_softplus_pre,
            )
            self.env_map.restore(map_ckpt)

    def trace(self, rays_o, rays_d, t_min=None, t_max=None, **kwargs):
        """Trace rays of shape [N, S, 3] against the mesh; `t_min` offsets the origins along the ray
        and hits beyond `t_max` ([N, S] or [N, S, 1]) count as misses.

        Returns `color` [N, S, 3] (per-face RGB), `normal` [N, S, 3], `feature` [N, S, 4] (zeros),
        `depth` [N, S] (1e9 on a miss) and `alpha` [N, S] (1 on a hit). Other keyword arguments are ignored.
        """
        if self.mesh_tracer is None:
            raise RuntimeError(
                "GaussianModel.trace called before setup_mesh_tracer."
            )

        # The BVH kernel is not differentiable; the outputs are constants.
        with torch.no_grad():
            rays_dim_3d = rays_o.shape  # [N, S, 3]
            N, S = rays_dim_3d[0], rays_dim_3d[1]

            # Skip the hit on the originating triangle.
            if t_min is not None and t_min > 0:
                rays_o = rays_o + rays_d * t_min

            rays_o_flat = rays_o.reshape(-1, 3).contiguous()
            rays_d_flat = rays_d.reshape(-1, 3).contiguous()

            positions, face_normals, depth_raw, prim_idx = self.mesh_tracer.trace(
                rays_o_flat, rays_d_flat,
                double_sided=getattr(self, "mesh_double_sided", False),
            )

            face_normals = face_normals.reshape(N, S, 3)
            depth = depth_raw.reshape(N, S)
            prim_idx = prim_idx.reshape(N, S)

            # The kernel zeroes the face normal on a miss.
            hit_mask = face_normals.norm(dim=-1) > 0.5  # [N, S]

            if t_max is not None:
                tmax = t_max
                if tmax.dim() == 3 and tmax.shape[-1] == 1:
                    tmax = tmax.squeeze(-1)
                within_tmax = depth < tmax
            else:
                within_tmax = torch.ones_like(depth, dtype=torch.bool)

            effective_hit = hit_mask & within_tmax  # [N, S]
            alpha = effective_hit.float()           # [N, S]

            depth = torch.where(effective_hit, depth, torch.full_like(depth, 1e9))

            # prim_idx is -1 on a miss.
            safe_idx = prim_idx.clamp_min(0).long()
            face_color = self.mesh_face_rgb[safe_idx]              # [N, S, 3]
            color = face_color * effective_hit.unsqueeze(-1).float()

            # The mesh has no materials; callers split the 4 channels into base color (3) and roughness (1).
            feature = torch.zeros((N, S, 4), device=rays_o.device, dtype=rays_o.dtype)

            normal = face_normals * effective_hit.unsqueeze(-1).float()

        return {
            "color": color.detach(),
            "normal": normal.detach(),
            "feature": feature.detach(),
            "depth": depth.detach(),
            "alpha": alpha.detach(),
        }
