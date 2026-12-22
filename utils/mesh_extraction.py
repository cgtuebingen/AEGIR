"""TSDF mesh extraction from a 2DGS model, following the bounded extraction of 2DGS (Huang et al., 2024).

The expected depth of each view is fused into an Open3D `ScalableTSDFVolume`
(voxel size `scene_scale / mesh_voxel_divisor`, truncation 5 voxels), meshed with
marching cubes and cleaned of small connected components. No smoothing is applied.
"""

from __future__ import annotations

import math
import os
from typing import Iterable, Optional

import numpy as np
import torch
import trimesh
from tqdm import tqdm

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from utils.system_utils import resolve_mesh_path


_CACHE_BASENAME = "scene_extracted.ply"
_CACHE_MIN_BYTES = 1000  # smaller cache files are treated as corrupt


def _import_open3d():
    """Import Open3D on first use."""
    try:
        import open3d as o3d  # noqa: WPS433
    except ImportError as exc:
        raise RuntimeError(
            "open3d is required for automatic mesh extraction. "
            "Install with `pip install open3d` or supply --mesh_path manually."
        ) from exc
    return o3d


def _estimate_scene_scale_from_gaussians(gaussians) -> float:
    """Diagonal of the 2%-98% per-axis quantile box of the Gaussian centers."""
    xyz = gaussians.get_xyz.detach().float()
    lo = torch.quantile(xyz, 0.02, dim=0)
    hi = torch.quantile(xyz, 0.98, dim=0)
    return float(torch.norm(hi - lo).item())


@torch.no_grad()
def _render_for_extraction(viewpoint_camera, gaussians, bg_color):
    """Rasterize the SH color, alpha and expected depth of one view."""
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=gaussians.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    screenspace_points = torch.zeros_like(
        gaussians.get_xyz, dtype=gaussians.get_xyz.dtype, device="cuda"
    )

    _, rendered_image, _, _, allmap = rasterizer(
        means3D=gaussians.get_xyz,
        means2D=screenspace_points,
        shs=gaussians.get_features,
        colors_precomp=None,
        features=None,
        opacities=gaussians.get_opacity,
        scales=gaussians.get_scaling,
        rotations=gaussians.get_rotation,
        cov3D_precomp=None,
    )

    # allmap[0] is the alpha-weighted depth, allmap[1] the alpha; depth 0 means no observation.
    render_alpha = allmap[1:2]
    render_depth = allmap[0:1] / render_alpha.clamp_min(1e-6)
    render_depth = torch.nan_to_num(render_depth, 0.0, 0.0)

    return {
        "render": rendered_image,
        "rend_alpha": render_alpha,
        "surf_depth": render_depth,
    }


def _open3d_intrinsic_for(camera, o3d):
    """Open3D pinhole intrinsics of a `Camera`."""
    W = int(camera.image_width)
    H = int(camera.image_height)
    fx = W / (2.0 * math.tan(camera.FoVx * 0.5))
    fy = H / (2.0 * math.tan(camera.FoVy * 0.5))
    # Principal point at (W - 1) / 2, as in the 2DGS mesh extractor.
    cx = (W - 1) / 2.0
    cy = (H - 1) / 2.0
    return o3d.camera.PinholeCameraIntrinsic(width=W, height=H, fx=fx, fy=fy, cx=cx, cy=cy)


def _open3d_extrinsic_for(camera) -> np.ndarray:
    """World-to-camera matrix of a `Camera` (`world_view_transform` is stored transposed)."""
    return np.asarray(camera.world_view_transform.T.detach().cpu().numpy(), dtype=np.float64)


def _o3d_mesh_to_trimesh(o3d_mesh) -> "trimesh.Trimesh":
    """Convert an Open3D `TriangleMesh` to a `trimesh.Trimesh`, keeping vertex colors."""
    verts = np.asarray(o3d_mesh.vertices, dtype=np.float64)
    faces = np.asarray(o3d_mesh.triangles, dtype=np.int64)

    if o3d_mesh.has_vertex_colors():
        rgb = np.asarray(o3d_mesh.vertex_colors, dtype=np.float64)
        rgba_u8 = np.empty((verts.shape[0], 4), dtype=np.uint8)
        rgba_u8[:, :3] = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        rgba_u8[:, 3] = 255
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=rgba_u8, process=False)
    else:
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    return mesh


def _prune_small_components(o3d_mesh, *, keep_cc_frac: float, verbose: bool):
    """Remove connected components with fewer than `keep_cc_frac * largest` faces."""
    triangle_clusters, cluster_n_triangles, _ = o3d_mesh.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    if cluster_n_triangles.size == 0:
        return o3d_mesh

    largest = int(cluster_n_triangles.max())
    threshold = max(1, int(largest * float(keep_cc_frac)))

    small_triangles = cluster_n_triangles[triangle_clusters] < threshold
    n_dropped = int(np.count_nonzero(small_triangles))
    if n_dropped > 0:
        o3d_mesh.remove_triangles_by_mask(small_triangles)
        o3d_mesh.remove_unreferenced_vertices()

    if verbose:
        print(
            f"[mesh_extraction] component prune: "
            f"clusters={len(cluster_n_triangles)}, largest={largest}, "
            f"threshold={threshold}, dropped_faces={n_dropped}"
        )
    return o3d_mesh


@torch.no_grad()
def extract_mesh_from_gaussians(
    gaussians,
    cameras: Iterable,
    *,
    voxel_size: Optional[float] = None,
    sdf_trunc: Optional[float] = None,
    depth_trunc: Optional[float] = None,
    bg_color: Optional[torch.Tensor] = None,
    pipe=None,
    scene_scale: Optional[float] = None,
    keep_cc_frac: Optional[float] = None,
    camera_stride: Optional[int] = None,
    verbose: bool = True,
) -> "trimesh.Trimesh":
    """Extract a `trimesh.Trimesh` with vertex colors from the Gaussians by TSDF fusion.

    Unset arguments default to `voxel_size = scene_scale / pipe.mesh_voxel_divisor`,
    `sdf_trunc = 5 * voxel_size`, `depth_trunc = 5 * scene_scale`,
    `keep_cc_frac = pipe.mesh_keep_cc_frac` (0 disables component pruning) and
    `camera_stride = pipe.mesh_camera_stride`.
    """
    o3d = _import_open3d()

    cameras = list(cameras)
    if not cameras:
        raise RuntimeError("extract_mesh_from_gaussians: no cameras to integrate over.")

    if camera_stride is None:
        camera_stride = int(getattr(pipe, "mesh_camera_stride", 1) or 1)
    camera_stride = max(1, int(camera_stride))
    if camera_stride > 1:
        cameras_full = cameras
        cameras = cameras_full[::camera_stride]
        if verbose:
            print(
                f"[mesh_extraction] Camera subsampling: stride={camera_stride}, "
                f"integrating {len(cameras)} / {len(cameras_full)} views."
            )

    if scene_scale is None:
        scene_scale = _estimate_scene_scale_from_gaussians(gaussians)
    scene_scale = float(scene_scale)

    if voxel_size is None:
        divisor = float(getattr(pipe, "mesh_voxel_divisor", 768.0) or 768.0)
        voxel_size = scene_scale / divisor
    if sdf_trunc is None:
        sdf_trunc = 5.0 * float(voxel_size)
    if depth_trunc is None:
        depth_trunc = 5.0 * scene_scale

    if verbose:
        print(
            f"[mesh_extraction] Bounded TSDF integration over {len(cameras)} views "
            f"(scene_scale={scene_scale:.4g}, voxel_size={voxel_size:.4g}, "
            f"sdf_trunc={sdf_trunc:.4g}, depth_trunc={depth_trunc:.4g})."
        )

    if bg_color is None:
        bg_color = torch.zeros(3, dtype=torch.float32, device="cuda")

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_size),
        sdf_trunc=float(sdf_trunc),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    iterator = tqdm(cameras, desc="Integrating views into TSDF") if verbose else cameras
    for cam in iterator:
        render_pkg = _render_for_extraction(cam, gaussians, bg_color)

        rgb = render_pkg["render"].clamp(0.0, 1.0)
        depth = render_pkg["surf_depth"]  # [1, H, W]
        alpha = render_pkg["rend_alpha"]  # [1, H, W]

        rgb_np = (rgb * 255.0).permute(1, 2, 0).to(torch.uint8).contiguous().cpu().numpy()
        depth_np = depth.squeeze(0).contiguous().cpu().numpy().astype(np.float32)

        # Skip half-covered silhouette pixels (alpha < 0.5).
        alpha_np = alpha.squeeze(0).cpu().numpy()
        depth_np = depth_np.copy()
        depth_np[alpha_np < 0.5] = 0.0

        # Skip depths beyond `depth_trunc`.
        depth_np = np.where(depth_np > float(depth_trunc), 0.0, depth_np).astype(np.float32)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb_np)),
            o3d.geometry.Image(np.ascontiguousarray(depth_np)),
            depth_scale=1.0,
            depth_trunc=float(depth_trunc),
            convert_rgb_to_intensity=False,
        )

        intrinsic = _open3d_intrinsic_for(cam, o3d)
        extrinsic = _open3d_extrinsic_for(cam)
        volume.integrate(rgbd, intrinsic, extrinsic)

    o3d_mesh = volume.extract_triangle_mesh()

    if keep_cc_frac is None:
        keep_cc_frac = float(getattr(pipe, "mesh_keep_cc_frac", 1e-3) or 0.0)
    else:
        keep_cc_frac = float(keep_cc_frac)

    if keep_cc_frac > 0.0:
        o3d_mesh = _prune_small_components(
            o3d_mesh,
            keep_cc_frac=keep_cc_frac,
            verbose=verbose,
        )

    o3d_mesh.compute_vertex_normals()

    mesh = _o3d_mesh_to_trimesh(o3d_mesh)
    if verbose:
        print(
            f"[mesh_extraction] Extracted {len(mesh.vertices)} vertices / "
            f"{len(mesh.faces)} faces."
        )
    return mesh


def _cache_path_for(model_path: str) -> str:
    return os.path.join(model_path, _CACHE_BASENAME)


def _is_usable_cache(path: str) -> bool:
    if not path or not os.path.exists(path):
        return False
    try:
        return os.path.getsize(path) > _CACHE_MIN_BYTES
    except OSError:
        return False


def _scene_cameras_for_extraction(scene):
    """Training cameras of `scene`, or its test cameras when no training camera is loaded."""
    train_dict = getattr(scene, "train_cameras", {}) or {}
    if train_dict:
        scale = sorted(train_dict.keys())[0]
        cams = train_dict.get(scale) or []
        if cams:
            return cams

    test_dict = getattr(scene, "test_cameras", {}) or {}
    if test_dict:
        scale = sorted(test_dict.keys())[0]
        cams = test_dict.get(scale) or []
        if cams:
            print(
                "[mesh_extraction] Warning: no training cameras available; "
                "TSDF-integrating over test cameras instead."
            )
            return cams

    raise RuntimeError(
        "ensure_mesh: Scene exposes no usable cameras for TSDF integration. "
        "Re-run without --skip_train (and --skip_test), or provide "
        "--mesh_path explicitly."
    )


def _load_scene_for_extraction(args, gaussians, loaded_iter):
    """Build a `Scene` with training cameras only, for callers that have none."""
    # Imported here to keep the `scene` package out of this module's import time.
    from scene import Scene

    return Scene(
        args,
        gaussians,
        load_iteration=loaded_iter,
        shuffle=False,
        skip_train=False,
        skip_test=True,
    )


def _save_trimesh_ply(mesh: "trimesh.Trimesh", output_path: str) -> None:
    """Export `mesh` (with vertex colors) to `output_path`."""
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    mesh.export(output_path)


def ensure_mesh(
    gaussians,
    *,
    scene=None,
    args=None,
    pipe=None,
    loaded_iter: Optional[int] = None,
) -> str:
    """Return the path of the visibility mesh, extracting and caching one if needed.

    Order: `--mesh_path`, `<source_path>/scene.obj|ply`, the cached
    `<model_path>/scene_extracted.ply`, then a fresh extraction written to that cache.
    Pass either `scene` or `args` (a `Scene` is then built when cameras are needed).
    """
    if scene is None and args is None:
        raise ValueError("ensure_mesh: pass either `scene=` or `args=`.")

    if scene is not None:
        model_path = getattr(scene, "model_path", "") or ""
        scene_mesh_path = getattr(scene, "mesh_path", None) or ""
    else:
        model_path = getattr(args, "model_path", "") or ""
        scene_mesh_path = ""

    if scene_mesh_path:
        candidate = scene_mesh_path
    else:
        candidate = resolve_mesh_path(args, raise_on_missing=False) if args is not None else ""

    if candidate and os.path.exists(candidate):
        return candidate

    if not model_path:
        raise RuntimeError(
            "ensure_mesh: cannot extract a mesh because no `model_path` is "
            "available. Provide --mesh_path explicitly or specify -m/--model_path."
        )

    cache_path = _cache_path_for(model_path)

    if _is_usable_cache(cache_path):
        print(f"[mesh_extraction] Using cached extracted mesh: {cache_path}")
        return cache_path

    if os.path.exists(cache_path):
        print(
            f"[mesh_extraction] Warning: existing {cache_path} is unusable "
            f"(size <= {_CACHE_MIN_BYTES} bytes); re-extracting."
        )

    if pipe is None:
        raise RuntimeError(
            "ensure_mesh: PipelineParams (`pipe=`) is required to run the "
            "fallback TSDF extraction."
        )

    if scene is None:
        if args is None:
            raise RuntimeError(
                "ensure_mesh: cannot build a Scene without `args=`."
            )
        print(
            "[mesh_extraction] No mesh available; loading Scene to extract one..."
        )
        scene = _load_scene_for_extraction(args, gaussians, loaded_iter)

    print("=" * 72)
    print("[mesh_extraction] Extracting mesh from 2DGS model "
          "(no --mesh_path provided)...")
    print("=" * 72)

    cameras = _scene_cameras_for_extraction(scene)
    mesh = extract_mesh_from_gaussians(
        gaussians,
        cameras,
        pipe=pipe,
        scene_scale=float(scene.cameras_extent),
    )
    _save_trimesh_ply(mesh, cache_path)
    print(f"[mesh_extraction] Wrote cached mesh to {cache_path}.")
    return cache_path


def resolve_mesh_tracer(
    gaussians,
    *,
    scene=None,
    args=None,
    pipe=None,
    loaded_iter: Optional[int] = None,
) -> None:
    """Set up the mesh ray tracer of `gaussians`.

    With `pipe.estimate_mesh` the mesh is extracted in memory from the Gaussians;
    otherwise the path returned by `ensure_mesh` is loaded.
    """
    if getattr(pipe, "estimate_mesh", False):
        if scene is None:
            if args is None:
                raise RuntimeError(
                    "resolve_mesh_tracer: estimate_mesh=True requires either "
                    "`scene=` or `args=` so a camera list can be obtained."
                )
            scene = _load_scene_for_extraction(args, gaussians, loaded_iter)
        cameras = _scene_cameras_for_extraction(scene)
        gaussians.setup_mesh_tracer(path=None, pipe=pipe, cameras=cameras)
        return

    mesh_path = ensure_mesh(
        gaussians, scene=scene, args=args, pipe=pipe, loaded_iter=loaded_iter
    )
    gaussians.setup_mesh_tracer(mesh_path, pipe=pipe)
