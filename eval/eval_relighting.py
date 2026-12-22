"""Controlled relighting evaluation against ground-truth relit images.

The trained scene keeps its estimated geometry and materials; only the
illumination is replaced by the emitter set of `--lights`, a JSON list with one
world-space ellipsoid per emitter:

    {"id": ..., "center": [x, y, z], "axes": [[u], [v], [w]],
     "radii": [ru, rv, rw], "radiance": [r, g, b]}

Every test view is rendered with direct shading plus one indirect bounce, on a black
background, and compared with `<gt_dir>/rgb/<frame>` (frames listed in
`<gt_dir>/transforms_test.json`, same poses as the test split of the model).

The reference images are expected to be encoded as ACES tone mapping followed
by gamma 1/2.2. One exposure scalar per image is fitted through that same curve
on the linear render, and PSNR / SSIM / LPIPS are computed in that display space.

    python eval/eval_relighting.py -m <model_dir> --lights <lights.json> \
        --gt_dir <relit_renders_dir> --out_dir <out_dir>
"""
import json
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, rendering_equation_chunk  # noqa: E402
from gaussian_renderer.relight_ball import (  # noqa: E402
    bake_face_materials,
    make_lights_from_spec,
    one_bounce_indirect,
    relight_geometry_pass,
    setup_tracer_with_mesh,
)
from scene import Scene  # noqa: E402
from train import compute_room_scale  # noqa: E402


def load_scene_mesh(gaussians, scene, pipe):
    """Extract or load the visibility mesh, attach the mesh tracer and return the trimesh."""
    import trimesh
    from utils.mesh_extraction import ensure_mesh

    mesh_path = ensure_mesh(gaussians, scene=scene, pipe=pipe)
    mesh = trimesh.load(mesh_path, process=False)
    setup_tracer_with_mesh(gaussians, mesh, pipe, mesh_path)
    return mesh


@torch.no_grad()
def render_relit(cam, gaussians, pipe, lights, scene_scale, face_mats,
                 indirect_samples, jitter_seed=1234):
    """Render one view under `lights`: (3, H, W) linear radiance on black, plus the camera mask."""
    geom = relight_geometry_pass(cam, gaussians, pipe, scene_scale)

    env_orig = gaussians.env_map
    gaussians.env_map = lights
    try:
        torch.manual_seed(int(jitter_seed))
        res = rendering_equation_chunk(
            geom["base_color"], geom["roughness"], geom["metallic"],
            geom["normal"], geom["position"], geom["w_o"], gaussians,
            pipe=pipe, training=True, relight=True,
            camera_center=cam.camera_center, light_indices=None,
            scene_scale=scene_scale,
        )
        diffuse, specular = res["diffuse"], res["specular"]
        if indirect_samples > 0:
            ind = one_bounce_indirect(geom, gaussians, pipe, lights,
                                      scene_scale, face_mats,
                                      sample_num=indirect_samples)
            diffuse = diffuse + ind["diffuse"]
            specular = specular + ind["specular"]
    finally:
        gaussians.env_map = env_orig

    H, W, mask = geom["H"], geom["W"], geom["mask"]
    img = torch.zeros(H, W, 3, device=diffuse.device)
    img[mask] = (diffuse + specular).clamp_min(0.0)
    # Linear radiance: the exposure scale is fitted before the display transform.
    img = img.permute(2, 0, 1) * geom["render_alpha"]

    out_mask = getattr(cam, "mask", None)
    if out_mask is not None:
        out_mask = out_mask.to(img.device).float()
        if out_mask.dim() == 2:
            out_mask = out_mask.unsqueeze(0)
        img = img * out_mask
    return img, out_mask


def aces_tonemap(x):
    """ACES filmic tone curve (Narkowicz 2015 fit)."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)


def display_encode(linear):
    """Linear radiance to the display encoding of the reference images: ACES, then gamma 1/2.2."""
    return aces_tonemap(linear).clamp_min(0.0) ** (1.0 / 2.2)


def fit_scale(render_lin, gt_display, valid=None, iters=40):
    """Per-image exposure scalar fitted through the display transform.

    Minimizes || display_encode(s * L) - gt ||^2 over s by golden-section search on log s.
    """
    if valid is None:
        valid = torch.ones_like(gt_display[:1])

    def err(log_s):
        img = display_encode(render_lin * float(np.exp(log_s))) * valid
        return float(((img - gt_display * valid) ** 2).mean())

    lo, hi = np.log(1e-4), np.log(1e4)
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - invphi * (hi - lo), lo + invphi * (hi - lo)
    f1, f2 = err(x1), err(x2)
    for _ in range(iters):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - invphi * (hi - lo)
            f1 = err(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + invphi * (hi - lo)
            f2 = err(x2)
    return float(np.exp((lo + hi) / 2.0))


def main():
    parser = ArgumentParser(description="Controlled relighting evaluation against ground-truth relit images.")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int,
                        help="iteration of the trained model to load (-1: latest)")
    parser.add_argument("--lights", required=True,
                        help="emitter JSON (list of ellipsoids, see the header)")
    parser.add_argument("--gt_dir", required=True,
                        help="ground-truth relit renders: holds rgb/ and transforms_test.json")
    parser.add_argument("--indirect_samples", type=int, default=64,
                        help="rays per pixel of the indirect bounce (0 disables it)")
    parser.add_argument("--denoise", type=int, default=1,
                        help="1: OptiX-denoise the linear render before the exposure fit, 0: off")
    parser.add_argument("--emission_scale", type=float, default=1.0,
                        help="multiplier applied to the radiance of every emitter in --lights")
    parser.add_argument("--max_views", type=int, default=-1,
                        help="evaluate only the first N test views (-1: all)")
    parser.add_argument("--save_images", action="store_true",
                        help="also write the scaled, display-encoded renders and the references")
    parser.add_argument("--out_dir", required=True,
                        help="output folder for relight_results.json (and images)")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    args.eval = True    # always evaluate on the held-out test cameras
    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    from utils.general_utils import safe_state
    safe_state(args.quiet)

    import torchvision
    from PIL import Image
    from lpipsPyTorch import lpips
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    os.makedirs(args.out_dir, exist_ok=True)

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        # The emitter rho cap must be set before the emitters are built.
        if hasattr(pipe, "sg_rho_max_softplus_pre"):
            gaussians.sg_rho_max_softplus_pre = pipe.sg_rho_max_softplus_pre
        scene = Scene(dataset, gaussians, load_iteration=args.iteration,
                      shuffle=False, skip_train=True)
        cams = scene.getTestCameras()
        if not cams:
            raise SystemExit(f"No test cameras found in {dataset.source_path}.")

        mesh = load_scene_mesh(gaussians, scene, pipe)
        scene_scale = compute_room_scale(gaussians.get_xyz)

        specs = json.load(open(args.lights))
        lights = make_lights_from_spec(
            specs, emission_scale=args.emission_scale)
        print(f"[relight_eval] {len(specs)} emitter(s); "
              f"{len(cams)} test view(s); scene_scale={scene_scale:.2f}")

        face_mats = (bake_face_materials(gaussians, mesh)
                     if args.indirect_samples > 0 else None)
        del mesh

        gt_rgb_dir = os.path.join(args.gt_dir, "rgb")
        tj = json.load(open(os.path.join(args.gt_dir,
                                         "transforms_test.json")))
        gt_files = [os.path.basename(f["file_path"]) for f in tj["frames"]]

        if args.save_images:
            for sub in ("render", "gt"):
                os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)

        denoiser = None
        if args.denoise:
            import mitsuba
            mitsuba.set_variant("cuda_ad_rgb")
            denoiser = mitsuba.OptixDenoiser(
                (int(cams[0].image_width), int(cams[0].image_height)))

        n = len(cams) if args.max_views < 0 else min(args.max_views, len(cams))
        rows, ps, ss, lp = [], [], [], []
        for i in range(n):
            img, vmask = render_relit(
                cams[i], gaussians, pipe, lights, scene_scale, face_mats,
                args.indirect_samples)
            if denoiser is not None:
                img = torch.from_numpy(
                    denoiser(mitsuba.TensorXf(img.permute(1, 2, 0))).numpy()
                ).permute(2, 0, 1).cuda().clamp_min(0.0)
                if vmask is not None:
                    img = img * vmask

            gt_path = os.path.join(gt_rgb_dir, gt_files[i])
            gt_img = torch.from_numpy(
                np.asarray(Image.open(gt_path).convert("RGB"),
                           dtype=np.float32) / 255.0
            ).permute(2, 0, 1).cuda()
            if vmask is not None:
                gt_img = gt_img * vmask

            # Fit the exposure through the display encoding, then score in that space.
            s = fit_scale(img, gt_img, vmask)
            img_disp = display_encode(img * s)
            if vmask is not None:
                img_disp = img_disp * vmask

            p = psnr(img_disp, gt_img).mean().double().item()
            q = ssim(img_disp, gt_img).mean().double().item()
            lp_v = lpips(img_disp, gt_img,
                         net_type="vgg").mean().double().item()
            ps.append(p)
            ss.append(q)
            lp.append(lp_v)
            rows.append({"view": i, "gt": gt_files[i], "scale": s,
                         "psnr": p, "ssim": q, "lpips": lp_v})

            if args.save_images:
                torchvision.utils.save_image(
                    img_disp, os.path.join(args.out_dir, "render",
                                           f"{i:05d}.png"))
                torchvision.utils.save_image(
                    gt_img, os.path.join(args.out_dir, "gt", f"{i:05d}.png"))
            if i % 10 == 0 or i == n - 1:
                print(f"  view {i + 1}/{n}  psnr={p:.2f} ssim={q:.3f} "
                      f"lpips={lp_v:.3f} scale={s:.4g}", flush=True)

    summary = {
        "n_views": n,
        "psnr_avg": float(np.mean(ps)),
        "ssim_avg": float(np.mean(ss)),
        "lpips_avg": float(np.mean(lp)),
        "scale_mode": "per_image_scalar",
        "indirect_samples": args.indirect_samples,
        "denoise": int(bool(args.denoise)),
        "per_view": rows,
    }
    out_json = os.path.join(args.out_dir, "relight_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[RESULT] PSNR {summary['psnr_avg']:.2f}  "
          f"SSIM {summary['ssim_avg']:.4f}  LPIPS {summary['lpips_avg']:.4f}")
    print(f"[out] {out_json}")


if __name__ == "__main__":
    main()
