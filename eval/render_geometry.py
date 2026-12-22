"""Dump the rasterized geometry of every test view of a trained model.

Writes one `<image name>.npz` per test view with `normal` (3, H, W; world
space), `depth` (H, W; surface depth along the camera z axis) and `alpha`
(H, W). `eval_geometry.py` compares these with ground-truth depth and normals.

    python eval/render_geometry.py -m <model_dir> --geo_out <geo_root>/<scene>
"""

import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render_ir  # noqa: E402
from scene import Scene  # noqa: E402
from train import compute_room_scale  # noqa: E402
from utils.general_utils import safe_state  # noqa: E402


def main():
    parser = ArgumentParser(description="Dump per-view normal / depth / alpha buffers of a trained model.")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int,
                        help="iteration of the trained model to load (-1: latest)")
    parser.add_argument("--geo_out", required=True,
                        help="output folder for the per-view .npz files")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    safe_state(args.quiet)

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    os.makedirs(args.geo_out, exist_ok=True)

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        if hasattr(pipe, "sg_rho_max_softplus_pre"):
            gaussians.sg_rho_max_softplus_pre = pipe.sg_rho_max_softplus_pre
        scene = Scene(dataset, gaussians, load_iteration=args.iteration,
                      shuffle=False, skip_train=True, skip_test=False)
        bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                          dtype=torch.float32, device="cuda")
        views = scene.getTestCameras()
        if not views:
            raise SystemExit("No test cameras: the model was trained without --eval; pass --eval.")
        scene_scale = compute_room_scale(gaussians.get_xyz)
        for idx, view in enumerate(views):
            # material_only: rasterized buffers only, no shading and no ray tracing.
            pkg = render_ir(view, gaussians, pipe, bg, scene_scale=scene_scale,
                            material_only=True)
            name = getattr(view, "image_name", None) or f"{idx:05d}"
            np.savez_compressed(
                os.path.join(args.geo_out, f"{name}.npz"),
                normal=pkg["rend_normal"].detach().cpu().numpy().astype(np.float32),
                depth=pkg["surf_depth"][0].detach().cpu().numpy().astype(np.float32),
                alpha=pkg["rend_alpha"][0].detach().cpu().numpy().astype(np.float32),
            )
        print(f"[render_geometry] saved {len(views)} views -> {args.geo_out}")


if __name__ == "__main__":
    main()
