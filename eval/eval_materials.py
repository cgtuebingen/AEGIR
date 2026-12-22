"""Albedo evaluation of a trained model against ground-truth albedo images.

Reads the base-color renders written by `render.py`
(`<model_dir>/test/ours_<N>/base_color/*.png`, latest N) and reports
PSNR / SSIM / LPIPS on the test views, both after a per-image, per-channel
least-squares alignment to the ground truth and without alignment. Also fits
the global per-channel albedo scale k (ground truth ~= k * prediction) in sRGB
and in linear space.

Test view i is matched to frame i * N of `<source_path>/transforms_test.json`,
where N is the `--test_stride` of the render (1 by default), read from the
`test_stride.json` that `render.py` writes next to the images; its ground truth
is `<gt_albedo>/<basename of the frame's file_path>.png`.

    python render.py -m <model_dir> --eval --skip_train
    python eval/eval_materials.py -m <model_dir> --gt_albedo <gt_albedo_dir>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import read_cfg_args  # noqa: E402
from lpipsPyTorch import lpips  # noqa: E402
from utils.loss_utils import ssim as ssim_fn  # noqa: E402


def srgb_to_linear(x):
    """sRGB electro-optical transfer function."""
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def psnr_t(a, b):
    """PSNR of two images in [0, 1]."""
    return float(20 * torch.log10(1.0 / torch.sqrt(((a - b) ** 2).mean().clamp_min(1e-12))))


def cfg_source(run_dir):
    """Return the `source_path` stored in the `cfg_args` of a trained model."""
    return read_cfg_args(run_dir)["source_path"]


def latest_render(run_dir):
    """Return the newest `test/ours_<N>` folder of a model with its `test_stride` and view count.

    Both numbers come from the `test_stride.json` that `render.py` writes into the folder after
    saving its images, so they always describe the images that are scored.
    """
    render_dirs = sorted(glob.glob(os.path.join(run_dir, "test", "ours_*", "base_color")),
                         key=lambda p: int(p.split("ours_")[1].split(os.sep)[0]))
    if not render_dirs:
        raise RuntimeError(f"no test/ours_*/base_color in {run_dir} (render.py not run?)")
    render_dir = os.path.dirname(render_dirs[-1])
    meta_path = os.path.join(render_dir, "test_stride.json")
    if not os.path.exists(meta_path):
        raise RuntimeError(
            f"{meta_path} is missing: the render was interrupted or made by an older render.py. "
            "Run `render.py -m <model_dir> --eval --skip_train` again.")
    with open(meta_path) as f:
        meta = json.load(f)
    stride, n_views = int(meta["test_stride"]), int(meta["n_views"])
    missing = [i for i in range(n_views)
               if not os.path.exists(os.path.join(render_dir, "base_color", f"{i:05d}.png"))]
    if missing:
        raise RuntimeError(
            f"{render_dir}/base_color lacks {len(missing)} of the {n_views} views listed in "
            "test_stride.json. Run render.py again.")
    return render_dir, stride, n_views


def load_gt_albedo(source_path, gt_albedo, stride, n_views):
    """Return one ground-truth albedo image (or None) per rendered test view, in render order."""
    frames = json.load(open(os.path.join(source_path, "transforms_test.json")))["frames"]
    frames = frames[::stride]   # render.py --test_stride renders this subset, in this order
    if len(frames) != n_views:
        raise RuntimeError(
            f"the render holds {n_views} test views, but {source_path}/transforms_test.json gives "
            f"{len(frames)} at stride {stride}: the dataset is not the one that was rendered.")
    gts = []
    for fr in frames:
        gp = os.path.join(gt_albedo, os.path.basename(fr["file_path"]))
        gp = gp if gp.endswith(".png") else gp + ".png"
        gts.append(np.asarray(Image.open(gp).convert("RGB"), np.float32) / 255.0 if os.path.exists(gp) else None)
    return gts


@torch.no_grad()
def albedo_metrics(render_dir, gts, keep=lambda i: True):
    """Aligned and raw albedo PSNR/SSIM/LPIPS plus the global albedo scale over the views of
    `render_dir` (a `test/ours_<N>` folder); `gts[i]` is the ground truth of view i."""
    pairs = []
    # Images with an index beyond `gts` are left over from an earlier render with more views.
    for idx in range(len(gts)):
        p = os.path.join(render_dir, "base_color", f"{idx:05d}.png")
        if gts[idx] is None or not keep(idx):
            continue
        P = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0
        G = gts[idx]
        if G.shape[:2] != P.shape[:2]:
            G = np.asarray(Image.fromarray((G * 255).astype(np.uint8)).resize((P.shape[1], P.shape[0]), getattr(Image, "Resampling", Image).BOX), np.float32) / 255.0
        m = (G.max(-1) > 1e-3) & (P.max(-1) > 1e-6)
        if m.sum() >= 100:
            pairs.append((P, G, m))
    if not pairs:
        raise RuntimeError("no scorable albedo views")
    num = np.zeros(3); den = np.zeros(3); num_l = np.zeros(3); den_l = np.zeros(3)
    for P, G, m in pairs:
        Pl, Gl = srgb_to_linear(P), srgb_to_linear(G)
        for c in range(3):
            num[c] += (P[..., c][m] * G[..., c][m]).sum(); den[c] += (P[..., c][m] ** 2).sum()
            num_l[c] += (Pl[..., c][m] * Gl[..., c][m]).sum(); den_l[c] += (Pl[..., c][m] ** 2).sum()
    k_rgb = (num / np.maximum(den, 1e-8)).tolist()          # least-squares k on sRGB values
    k_rgb_lin = (num_l / np.maximum(den_l, 1e-8)).tolist()  # least-squares k on linear values
    out = {}
    for align in (True, False):
        acc = [0.0, 0.0, 0.0]
        for P, G, m in pairs:
            Q = P
            if align:
                s = np.array([(P[..., c][m] * G[..., c][m]).sum() / max((P[..., c][m] ** 2).sum(), 1e-8) for c in range(3)], np.float32)
                Q = np.clip(P * s, 0.0, 1.0)
            a = torch.from_numpy(Q.transpose(2, 0, 1))[None].cuda()
            b = torch.from_numpy(G.transpose(2, 0, 1))[None].cuda()
            acc[0] += psnr_t(a, b); acc[1] += float(ssim_fn(a, b).mean()); acc[2] += float(lpips(a[0], b[0], net_type="vgg").mean())
        out["albedo_aligned" if align else "albedo_raw"] = {"psnr": acc[0] / len(pairs), "ssim": acc[1] / len(pairs), "lpips": acc[2] / len(pairs), "n": len(pairs)}
    out["albedo_scale_k_rgb"] = k_rgb
    out["albedo_scale_k_rgb_linear"] = k_rgb_lin
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Albedo PSNR/SSIM/LPIPS of a trained model against ground-truth albedo.")
    p.add_argument("-m", "--model_path", required=True,
                   help="trained model folder, already rendered with `render.py --eval --skip_train`")
    p.add_argument("--gt_albedo", required=True,
                   help="folder of ground-truth albedo PNGs named like the test frames")
    p.add_argument("-s", "--source_path", default=None,
                   help="dataset folder holding transforms_test.json (default: source_path saved in <model>/cfg_args)")
    p.add_argument("--out", default=None, help="output JSON (default: <model>/albedo_metrics.json)")
    p.add_argument("--stride", type=int, default=1, help="score only every N-th rendered test view")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = args.model_path
    src = args.source_path or cfg_source(run_dir)
    res = {"model_path": run_dir}
    if args.stride > 1:
        res["subset_stride"] = args.stride
    # View i of the render is test frame i * stride.
    render_dir, stride, n_views = latest_render(run_dir)
    res["test_stride"] = stride
    gts = load_gt_albedo(src, args.gt_albedo, stride, n_views)
    if not any(g is not None for g in gts):
        raise RuntimeError(f"no ground-truth albedo found in {args.gt_albedo}")
    k_sub = args.stride
    keep = (lambda i: i % k_sub == 0) if k_sub > 1 else (lambda i: True)
    res.update(albedo_metrics(render_dir, gts, keep))

    out = args.out or os.path.join(run_dir, "albedo_metrics.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    a, r = res["albedo_aligned"], res["albedo_raw"]
    print(f"[eval_materials] {a['n']} views")
    print(f"  aligned  PSNR {a['psnr']:.2f}  SSIM {a['ssim']:.3f}  LPIPS {a['lpips']:.3f}")
    print(f"  raw      PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.3f}  LPIPS {r['lpips']:.3f}")
    print(f"  albedo scale k (linear RGB) {[round(v, 4) for v in res['albedo_scale_k_rgb_linear']]}")
    print(f"[eval_materials] wrote {out}")


if __name__ == "__main__":
    main()
