"""Depth and normal evaluation of the geometry dumped by `render_geometry.py`.

For every scene, the per-view `.npz` files in `<geo_root>/<scene>/` (world-space
normal, z-depth, alpha) are compared with the ground truth stored in
`<source_root>/<scene>/`: depth in `gt_depth/<name>.npy` and camera-space
normals in `normal/<name>.png`, encoded as (n + 1) / 2 in OpenCV camera axes.

  Depth, without scale or shift alignment, on pixels with gt > 0.1:
    abs_rel = mean(|gt - pred| / gt)        sq_rel   = mean((gt - pred)^2 / gt)
    rmse    = sqrt(mean((gt - pred)^2))     rmse_log = mean(|ln gt - ln pred|)
    a1 / a2 / a3 = % of pixels with max(gt / pred, pred / gt) < 1.25 / 1.25^2 / 1.25^3
    abs_rel_aligned / rmse_aligned: after a per-image least-squares scale and shift.
  Normals, in world space:
    mae = mean angular error in degrees; n1125 / n2250 / n30 = % of pixels below
    11.25 / 22.5 / 30 degrees; nrmse / nmean_err / nmed_err on the vector difference.

Ground-truth normals are rotated to world space with the camera-to-world
rotation of each view, read from the transforms files of the scene (OpenGL
camera axes converted to OpenCV). All maps are resized (nearest neighbour) so
that the longer side is at most `--max_dim` pixels.

    python eval/render_geometry.py -m <model_dir> --geo_out <geo_root>/<scene>
    python eval/eval_geometry.py --geo_root <geo_root> --source_root <dataset_root> \
        --scenes <scene> --out <geometry_metrics.json>
"""

import argparse
import json
import os

import numpy as np
from PIL import Image

NORMAL_KEYS = ("mae", "nrmse", "nmean_err", "nmed_err", "n1125", "n2250", "n30")
DEPTH_KEYS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3",
              "abs_rel_aligned", "rmse_aligned")


def unit(v, eps=1e-8):
    """Normalize the last axis."""
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), eps, None)


def _find(d, name, ext):
    """Return the file of view `name` in folder `d` (also tries a 4-digit zero-padded index)."""
    for cand in (f"{name}{ext}",
                 f"{int(name):04d}{ext}" if name.lstrip('-').isdigit() else name):
        p = os.path.join(d, cand)
        if os.path.isfile(p):
            return p
    return None


def _stem(fp):
    """File name without folder and extension."""
    return os.path.splitext(os.path.basename(fp))[0]


def load_pose_map(source, scene):
    """Map view name -> camera-to-world rotation (3x3, OpenCV axes) from the transforms files."""
    pm = {}
    for fn in ("transforms_test.json", "transforms.json", "transforms_all.json",
               "transforms_train.json"):
        p = os.path.join(source, scene, fn)
        if not os.path.isfile(p):
            continue
        for fr in json.load(open(p)).get("frames", []):
            st = _stem(fr["file_path"])
            if st in pm:
                continue
            c2w = np.array(fr["transform_matrix"], dtype=np.float64)
            if c2w.shape == (3, 4):
                c2w = np.vstack([c2w, [0.0, 0.0, 0.0, 1.0]])
            c2w[:3, 1:3] *= -1                       # OpenGL -> OpenCV
            w2c = np.linalg.inv(c2w)
            R_c2w = np.transpose(w2c[:3, :3])
            pm[st] = R_c2w.astype(np.float32)
    return pm


_INTR = {}


def _ray_to_z(gg, source, scene):
    """Convert a depth map storing the distance along the ray into z-depth."""
    if scene not in _INTR:
        for fn in ("transforms_test.json", "transforms_train.json", "transforms.json"):
            p = os.path.join(source, scene, fn)
            if os.path.isfile(p):
                t = json.load(open(p)); _INTR[scene] = (t["fl_x"], t["fl_y"], t["cx"], t["cy"], t["w"], t["h"]); break
    fx, fy, cx, cy, W, H = _INTR[scene]
    h, w = gg.shape
    sx, sy = w / W, h / H
    u, v = np.meshgrid((np.arange(w) + 0.5) / sx, (np.arange(h) + 0.5) / sy)
    rn = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)
    return (gg / rn).astype(np.float32)


def _dn(hw, max_dim):
    """Target (h, w) with the longer side capped at `max_dim`."""
    h, w = hw
    s = max_dim / max(h, w)
    return (max(1, int(round(h * s))), max(1, int(round(w * s)))) if s < 1 else hw


def load_view(geo_dir, source, scene, name, max_dim, R_c2w, replica=False, gt_depth_ray=False):
    """Load one view, resized: (pred normal HxWx3, pred depth, alpha, gt normal or None, gt depth or None)."""
    npz = os.path.join(geo_dir, f"{name}.npz")
    if not os.path.isfile(npz):
        return None
    d = np.load(npz)
    pn = d["normal"].transpose(1, 2, 0)  # HxWx3 world
    pd, pa = d["depth"], d["alpha"]
    H, W = pd.shape
    th, tw = _dn((H, W), max_dim)
    if (th, tw) != (H, W):
        pn = np.asarray(Image.fromarray(((unit(pn) + 1) * 127.5).astype(np.uint8)).resize((tw, th), Image.NEAREST)).astype(np.float32) / 127.5 - 1
        pd = np.asarray(Image.fromarray(pd).resize((tw, th), Image.NEAREST))
        pa = np.asarray(Image.fromarray(pa).resize((tw, th), Image.NEAREST))
    gn = gd = None
    gnp = _find(os.path.join(source, scene, "normal"), name, ".png")
    if gnp and R_c2w is not None:
        g = Image.open(gnp).convert("RGB").resize((tw, th), Image.NEAREST)
        n_cam = np.asarray(g).astype(np.float32) / 255.0 * 2.0 - 1.0  # OpenCV cam
        n_cam = unit(n_cam)
        gn = unit(n_cam @ R_c2w.T)                                    # -> world
    if replica:
        # Replica layout: z-depth in results/depth<idx>.png (16-bit, 6553.5 units per metre), no normals.
        idx = "".join(ch for ch in name if ch.isdigit())
        gp = os.path.join(source, scene, "results", f"depth{idx}.png")
        if os.path.isfile(gp):
            gg = np.asarray(Image.open(gp)).astype(np.float32) / 6553.5
            gd = np.asarray(Image.fromarray(gg).resize((tw, th), Image.NEAREST))
        return pn, pd, pa, None, gd
    gdp = _find(os.path.join(source, scene, "gt_depth"), name, ".npy")
    if gdp:
        gg = np.load(gdp).astype(np.float32)
        if gt_depth_ray:
            gg = _ray_to_z(gg, source, scene)
        gd = np.asarray(Image.fromarray(gg).resize((tw, th), Image.NEAREST))
    return pn, pd, pa, gn, gd


def normal_metrics_view(pn, pa, gn):
    """Normal metrics of one view, in world space."""
    valid = (pa > 0.5) & (np.linalg.norm(gn, axis=-1) > 0.5)
    if valid.sum() < 50:
        return None
    pnu, gnu = unit(pn), unit(gn)
    dot = np.clip((pnu * gnu).sum(-1), -1.0, 1.0)
    ae = np.degrees(np.arccos(dot))[valid]
    diff = np.abs(gnu - pnu)[valid]
    return {
        "mae": float(ae.mean()),
        "nrmse": float(np.sqrt((diff ** 2).mean())),
        "nmean_err": float(diff.mean()),
        "nmed_err": float(np.median(diff)),
        "n1125": float((ae < 11.25).mean() * 100.0),
        "n2250": float((ae < 22.5).mean() * 100.0),
        "n30": float((ae < 30.0).mean() * 100.0),
    }


def depth_metrics_view(pd, pa, gd, tol=0.1):
    """Depth metrics of one view: unaligned on gt > tol, plus scale-and-shift aligned."""
    mask = (gd > tol) & (pa > 0.5) & (pd > 1e-6)
    if mask.sum() < 50:
        return None
    p = pd[mask].astype(np.float64)
    g = gd[mask].astype(np.float64)
    thr = np.maximum(g / p, p / g)
    out = {
        "abs_rel": float((np.abs(g - p) / g).mean()),
        "sq_rel": float(((g - p) ** 2 / g).mean()),
        "rmse": float(np.sqrt(((g - p) ** 2).mean())),
        "rmse_log": float(np.sqrt((np.log(g) - np.log(p)) ** 2).mean()),
        "a1": float((thr < 1.25).mean() * 100.0),
        "a2": float((thr < 1.25 ** 2).mean() * 100.0),
        "a3": float((thr < 1.25 ** 3).mean() * 100.0),
    }
    # secondary: per-image least-squares scale+shift alignment
    s, t = np.linalg.lstsq(np.stack([p, np.ones_like(p)], 1), g, rcond=None)[0]
    pa_ = np.clip(s * p + t, 1e-6, None)
    out["abs_rel_aligned"] = float((np.abs(g - pa_) / g).mean())
    out["rmse_aligned"] = float(np.sqrt(((g - pa_) ** 2).mean()))
    return out


def eval_scene(geo_root, source, scene, max_dim, replica=False, gt_depth_ray=False):
    """Average the per-view normal and depth metrics of one scene."""
    pose_map = load_pose_map(source, scene)
    sd = os.path.join(geo_root, scene)
    if not os.path.isdir(sd):
        raise FileNotFoundError(f"no geometry dump in {sd}")
    names = sorted(f[:-4] for f in os.listdir(sd) if f.endswith(".npz"))
    acc = {k: [] for k in NORMAL_KEYS + DEPTH_KEYS}
    for n in names:
        R = pose_map.get(n)
        if R is None and n.isdigit():
            R = pose_map.get(str(int(n)))
        v = load_view(sd, source, scene, n, max_dim, R, replica, gt_depth_ray)
        if v is None:
            continue
        pn, pd, pa, gn, gd = v
        if gn is not None:
            nm = normal_metrics_view(pn, pa, gn)
            if nm:
                for k in NORMAL_KEYS:
                    acc[k].append(nm[k])
        if gd is not None:
            dm = depth_metrics_view(pd, pa, gd)
            if dm:
                for k in DEPTH_KEYS:
                    acc[k].append(dm[k])
    res = {k: float(np.mean(acc[k])) if acc[k] else None for k in NORMAL_KEYS + DEPTH_KEYS}
    res["n_views"] = len(names)
    return res


def main():
    p = argparse.ArgumentParser(description="Depth and normal metrics of the geometry dumped by render_geometry.py.")
    p.add_argument("--geo_root", required=True,
                   help="folder holding one sub-folder of .npz dumps per scene (<geo_root>/<scene>/*.npz)")
    p.add_argument("--source_root", required=True,
                   help="dataset root holding one folder per scene with the transforms files and the ground truth")
    p.add_argument("--scenes", default=None,
                   help="comma-separated scene names (default: every sub-folder of --geo_root)")
    p.add_argument("--max_dim", type=int, default=384,
                   help="evaluate at a resolution whose longer side is at most this many pixels")
    p.add_argument("--out", required=True, help="output JSON with per-scene metrics and their mean")
    p.add_argument("--replica", action="store_true",
                   help="Replica layout: ground-truth depth from results/depth<idx>.png (/ 6553.5); depth metrics only")
    p.add_argument("--gt_depth_ray", action="store_true",
                   help="ground-truth depth is the distance along the ray (FIPT gt_depth); convert it to z-depth")
    args = p.parse_args()
    if args.scenes:
        scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    else:
        scenes = sorted(d for d in os.listdir(args.geo_root) if os.path.isdir(os.path.join(args.geo_root, d)))
    results = {}
    for sc in scenes:
        results[sc] = eval_scene(args.geo_root, args.source_root, sc, args.max_dim, args.replica, args.gt_depth_ray)
        print(f"{sc}: {results[sc]}", flush=True)

    def agg(k):
        vs = [results[s][k] for s in scenes if isinstance(results[s].get(k), float)]
        return sum(vs) / len(vs) if vs else None
    results["MEAN"] = {k: agg(k) for k in NORMAL_KEYS + DEPTH_KEYS}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("MEAN:", json.dumps(results["MEAN"], indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
