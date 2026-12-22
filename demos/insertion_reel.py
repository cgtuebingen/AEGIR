"""Headless virtual object insertion: stills (and optional orbit videos) of objects lit by the recovered emitters.

Each object is the synthetic sphere or a Gaussian object checkpoint (AEGIR or
IRGS / Ref-Gaussian layout), optionally named with `label=path`. Needs a CUDA GPU.

    python demos/insertion_reel.py -m <model_dir> --views 0,30 \
        --objects sphere,toy=<object.pth> --materials asis,mirror --size 0.4 --on_floor

Images are written to `<model_dir>/insertion_demos/` (override with `--out_dir`).
"""

import argparse
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.dirname(_HERE), _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import mitsuba  # noqa: E402

from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from utils.general_utils import safe_state  # noqa: E402

from demo_reel import _write_png, draw_label, frames_to_mp4, render_full  # noqa: E402
from interactive_demo import InteractiveEditor, _res_for, build_camera  # noqa: E402
from objects import SPHERE_ALIASES, is_sphere, load_object, place_object  # noqa: E402

# Raw (pre-activation) values; metallic and roughness are sigmoids,
# base colour is sigmoid(x) * 0.77 + 0.03. The sphere "asis" equals "glossy".
MATERIAL_PRESETS = {
    "asis":    None,
    "glossy":  dict(metallic=-5.0, roughness=-1.0, base_color=5.0),
    "mirror":  dict(metallic=6.0, roughness=-6.0, base_color=6.0),
    "diffuse": dict(metallic=-6.0, roughness=6.0, base_color=5.0),
}

# The floor is the fullest of FLOOR_BINS slabs spanning the lowest
# FLOOR_SEARCH_FRAC of the scene height.
FLOOR_SEARCH_FRAC = 0.25
FLOOR_BINS = 25


def apply_material_preset(obj, preset_name):
    """Return the object with a constant metallic / roughness / base colour, or unchanged for "asis"."""
    preset = MATERIAL_PRESETS.get(preset_name)
    if preset is None:
        return obj
    n = obj["xyz"].shape[0]
    dev, dt = obj["xyz"].device, torch.float32
    out = dict(obj)
    out["metallic"] = torch.full((n, 1), preset["metallic"], dtype=dt, device=dev)
    out["roughness"] = torch.full((n, 1), preset["roughness"], dtype=dt, device=dev)
    out["base_color"] = torch.full((n, 3), preset["base_color"], dtype=dt, device=dev)
    return out


def parse_objects(text):
    """Split `--objects` into an ordered {label: spec} dict."""
    specs = {}
    for entry in (e.strip() for e in text.split(",")):
        if not entry:
            continue
        if "=" in entry:
            label, spec = (p.strip() for p in entry.split("=", 1))
        elif is_sphere(entry):
            label, spec = entry, entry
        else:
            label, spec = os.path.splitext(os.path.basename(entry))[0], entry
        if not is_sphere(spec) and not os.path.isfile(spec):
            raise SystemExit("unknown object %r: use %s or a path to an object checkpoint"
                             % (spec, "/".join(SPHERE_ALIASES)))
        if label in specs:
            raise SystemExit("duplicate object label %r: name the entries with label=path" % label)
        specs[label] = spec
    return specs


def view_right(editor):
    """Unit vector pointing to the right of the fixed view."""
    right = np.cross(np.asarray(editor.fixed_fwd, dtype=np.float64),
                     np.asarray(editor.fixed_up, dtype=np.float64))
    nrm = np.linalg.norm(right)
    return right / nrm if nrm > 1e-8 else np.array([1.0, 0.0, 0.0])


def placement(editor, dist_frac, lateral, vertical):
    """World point in front of the fixed view, offset in the camera frame."""
    base = np.asarray(editor.front_of_view(dist_frac), dtype=np.float64)
    up = np.asarray(editor.fixed_up, dtype=np.float64)
    s = float(editor.scene_scale)
    return tuple(base + view_right(editor) * lateral * s + up * vertical * s)


def scene_up_axis(editor):
    """World axis (signed unit vector) closest to the up vector of the fixed view."""
    up = np.asarray(editor.fixed_up, dtype=np.float64)
    axis = np.zeros(3)
    i = int(np.argmax(np.abs(up)))
    axis[i] = 1.0 if up[i] >= 0.0 else -1.0
    return axis


def floor_height(editor, up):
    """Height along `up` of the densest slab of scene Gaussians near the bottom of the scene."""
    xyz = editor._scene_tensors["xyz"].detach().cpu().numpy().astype(np.float64)
    h = xyz @ up
    lo, hi = np.quantile(h, [0.01, 0.99])
    counts, edges = np.histogram(h, bins=FLOOR_BINS, range=(lo, lo + FLOOR_SEARCH_FRAC * (hi - lo)))
    k = int(np.argmax(counts))
    return 0.5 * (edges[k] + edges[k + 1])


def drop_on_floor(obj, point, up, floor):
    """Translation under `point` that rests the object base (lowest 0.5% along `up`) on the floor."""
    base = np.quantile(obj["xyz"].detach().cpu().numpy().astype(np.float64) @ up, 0.005)
    point = np.asarray(point, dtype=np.float64)
    return tuple(point + up * (floor - base - point @ up))


def insert_object(editor, obj, args, sphere, up, floor, lateral):
    """Size, orient and place one object, then add it to the scene; the sphere is never rotated."""
    obj = place_object(
        obj, size=args.size if args.size > 0.0 else None,
        scale=1.0 if args.size > 0.0 else args.scale,
        up=args.up, yaw_deg=0.0 if sphere else args.yaw,
        upright=not (sphere or args.no_upright), scene_up=up)
    translation = placement(editor, args.dist_frac, lateral, args.vertical)
    if floor is not None:
        translation = drop_on_floor(obj, translation, up, floor)
    editor.add_object(obj, translation=translation)


def clear_objects(editor):
    """Remove all inserted objects and restore the scene geometry."""
    editor.objects = []
    editor.mark_geom_dirty()
    editor.rebuild_geometry(refresh_bvh=True)


def render_labeled(editor, cam, label, out_path, denoise, no_label=False):
    """Render the view, optionally burn in `label`, save a PNG and return the uint8 image."""
    pkg = render_full(editor, cam, denoise_render=denoise)
    img = pkg["render"].clamp(0.0, 1.0).detach().cpu().numpy()
    img = (np.transpose(img, (1, 2, 0)) * 255.0).astype(np.uint8)
    if not no_label:
        img = draw_label(img, label)
    _write_png(img, out_path)
    return img


def contact_sheet(images, out_path, cols=None):
    """Tile equal-sized RGB frames into one image."""
    if not images:
        return
    n = len(images)
    cols = cols or min(n, 4)
    rows = (n + cols - 1) // cols
    h, w, _ = images[0].shape
    sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        if im.shape != (h, w, 3):
            continue
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
    _write_png(sheet, out_path)


def orbit_object(editor, cam, obj_index, frames, radius_frac, out_dir,
                 tag, denoise, fps, floor_up=None):
    """Move an inserted object on an ellipse around its position and encode an MP4.

    With `floor_up` the ellipse is flattened onto the plane perpendicular to that axis.
    """
    frame_dir = os.path.join(out_dir, f"_frames_{tag}")
    os.makedirs(frame_dir, exist_ok=True)
    obj = editor.objects[obj_index]
    base_t = np.asarray(obj["translation"], dtype=np.float64)
    fwd = np.asarray(editor.fixed_fwd, dtype=np.float64)
    right = view_right(editor)
    if floor_up is not None:
        fwd = fwd - floor_up * (fwd @ floor_up)
        right = right - floor_up * (right @ floor_up)
    r = radius_frac * float(editor.scene_scale)
    for i in range(frames):
        th = 2.0 * np.pi * i / float(frames)
        obj["translation"] = tuple(base_t + right * (r * np.cos(th))
                                   + fwd * (r * np.sin(th)) * 0.5)
        editor.mark_geom_dirty()
        editor.rebuild_geometry(refresh_bvh=True)
        render_labeled(editor, cam, "",
                       os.path.join(frame_dir, "%05d.png" % i), denoise,
                       no_label=True)
    obj["translation"] = tuple(base_t)
    editor.mark_geom_dirty()
    editor.rebuild_geometry(refresh_bvh=True)
    frames_to_mp4(frame_dir, os.path.join(out_dir, f"orbit_{tag}.mp4"), fps)


def main():
    parser = argparse.ArgumentParser(
        description="Headless virtual object insertion stills and orbit videos.")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int,
                        help="Training iteration to load (-1 = latest).")
    parser.add_argument("--views", default="0", type=str,
                        help="Comma-separated training-camera indices.")
    parser.add_argument("--objects", default="sphere", type=str,
                        help="Comma-separated objects: sphere (aliases mirror_ball, chrome_ball, "
                             "ball) or a path to an object checkpoint, optionally as label=path.")
    parser.add_argument("--materials", default="asis", type=str,
                        help="Comma-separated presets applied to each object: "
                             + "/".join(sorted(MATERIAL_PRESETS)) + ".")
    parser.add_argument("--scale", default=0.5, type=float,
                        help="Object scale multiplier (ignored when --size is set).")
    parser.add_argument("--size", default=0.0, type=float,
                        help="Longest object extent in scene units (0 = keep the object's own size).")
    parser.add_argument("--up", default="z", type=str,
                        help="Up axis of checkpoint objects: x, y, z, -x, -y or -z.")
    parser.add_argument("--yaw", default=0.0, type=float,
                        help="Rotation of checkpoint objects about the up axis, in degrees.")
    parser.add_argument("--no_upright", action="store_true",
                        help="Do not turn the object's up axis onto the scene's up axis.")
    parser.add_argument("--min_opacity", default=0.2, type=float,
                        help="Opacity threshold of the floater filter for checkpoint objects "
                             "(negative = keep every Gaussian).")
    parser.add_argument("--dist_frac", default=0.35, type=float,
                        help="Distance in front of the view, as a fraction of the scene scale.")
    parser.add_argument("--lateral", default=0.0, type=float,
                        help="Offset to the right of the view axis, as a fraction of the scene scale.")
    parser.add_argument("--vertical", default=0.0, type=float,
                        help="Offset along the view's up vector, as a fraction of the scene scale.")
    parser.add_argument("--on_floor", action="store_true",
                        help="Drop the object onto the scene floor below the placement point.")
    parser.add_argument("--ball_radius", default=0.6, type=float,
                        help="Sphere radius before scaling.")
    parser.add_argument("--ball_points", default=30000, type=int,
                        help="Number of Gaussians on the sphere.")
    parser.add_argument("--res", default=1080, type=int,
                        help="Longest image side (px).")
    parser.add_argument("--no_denoise", action="store_true",
                        help="Skip the OptiX denoiser.")
    parser.add_argument("--no_label", action="store_true",
                        help="Do not burn labels into the images.")
    parser.add_argument("--together", action="store_true",
                        help="Also render all objects inserted side by side (first material).")
    parser.add_argument("--orbit_frames", default=0, type=int,
                        help="When > 0, also encode an orbit MP4 of that many frames per object.")
    parser.add_argument("--fps", default=30, type=int, help="Frame rate of the orbit videos.")
    parser.add_argument("--out_dir", default="", type=str,
                        help="Output folder (default <model_dir>/insertion_demos).")
    parser.add_argument("--quiet", action="store_true",
                        help="Accepted for consistency with the other scripts; no effect.")
    args = get_combined_args(parser)

    safe_state(args.quiet)
    mitsuba.set_variant("cuda_ad_rgb")

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    bg = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg, dtype=torch.float32, device="cuda")

    views = [int(v) for v in args.views.split(",") if v.strip() != ""]
    mats = [m.strip() for m in args.materials.split(",") if m.strip()]
    for m in mats:
        if m not in MATERIAL_PRESETS:
            raise SystemExit("unknown material preset %r (known: %s)"
                             % (m, ", ".join(sorted(MATERIAL_PRESETS))))

    out_dir = (args.out_dir
               or os.path.join(dataset.model_path, "insertion_demos"))
    os.makedirs(out_dir, exist_ok=True)
    scene_tag = (os.path.basename(os.path.normpath(dataset.model_path))
                 or "scene")

    # Objects are loaded before any scene so a bad entry fails early.
    specs = parse_objects(args.objects)
    min_opacity = args.min_opacity if args.min_opacity >= 0.0 else None
    loaded = {name: load_object(spec, radius=args.ball_radius, num_points=args.ball_points,
                                min_opacity=min_opacity)
              for name, spec in specs.items()}
    obj_names = list(specs)

    sheet = []
    for vi in views:
        editor = InteractiveEditor(dataset, pipe, args.iteration, background,
                                   view_index=vi, quality_res=args.res)
        W, H = _res_for(args.res, editor.fixed_aspect)
        cam = build_camera(editor.fixed_c2w, W, H, editor.fixed_fovy)
        denoise = not args.no_denoise
        tag = f"{scene_tag}_view{vi}"
        up = scene_up_axis(editor)
        floor = floor_height(editor, up) if args.on_floor else None

        def insert(name, mat, lateral):
            insert_object(editor, apply_material_preset(loaded[name], mat), args,
                          is_sphere(specs[name]), up, floor, lateral)

        clear_objects(editor)
        sheet.append(render_labeled(editor, cam, "no insertion",
                                    os.path.join(out_dir, f"clean_{tag}.png"),
                                    denoise, args.no_label))

        for name in obj_names:
            for mat in mats:
                clear_objects(editor)
                insert(name, mat, args.lateral)
                editor.rebuild_geometry(refresh_bvh=True)
                label = name if mat == "asis" else f"{name} [{mat}]"
                stem = f"{name}_{mat}_{tag}"
                print(f"[insertion] {stem}")
                sheet.append(render_labeled(
                    editor, cam, label,
                    os.path.join(out_dir, f"{stem}.png"), denoise,
                    args.no_label))
                if args.orbit_frames > 0:
                    orbit_object(editor, cam, 0, args.orbit_frames,
                                 radius_frac=0.12, out_dir=out_dir, tag=stem,
                                 denoise=denoise, fps=args.fps,
                                 floor_up=up if args.on_floor else None)

        if args.together and len(obj_names) > 1:
            clear_objects(editor)
            n_obj = len(obj_names)
            for k, name in enumerate(obj_names):
                insert(name, mats[0], args.lateral + (k - 0.5 * (n_obj - 1)) * 0.18)
            editor.rebuild_geometry(refresh_bvh=True)
            sheet.append(render_labeled(
                editor, cam, "all objects",
                os.path.join(out_dir, f"together_{tag}.png"), denoise,
                args.no_label))

        clear_objects(editor)
        editor = None
        torch.cuda.empty_cache()

    contact_sheet(sheet, os.path.join(out_dir, f"sheet_{scene_tag}.png"))
    print(f"\n[insertion] done. {len(sheet)} frames in {out_dir}")


if __name__ == "__main__":
    main()
