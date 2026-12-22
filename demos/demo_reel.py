"""Headless demo videos: a relight sweep and an inverse-rendering component montage.

`relight` cycles the colour of every recovered emitter through the hue wheel at its
original intensity; `montage` cross-fades through the final render, albedo, roughness,
metallic, normals, direct light and visibility. Needs a CUDA GPU and ffmpeg on the PATH.

    python demos/demo_reel.py -m <model_dir> --view_index 0 --reels relight,montage

Videos are written to `<model_dir>/demo_reels/` (override with `--out_dir`).
"""

import argparse
import colorsys
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.dirname(_HERE), _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from interactive_demo import (  # noqa: E402
    InteractiveEditor, build_camera, _res_for,
    set_lobe, active_lobe_indices, lobe_color_intensity, append_lobe,
)


def frames_to_mp4(frame_dir, out_path, fps):
    """Encode the `%05d.png` frames of `frame_dir` into an H.264 MP4."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(frame_dir, "%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
        print(f"  -> wrote {out_path}")
        return True
    except FileNotFoundError:
        print("  -> ffmpeg not found; leaving PNG frames in", frame_dir)
        return False
    except subprocess.CalledProcessError:
        print("  -> ffmpeg failed; PNG frames left in", frame_dir)
        return False


def _write_png(arr_hwc_uint8, path):
    """Save an (H, W, 3) uint8 image."""
    import imageio
    imageio.imwrite(path, arr_hwc_uint8)


def comp_to_uint8(t, is_normal=False):
    """Convert a (C, H, W) buffer to a displayable (H, W, 3) uint8 image."""
    x = t.detach().float()
    if is_normal:
        x = (x + 1.0) / 2.0
    x = x.clamp(0.0, 1.0)
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    return (x * 255.0).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()


def _label_font(height):
    """TrueType font scaled to the frame height, or PIL's default font."""
    from PIL import ImageFont
    size = max(14, height // 26)
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_label(arr_hwc_uint8, text):
    """Overlay `text` on a dark box at the bottom left; returns the input when PIL is missing."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return arr_hwc_uint8
    im = Image.fromarray(arr_hwc_uint8).convert("RGB")
    draw = ImageDraw.Draw(im, "RGBA")
    H = im.height
    font = _label_font(H)
    pad = max(6, H // 90)
    try:
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        tw, th = r - l, b - t
    except Exception:
        tw, th = draw.textsize(text, font=font)
    x0, y0 = pad * 2, H - th - pad * 3
    draw.rectangle([x0 - pad, y0 - pad, x0 + tw + pad, y0 + th + pad],
                   fill=(0, 0, 0, 150))
    draw.text((x0, y0), text, fill=(255, 255, 255, 255), font=font)
    return np.asarray(im)[:, :, :3].copy()


@torch.no_grad()
def render_full(editor, cam, denoise_render=True):
    """Full render of `cam`; returns the `render_ir` dict with an optionally denoised "render"."""
    from gaussian_renderer import render_ir
    pkg = render_ir(cam, editor.gaussians, editor.pipe, editor.background,
                    editor.scene_scale, training=False, relight=False,
                    light_indices=None)
    if denoise_render:
        try:
            pkg["render"] = editor._denoise(pkg["render"].clamp(0.0, 1.0)).clamp(0.0, 1.0)
        except Exception as exc:
            print("  denoise skipped:", exc)
    return pkg


def reel_relight_sweep(editor, out_path, W, H, n_frames, fps, saturation, spread):
    """Render one hue cycle of all active emitters to an MP4, then restore the lights."""
    env = editor.env
    active = active_lobe_indices(env)
    if not active:
        # No active emitter: animate one new light in front of the view.
        active = [append_lobe(env, position=editor.front_of_view(),
                              rgb255=(255, 255, 255), intensity=6.0, scale=0.4)]
    base_int = {i: lobe_color_intensity(env, i)[1] for i in active}

    snapshot = env.capture()
    cam = build_camera(editor.fixed_c2w, W, H, editor.fixed_fovy)

    print(f"[reel] relight sweep: {n_frames} frames over {len(active)} light(s) -> {out_path}")
    with tempfile.TemporaryDirectory() as tmp:
        for t in range(n_frames):
            for k, i in enumerate(active):
                hue = (t / n_frames + spread * k / max(1, len(active))) % 1.0
                r, g, b = colorsys.hsv_to_rgb(hue, saturation, 1.0)
                set_lobe(env, i, rgb255=(round(r * 255), round(g * 255), round(b * 255)),
                         intensity=base_int[i])
            env.update_pdf()
            pkg = render_full(editor, cam, denoise_render=True)
            img = comp_to_uint8(pkg["render"])
            _write_png(img, os.path.join(tmp, f"{t:05d}.png"))
            if (t + 1) % 20 == 0 or t == n_frames - 1:
                print(f"    frame {t + 1}/{n_frames}")
        frames_to_mp4(tmp, out_path, fps)

    env.restore(snapshot)
    env.update_pdf()


# (label, render_ir key, is_normal)
MONTAGE_COMPONENTS = [
    ("Final render", "render", False),
    ("Albedo", "base_color", False),
    ("Roughness", "roughness", False),
    ("Metallic", "metallic", False),
    ("Normal", "rend_normal", True),
    ("Direct light", "light_direct", False),
    ("Shadows / visibility", "visibility", False),
]


def reel_component_montage(editor, out_path, W, H, hold_s, fade_s, fps):
    """Render the view once and encode a looping, labelled cross-fade through its buffers."""
    cam = build_camera(editor.fixed_c2w, W, H, editor.fixed_fovy)
    print(f"[reel] component montage: single quality render -> {out_path}")
    pkg = render_full(editor, cam, denoise_render=True)

    comps = [(label, comp_to_uint8(pkg[key], is_normal))
             for (label, key, is_normal) in MONTAGE_COMPONENTS if key in pkg]

    hold_n = max(1, round(hold_s * fps))
    fade_n = max(1, round(fade_s * fps))
    frame_idx = 0
    with tempfile.TemporaryDirectory() as tmp:
        for j, (label, img) in enumerate(comps):
            labelled = draw_label(img, label)
            for _ in range(hold_n):
                _write_png(labelled, os.path.join(tmp, f"{frame_idx:05d}.png"))
                frame_idx += 1
            nxt_label, nxt_img = comps[(j + 1) % len(comps)]
            a = img.astype(np.float32)
            b = nxt_img.astype(np.float32)
            for f in range(fade_n):
                w = (f + 1) / (fade_n + 1)
                blended = ((1.0 - w) * a + w * b).round().astype(np.uint8)
                _write_png(draw_label(blended, label if w < 0.5 else nxt_label),
                           os.path.join(tmp, f"{frame_idx:05d}.png"))
                frame_idx += 1
        print(f"    {frame_idx} frames")
        frames_to_mp4(tmp, out_path, fps)


def main():
    from arguments import ModelParams, PipelineParams, get_combined_args
    from utils.general_utils import safe_state
    import mitsuba

    parser = argparse.ArgumentParser(description="Headless relight-sweep and component-montage videos.")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int,
                        help="Training iteration to load (-1 = latest).")
    parser.add_argument("--view_index", default=0, type=int,
                        help="Training camera to render from.")
    parser.add_argument("--reels", default="relight,montage", type=str,
                        help="Comma-separated reels to render: relight, montage.")
    parser.add_argument("--res", default=1080, type=int,
                        help="Longest image side (px).")
    parser.add_argument("--fps", default=30, type=int, help="Frame rate of the videos.")
    parser.add_argument("--sweep_frames", default=120, type=int,
                        help="Frames in the relight sweep (one full hue loop).")
    parser.add_argument("--sweep_saturation", default=0.9, type=float,
                        help="Colour saturation of the relight sweep.")
    parser.add_argument("--sweep_spread", default=1.0, type=float,
                        help="0 = all lights share a hue; 1 = spread around the wheel.")
    parser.add_argument("--montage_hold", default=1.2, type=float,
                        help="Seconds each component is held.")
    parser.add_argument("--montage_fade", default=0.5, type=float,
                        help="Seconds of cross-fade between components.")
    parser.add_argument("--out_dir", default="", type=str,
                        help="Output folder (default <model_dir>/demo_reels).")
    parser.add_argument("--quiet", action="store_true",
                        help="Accepted for consistency with the other scripts; no effect.")
    args = get_combined_args(parser)

    safe_state(args.quiet)
    mitsuba.set_variant("cuda_ad_rgb")

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    bg = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg, dtype=torch.float32, device="cuda")

    editor = InteractiveEditor(dataset, pipe, args.iteration, background,
                               view_index=args.view_index, quality_res=args.res)

    out_dir = args.out_dir or os.path.join(dataset.model_path, "demo_reels")
    os.makedirs(out_dir, exist_ok=True)
    W, H = _res_for(args.res, editor.fixed_aspect)
    tag = f"view{args.view_index}"
    reels = [r.strip() for r in args.reels.split(",") if r.strip()]

    # The montage runs first, on the unedited lights.
    if "montage" in reels:
        reel_component_montage(
            editor, os.path.join(out_dir, f"montage_{tag}.mp4"),
            W, H, args.montage_hold, args.montage_fade, args.fps)
    if "relight" in reels:
        reel_relight_sweep(
            editor, os.path.join(out_dir, f"relight_sweep_{tag}.mp4"),
            W, H, args.sweep_frames, args.fps, args.sweep_saturation, args.sweep_spread)

    print(f"\n[reel] done. MP4s in {out_dir}")


if __name__ == "__main__":
    main()
