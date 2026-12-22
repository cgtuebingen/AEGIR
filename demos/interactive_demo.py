"""Interactive light-editing and object-insertion viewer (viser).

Renders one fixed training view and re-renders it while the recovered emitters are
recoloured, resized, switched, moved or added, and while Gaussian objects are inserted
and dragged around. Needs a CUDA GPU and `pip install viser`.

    python demos/interactive_demo.py -m <model_dir> --view_index 0 --port 8080

From another machine: `ssh -L 8080:localhost:8080 <host>`, then open http://localhost:8080.
The server listens on 127.0.0.1 only; pass `--host 0.0.0.0` to reach it without the tunnel.
"""

import argparse
import os
import signal
import sys
import threading
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.dirname(_HERE), _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from objects import GAUSSIAN_KEYS, load_object, transform_gaussians  # noqa: E402

# Only the gizmos of the active mode exist, so a drag cannot grab the other kind.
MODE_LIGHT = "Edit lights"
MODE_OBJECT = "Edit object"

# Drafts (while editing) use the direct-light fast preview of `render_ir`;
# the settled frame and exports use the full renderer.
DRAFT_MAX_DIM = 720          # longest image side of a draft
QUALITY_MAX_DIM = 1080       # longest image side of the settled render
DRAFT_LIGHT_SAMPLES = 8      # emitter samples per pixel in a draft
IDLE_QUALITY_DELAY = 0.35    # seconds without edits before the quality pass

INTENSITY_MAX = 30.0
SIZE_MAX = 3.0

# An emitter is switched off by setting its log-emission to this sentinel.
DISABLED_LOG = -20.0
DISABLED_THRESHOLD = -19.0


def lobe_enabled(env, i):
    """True when emitter `i` is switched on."""
    return env.lobe_emission_params.data[i, 0].item() > DISABLED_THRESHOLD


def active_lobe_indices(env):
    """Indices of the emitters that are switched on."""
    return [i for i in range(env.num_lobes) if lobe_enabled(env, i)]


def lobe_position(env, i):
    """World position of emitter `i`."""
    return env.lobe_pos.data[i].detach().cpu().numpy().astype(np.float64)


def lobe_color_intensity(env, i):
    """Return the (0..255 RGB tuple, intensity) of emitter `i`."""
    emission = torch.exp(env.lobe_emission_params.data[i]).detach().cpu().numpy()
    intensity = float(max(emission.max(), 1e-6))
    rgb01 = np.clip(emission / intensity, 0.0, 1.0)
    rgb255 = tuple(int(round(c * 255)) for c in rgb01)
    return rgb255, intensity


def lobe_scale_uniform(env, i):
    """Mean extent of emitter `i`."""
    scales = torch.exp(env.lobe_scale_params.data[i]).detach().cpu().numpy()
    return float(scales.mean())


@torch.no_grad()
def set_lobe(env, i, position=None, rgb255=None, intensity=None,
             scale=None, enabled=None):
    """Edit emitter `i` in place; call `env.update_pdf()` afterwards."""
    dev = env.device
    if position is not None:
        env.lobe_pos.data[i] = torch.tensor(position, dtype=torch.float32, device=dev)
    if enabled is False:
        env.lobe_emission_params.data[i] = torch.full((3,), DISABLED_LOG, device=dev)
    elif rgb255 is not None or intensity is not None:
        # An unspecified colour or intensity keeps its current value.
        cur_rgb255, cur_int = lobe_color_intensity(env, i)
        rgb255 = cur_rgb255 if rgb255 is None else rgb255
        intensity = cur_int if intensity is None else intensity
        rgb01 = np.asarray(rgb255, dtype=np.float64) / 255.0
        emission = np.clip(rgb01 * float(intensity), 1e-6, None)
        env.lobe_emission_params.data[i] = torch.log(
            torch.tensor(emission, dtype=torch.float32, device=dev) + 1e-6)
    if scale is not None:
        # Rescale to the requested mean extent, keeping the shape of the ellipsoid.
        cur = torch.exp(env.lobe_scale_params.data[i])
        env.lobe_scale_params.data[i] = torch.log(cur * (float(scale) / cur.mean().clamp_min(1e-6)) + 1e-6)


@torch.no_grad()
def disable_all_lobes(env):
    """Switch every emitter off."""
    env.lobe_emission_params.data[:] = DISABLED_LOG
    env.update_pdf()


@torch.no_grad()
def append_lobe(env, position, rgb255=(255, 240, 220), intensity=3.0, scale=0.4):
    """Add one isotropic emitter and return its index."""
    from torch import nn
    dev = env.device
    n = env.num_lobes

    rgb01 = np.asarray(rgb255, dtype=np.float64) / 255.0
    emission = np.clip(rgb01 * float(intensity), 1e-6, None)

    def grow(param, row):
        row = row.to(dev).view(1, -1)
        return nn.Parameter(torch.cat([param.data, row], dim=0), requires_grad=param.requires_grad)

    env.lobe_pos = grow(env.lobe_pos, torch.tensor(position, dtype=torch.float32))
    env.lobe_rot_params = grow(env.lobe_rot_params, torch.tensor([0.0, 1.0, 0.0, 0.0]))
    env.lobe_emission_params = grow(env.lobe_emission_params,
                                    torch.log(torch.tensor(emission, dtype=torch.float32) + 1e-6))
    env.lobe_scale_params = grow(env.lobe_scale_params,
                                 torch.log(torch.tensor([scale, scale, scale], dtype=torch.float32) + 1e-6))
    env.lobe_sigma_u_params = grow(env.lobe_sigma_u_params, torch.tensor([6.0]))
    env.lobe_sigma_v_params = grow(env.lobe_sigma_v_params, torch.tensor([6.0]))
    env.lobe_sigma_w_params = grow(env.lobe_sigma_w_params, torch.tensor([6.0]))
    env.lobe_rho_params = grow(env.lobe_rho_params, torch.tensor([env._rho_max_pre]))

    pos_row = torch.tensor(position, dtype=torch.float32, device=dev).view(1, 3)
    env.lobe_init_pos = torch.cat([env.lobe_init_pos.to(dev), pos_row], dim=0)
    env.lobe_mask_init = torch.cat(
        [env.lobe_mask_init.to(dev), torch.zeros(1, dtype=torch.bool, device=dev)], dim=0)

    env.num_lobes = n + 1
    env.update_pdf()
    return n


def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def build_camera(c2w, width, height, fovy):
    """Build a `Camera` at a camera-to-world pose, resolution and vertical field of view."""
    from scene.cameras import Camera
    from utils.graphics_utils import focal2fov, fov2focal

    w2c = np.linalg.inv(c2w)
    R = np.transpose(w2c[:3, :3])   # `Camera` stores the transposed rotation
    T = w2c[:3, 3]
    fovx = focal2fov(fov2focal(fovy, height), width)
    return Camera(colmap_id=0, R=R, T=T, FoVx=fovx, FoVy=fovy,
                  image=torch.zeros(3, height, width), gt_alpha_mask=None,
                  image_name="interactive", uid=0)


def _res_for(max_dim, aspect):
    """Even (W, H) with the longer side equal to `max_dim`."""
    if aspect >= 1.0:
        w = int(max_dim)
        h = max(1, int(round(max_dim / aspect)))
    else:
        h = int(max_dim)
        w = max(1, int(round(max_dim * aspect)))
    return (w - (w % 2), h - (h % 2))


class InteractiveEditor:
    """Loads a trained scene and renders one fixed view under light and object edits."""

    def __init__(self, dataset, pipe, iteration, background, view_index=0,
                 draft_res=DRAFT_MAX_DIM, quality_res=QUALITY_MAX_DIM):
        from scene import Scene
        from scene.gaussian_model import GaussianModel
        from utils.mesh_extraction import resolve_mesh_tracer
        from train import compute_room_scale

        self.pipe = pipe
        self.background = background
        self.device = "cuda"
        pipe.fast_light_samples = DRAFT_LIGHT_SAMPLES
        pipe.fast_preview_shadows = True

        print("[interactive] loading model ...")
        gaussians = GaussianModel(dataset.sh_degree)
        if hasattr(pipe, "sg_rho_max_softplus_pre"):
            gaussians.sg_rho_max_softplus_pre = pipe.sg_rho_max_softplus_pre
        scene = Scene(dataset, gaussians, load_iteration=iteration,
                      shuffle=False, skip_train=False, skip_test=True)
        resolve_mesh_tracer(gaussians, scene=scene, pipe=pipe)
        gaussians.env_map.update_pdf()

        self.gaussians = gaussians
        self.env = gaussians.env_map
        # Measured on the scene alone, so inserted objects do not change the shading.
        self.scene_scale = compute_room_scale(gaussians.get_xyz)

        # Scene-only parameters; the model is rebuilt from these plus the inserted objects.
        self._scene_tensors = {k: getattr(gaussians, "_" + k).data.clone() for k in GAUSSIAN_KEYS}
        self.objects = []  # dicts: base, scale, rotation (3x3), translation

        cams = scene.getTrainCameras()
        if not cams:
            raise RuntimeError("No training cameras found to seed the view.")
        if not (0 <= view_index < len(cams)):
            print(f"[interactive] view_index {view_index} out of range "
                  f"[0, {len(cams)}); using 0.")
            view_index = 0
        self.view_cam = cams[view_index]
        self.view_index = view_index
        self.num_views = len(cams)
        name = getattr(self.view_cam, "image_name", None) or f"index {view_index}"
        print(f"[interactive] fixed view = training camera {view_index}/{len(cams)-1} ({name}).")

        c2w = self.view_cam.c2w.detach().cpu().numpy()
        self.fixed_c2w = c2w
        self.fixed_fovy = float(self.view_cam.FoVy)
        self.fixed_aspect = self.view_cam.image_width / float(self.view_cam.image_height)
        self.fixed_eye = c2w[:3, 3].copy()
        self.fixed_fwd = _normalize(c2w[:3, 2].copy())    # camera +z looks forward
        self.fixed_up = _normalize(-c2w[:3, 1].copy())    # camera +y points down

        self.draft_max_dim = int(draft_res)
        self.quality_max_dim = int(quality_res)
        print(f"[interactive] draft res {self.draft_max_dim}px / "
              f"quality res {self.quality_max_dim}px (aspect {self.fixed_aspect:.3f}).")

        self._lock = threading.Lock()
        self._dirty = threading.Event()
        self._stop = False
        self._thread = None
        self._needs_quality = False
        self._pending_export = None
        self._on_image = None
        self._last_edit = 0.0
        self._denoisers = {}
        self._cam_cache = {}
        # Edits only set these flags; the render worker rebuilds once per frame.
        self._geom_dirty = False
        self._bvh_dirty = False
        # Depth of the unedited scene at the image centre, used to place new lights and objects.
        self._center_depth = None

        self._refresh_bvh()

    def front_of_view(self, dist_frac=0.35, clip_to_surface=False, surface_frac=0.6):
        """World point on the view axis, `dist_frac` scene scales in front of the camera.

        With `clip_to_surface` the point is at most `surface_frac` of the way to the surface seen
        at the image centre.
        """
        dist = dist_frac * self.scene_scale
        if clip_to_surface:
            if self._center_depth is None:
                with self._lock:
                    self.render(quality=False)
            if self._center_depth is not None:
                dist = min(dist, surface_frac * self._center_depth)
        return self.fixed_eye + self.fixed_fwd * dist

    def add_object(self, obj, scale=1.0, translation=(0.0, 0.0, 0.0), rotation=None):
        """Insert an object dict (see `objects.py`) with a scale, 3x3 rotation and translation."""
        base = {k: obj[k].detach().cuda() for k in GAUSSIAN_KEYS}
        # Zero-pad or truncate the SH coefficients to the scene's SH degree.
        n_rest = self._scene_tensors["features_rest"].shape[1]
        rest = base["features_rest"][:, :n_rest]
        base["features_rest"] = torch.cat(
            [rest, rest.new_zeros(rest.shape[0], n_rest - rest.shape[1], 3)], dim=1)
        rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
        self.objects.append(dict(base=base, scale=float(scale), rotation=rotation,
                                 translation=tuple(translation)))
        self.mark_geom_dirty()

    def _transformed_object(self, obj):
        """Per-Gaussian parameters of an inserted object in world space."""
        return transform_gaussians(obj["base"], obj["scale"], obj["rotation"], obj["translation"])

    def mark_geom_dirty(self):
        """Flag the inserted-object geometry and its BVH as stale."""
        self._geom_dirty = True
        self._bvh_dirty = True

    @torch.no_grad()
    def _refresh_bvh(self):
        if bool(getattr(self.pipe, "use_gaussian_raytracer", False)):
            self.gaussians.setup_gaussian_raytracer(self.pipe, iteration=0, force=True)

    @torch.no_grad()
    def rebuild_geometry(self, refresh_bvh=True):
        """Set the model's Gaussians to the scene plus all inserted objects."""
        from torch import nn
        parts = {k: [v] for k, v in self._scene_tensors.items()}
        for obj in self.objects:
            t = self._transformed_object(obj)
            for k in parts:
                parts[k].append(t[k])

        g = self.gaussians
        for k, v in parts.items():
            setattr(g, "_" + k, nn.Parameter(torch.cat(v, dim=0), requires_grad=False))
        g.max_radii2D = torch.zeros(g._xyz.shape[0], device="cuda")

        # Without a refresh, shadows are traced against the last built BVH.
        if refresh_bvh:
            self._refresh_bvh()

    def _denoise(self, img_chw):
        import mitsuba
        H, W = img_chw.shape[1], img_chw.shape[2]
        key = (W, H)
        if key not in self._denoisers:
            self._denoisers[key] = mitsuba.OptixDenoiser((W, H))
        den = self._denoisers[key]
        out = den(mitsuba.TensorXf(img_chw.permute(1, 2, 0).contiguous()))
        return torch.from_numpy(out.numpy()).permute(2, 0, 1).to(img_chw.device)

    @torch.no_grad()
    def render(self, quality=False):
        """Render the fixed view as an (H, W, 3) uint8 array: fast draft or denoised full render."""
        from gaussian_renderer import render_ir

        # Drafts skip the BVH rebuild; the next quality pass catches up.
        if self._geom_dirty:
            self.rebuild_geometry(refresh_bvh=quality)
            self._geom_dirty = False
            self._bvh_dirty = not quality
        elif quality and self._bvh_dirty:
            self._refresh_bvh()
            self._bvh_dirty = False

        max_dim = self.quality_max_dim if quality else self.draft_max_dim
        W, H = _res_for(max_dim, self.fixed_aspect)
        cam = self._cam_cache.get((W, H))
        if cam is None:
            cam = build_camera(self.fixed_c2w, W, H, self.fixed_fovy)
            self._cam_cache[(W, H)] = cam

        pkg = render_ir(cam, self.gaussians, self.pipe, self.background,
                        self.scene_scale, training=False, relight=False,
                        light_indices=None, fast_preview=not quality)

        if not self.objects:
            depth = pkg["surf_depth"][0]
            h, w = depth.shape
            patch = depth[h // 2 - h // 16: h // 2 + h // 16 + 1, w // 2 - w // 16: w // 2 + w // 16 + 1]
            patch = patch[torch.isfinite(patch) & (patch > 0)]
            if patch.numel() > 0:
                self._center_depth = float(patch.median())

        img = pkg["render"].clamp(0.0, 1.0)
        if quality:
            try:
                img = self._denoise(img).clamp(0.0, 1.0)
            except Exception as exc:
                print(f"[interactive] denoise skipped: {exc}")
        return (img * 255.0).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()

    def mark_dirty(self):
        """Request a re-render."""
        self._last_edit = time.time()
        self._dirty.set()

    def request_export(self, path):
        """Save the next quality render to `path`."""
        self._pending_export = path
        self.mark_dirty()

    def _loop(self):
        """Render worker: drafts while edits arrive, one quality pass once they stop."""
        while not self._stop:
            if self._dirty.wait(timeout=0.1):
                if self._stop:
                    break
                self._dirty.clear()
                self._render_and_push(quality=False)
                self._needs_quality = True
            elif self._needs_quality and (time.time() - self._last_edit) >= IDLE_QUALITY_DELAY:
                self._render_and_push(quality=True)
                self._needs_quality = False

    def _render_and_push(self, quality):
        import torchvision
        try:
            with self._lock:
                img = self.render(quality=quality)
        except Exception:
            import traceback
            traceback.print_exc()
            return
        if self._on_image is not None:
            self._on_image(img)
        if quality and self._pending_export is not None:
            path = self._pending_export
            self._pending_export = None
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            torchvision.utils.save_image(t, path)
            print(f"[interactive] saved {path}")

    def start(self, on_image):
        """Start the render worker; `on_image` receives every finished frame."""
        self._on_image = on_image
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, timeout=10.0):
        """Stop the render worker and wait for the frame in progress."""
        self._stop = True
        self._dirty.set()
        if self._thread is not None:
            self._thread.join(timeout)


def _remove(handle):
    """Remove a viser scene handle, ignoring handles that are already gone."""
    try:
        handle.remove()
    except Exception:
        pass


def run_ui(editor, host, port):
    """Serve the viser interface until interrupted."""
    import viser

    server = viser.ViserServer(host=host, port=port)
    env = editor.env

    def push_image(img_uint8):
        try:
            server.scene.set_background_image(img_uint8, format="jpeg")
        except Exception:
            server.set_background_image(img_uint8)  # older viser

    editor.start(on_image=push_image)

    ui = {"light_gizmo": None, "obj_gizmos": {}, "markers": {}, "syncing": False}

    with server.gui.add_folder("Mode"):
        mode_dd = server.gui.add_dropdown(
            "Editing", options=[MODE_LIGHT, MODE_OBJECT],
            initial_value=MODE_LIGHT)
        lock_view = server.gui.add_checkbox("Lock to fixed view", initial_value=False)
        btn_reset_view = server.gui.add_button("Reset view")
        server.gui.add_markdown(
            f"Render = fixed input camera **{editor.view_index}** "
            f"(of {editor.num_views}). Look around freely; hit **Reset view** to "
            "re-centre, or tick **Lock** to snap back on every orbit. Camera "
            "moves never re-render, so this has no speed cost.")

    def _add_marker(i):
        rgb255, _ = lobe_color_intensity(env, i)
        pos = lobe_position(env, i)
        try:
            ui["markers"][i] = server.scene.add_icosphere(
                f"/lights/marker_{i}", radius=0.06,
                color=tuple(c / 255.0 for c in rgb255),
                position=tuple(pos.tolist()))
        except Exception:
            pass

    def update_marker(i):
        h = ui["markers"].pop(i, None)
        if h is not None:
            _remove(h)
        if 0 <= i < env.num_lobes and lobe_enabled(env, i):
            _add_marker(i)

    def refresh_markers():
        for h in ui["markers"].values():
            _remove(h)
        ui["markers"] = {}
        for i in active_lobe_indices(env):
            _add_marker(i)

    def attach_light_gizmo(idx):
        if ui["light_gizmo"] is not None:
            _remove(ui["light_gizmo"])
            ui["light_gizmo"] = None
        if mode_dd.value != MODE_LIGHT:
            return
        if idx is None or idx >= env.num_lobes or not lobe_enabled(env, idx):
            return
        pos = lobe_position(env, idx)
        gizmo = server.scene.add_transform_controls(
            "/lights/gizmo", scale=0.6, disable_rotations=True,
            position=tuple(pos.tolist()))

        @gizmo.on_update
        def _(_):
            set_lobe(env, idx, position=tuple(np.asarray(gizmo.position, np.float64)))
            env.update_pdf()
            m = ui["markers"].get(idx)
            if m is not None:
                m.position = tuple(np.asarray(gizmo.position, np.float64))
            editor.mark_dirty()

        ui["light_gizmo"] = gizmo

    with server.gui.add_folder("View"):
        server.gui.add_markdown(
            "Fixed input view. Edit lights / insert objects and it re-renders: "
            "a fast light-only draft (with shadows) while you drag, then the "
            "full renderer once it settles.")
        preview_shadows = server.gui.add_checkbox(
            "Preview shadows", initial_value=True)

        @preview_shadows.on_update
        def _(_):
            editor.pipe.fast_preview_shadows = bool(preview_shadows.value)
            editor.mark_dirty()

    with server.gui.add_folder("Lights"):
        active = active_lobe_indices(env)
        light_dd = server.gui.add_dropdown(
            "Selected light", options=[str(i) for i in active] or ["-"],
            initial_value=str(active[0]) if active else "-")
        init_rgb, init_int = (lobe_color_intensity(env, active[0]) if active
                              else ((255, 240, 220), 3.0))
        color_rgb = server.gui.add_rgb("Colour", initial_value=init_rgb)
        intensity = server.gui.add_slider("Intensity", min=0.0, max=INTENSITY_MAX,
                                          step=0.05, initial_value=min(init_int, INTENSITY_MAX))
        size = server.gui.add_slider("Size", min=0.02, max=SIZE_MAX, step=0.01,
                                     initial_value=min(lobe_scale_uniform(env, active[0]) if active else 0.4, SIZE_MAX))
        enabled = server.gui.add_checkbox("Enabled", initial_value=True)

    with server.gui.add_folder("Light scene"):
        btn_add_light = server.gui.add_button("Add light (keep others)")
        btn_add_single = server.gui.add_button("Solo (remove all + add one)")
        btn_remove_all = server.gui.add_button("Remove all lights")

    with server.gui.add_folder("Object insertion"):
        obj_path = server.gui.add_text("Object checkpoint (or 'sphere')",
                                       initial_value="sphere")
        obj_scale = server.gui.add_slider("Insert scale", min=0.02, max=3.0,
                                          step=0.01, initial_value=0.4)
        btn_insert = server.gui.add_button("Insert object")
        btn_clear_obj = server.gui.add_button("Clear objects")

    with server.gui.add_folder("Export"):
        export_name = server.gui.add_text("Filename", initial_value="interactive_render.png")
        btn_export = server.gui.add_button("Export RGB (quality)")
        export_status = server.gui.add_markdown("")

    def current_idx():
        try:
            return int(light_dd.value)
        except (ValueError, TypeError):
            return None

    def refresh_light_dropdown(select=None):
        active = active_lobe_indices(env)
        opts = [str(i) for i in active] or ["-"]
        light_dd.options = opts
        if select is not None and str(select) in opts:
            light_dd.value = str(select)
        elif light_dd.value not in opts:
            light_dd.value = opts[0]

    def sync_light_panel():
        idx = current_idx()
        if idx is None:
            return
        rgb255, inten = lobe_color_intensity(env, idx)
        # Setting a control fires its callback; the guard keeps the panel refresh from editing the scene.
        ui["syncing"] = True
        try:
            color_rgb.value = rgb255
            intensity.value = min(inten, INTENSITY_MAX)
            size.value = min(lobe_scale_uniform(env, idx), SIZE_MAX)
            enabled.value = lobe_enabled(env, idx)
        finally:
            ui["syncing"] = False
        attach_light_gizmo(idx)

    @light_dd.on_update
    def _(_):
        if not ui["syncing"]:
            sync_light_panel()

    def apply_light_edit(**edit):
        idx = current_idx()
        if idx is None or ui["syncing"]:
            return
        set_lobe(env, idx, **edit)
        env.update_pdf()
        update_marker(idx)
        editor.mark_dirty()

    def apply_emission(_=None):
        apply_light_edit(rgb255=tuple(color_rgb.value), intensity=float(intensity.value))

    color_rgb.on_update(apply_emission)
    intensity.on_update(apply_emission)
    size.on_update(lambda _: apply_light_edit(scale=float(size.value)))

    @enabled.on_update
    def _(_):
        if ui["syncing"]:
            return
        apply_light_edit(rgb255=tuple(color_rgb.value), intensity=float(intensity.value),
                         enabled=bool(enabled.value))
        if not enabled.value:
            refresh_light_dropdown()
            sync_light_panel()

    @btn_remove_all.on_click
    def _(_):
        disable_all_lobes(env)
        refresh_markers()
        refresh_light_dropdown()
        attach_light_gizmo(None)
        editor.mark_dirty()

    def spawn_light(reset_existing):
        """Add a light in front of the view; `reset_existing` switches the others off first."""
        if reset_existing:
            disable_all_lobes(env)
        new_idx = append_lobe(env, position=editor.front_of_view(clip_to_surface=True),
                              rgb255=(255, 240, 220), intensity=3.0, scale=0.4)
        refresh_markers()
        refresh_light_dropdown(select=new_idx)
        mode_dd.value = MODE_LIGHT
        apply_mode()
        sync_light_panel()
        editor.mark_dirty()

    @btn_add_light.on_click
    def _(_):
        spawn_light(reset_existing=False)

    @btn_add_single.on_click
    def _(_):
        spawn_light(reset_existing=True)

    def add_object_gizmo(obj_index):
        obj = editor.objects[obj_index]
        gizmo = server.scene.add_transform_controls(
            f"/objects/gizmo_{obj_index}", scale=0.7, disable_rotations=True,
            position=tuple(float(x) for x in obj["translation"]))

        @gizmo.on_update
        def _(_):
            obj["translation"] = tuple(float(x) for x in np.asarray(gizmo.position, np.float64))
            editor.mark_geom_dirty()
            editor.mark_dirty()

        ui["obj_gizmos"][obj_index] = gizmo

    @btn_insert.on_click
    def _(_):
        path = obj_path.value.strip()
        try:
            obj = load_object(path)
        except Exception as exc:
            export_status.content = f"Insert failed: {exc}"
            return
        # Nearer than a new light, so that the object is not placed around it.
        spawn = tuple(float(x) for x in editor.front_of_view(0.25, clip_to_surface=True, surface_frac=0.4))
        editor.add_object(obj, scale=float(obj_scale.value), translation=spawn)
        mode_dd.value = MODE_OBJECT
        apply_mode()
        export_status.content = f"Inserted '{path}'. Drag its gizmo to place it."
        editor.mark_dirty()

    @btn_clear_obj.on_click
    def _(_):
        for g in ui["obj_gizmos"].values():
            _remove(g)
        ui["obj_gizmos"] = {}
        editor.objects = []
        editor.mark_geom_dirty()
        editor.mark_dirty()

    @btn_export.on_click
    def _(_):
        editor.request_export(export_name.value.strip() or "interactive_render.png")
        export_status.content = "Rendering quality frame + saving ..."

    # The viser camera starts at the rendered pose so the gizmos overlay the image.
    eye = editor.fixed_eye
    look = editor.fixed_eye + editor.fixed_fwd
    up = editor.fixed_up

    def point_camera(client):
        try:
            client.camera.position = tuple(float(x) for x in eye)
            client.camera.look_at = tuple(float(x) for x in look)
            client.camera.up_direction = tuple(float(x) for x in up)
            client.camera.fov = editor.fixed_fovy
        except Exception as exc:
            print(f"[interactive] could not set camera: {exc}")

    def camera_deviates(cam):
        try:
            pos = np.asarray(cam.position, np.float64)
            fwd = _normalize(np.asarray(cam.look_at, np.float64) - pos)
        except Exception:
            return False
        moved = np.linalg.norm(pos - eye) > 0.01 * max(editor.scene_scale, 1e-6)
        turned = float(np.dot(fwd, editor.fixed_fwd)) < 0.9995
        return moved or turned

    @btn_reset_view.on_click
    def _(_):
        for c in server.get_clients().values():
            point_camera(c)

    @server.on_client_connect
    def _(client):
        point_camera(client)
        editor.mark_dirty()

        @client.camera.on_update
        def _(_):
            if lock_view.value and camera_deviates(client.camera):
                point_camera(client)

    def clear_gizmos():
        if ui["light_gizmo"] is not None:
            _remove(ui["light_gizmo"])
            ui["light_gizmo"] = None
        for g in ui["obj_gizmos"].values():
            _remove(g)
        ui["obj_gizmos"] = {}

    def apply_mode():
        """Show only the gizmos of the current mode."""
        clear_gizmos()
        if mode_dd.value == MODE_LIGHT:
            attach_light_gizmo(current_idx())
        elif mode_dd.value == MODE_OBJECT:
            for i in range(len(editor.objects)):
                add_object_gizmo(i)

    @mode_dd.on_update
    def _(_):
        apply_mode()

    refresh_markers()
    apply_mode()

    print(f"\n[interactive] viser ready on http://{host}:{port}")
    print(f"[interactive] from another machine: ssh -L {port}:localhost:{port} <host>\n")

    # SIGINT and SIGTERM both raise KeyboardInterrupt in the main thread.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.default_int_handler)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[interactive] shutting down.")
    finally:
        editor.stop()
        server.stop()


def main():
    from arguments import ModelParams, PipelineParams, get_combined_args
    from utils.general_utils import safe_state
    import mitsuba

    parser = argparse.ArgumentParser(
        description="Interactive light-editing and object-insertion viewer.")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int,
                        help="Training iteration to load (-1 = latest).")
    parser.add_argument("--view_index", default=0, type=int,
                        help="Training camera used as the fixed view.")
    parser.add_argument("--draft_res", default=DRAFT_MAX_DIM, type=int,
                        help="Longest side (px) of the draft render.")
    parser.add_argument("--quality_res", default=QUALITY_MAX_DIM, type=int,
                        help="Longest side (px) of the settled / exported render.")
    parser.add_argument("--port", default=8080, type=int, help="Port of the viser server.")
    parser.add_argument("--host", default="127.0.0.1", type=str,
                        help="Address the viser server binds to. The default accepts connections from this "
                             "machine only; 0.0.0.0 exposes the viewer to the network.")
    parser.add_argument("--quiet", action="store_true", help="Accepted for consistency with the other scripts; no effect.")
    args = get_combined_args(parser)

    safe_state(args.quiet)
    mitsuba.set_variant("cuda_ad_rgb")

    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    bg = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg, dtype=torch.float32, device="cuda")

    editor = InteractiveEditor(dataset, pipe, args.iteration, background,
                               view_index=args.view_index,
                               draft_res=args.draft_res, quality_res=args.quality_res)
    run_ui(editor, args.host, args.port)


if __name__ == "__main__":
    main()
