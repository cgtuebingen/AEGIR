import ast
import os
import sys
from argparse import ArgumentParser, Namespace


DEFAULTS = {}


class GroupParams:
    pass


class ParamGroup:
    """Binds the attributes set on `self` to argparse flags.

    `foo` becomes `--foo`; `_foo` additionally gets the short flag `-f`.
    A boolean that defaults to True is switched off with `--no_foo`.
    """

    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            flags = ["--" + key]
            if key.startswith("_"):
                key = key[1:]
                flags = ["--" + key, "-" + key[0:1]]
            t = type(value)
            DEFAULTS[key] = value
            default = value if not fill_none else None
            if t == bool and value:
                group.add_argument("--no_" + key, dest=key, default=default, action="store_false")
            elif t == bool:
                group.add_argument(*flags, default=default, action="store_true")
            elif t == list:
                group.add_argument(*flags, default=default, nargs="+")
            else:
                group.add_argument(*flags, default=default, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self.dataset = ""               # folder layout: "hypersim" (Hypersim, FIPT) or "scannetpp" (ScanNet++, Replica)
        self._resolution = -1           # 1/2/4/8 = downscale factor, -1 = cap the width at 1600 px
        self._white_background = False
        self.mesh_path = ""             # visibility mesh; only read with --no_estimate_mesh
        self.data_device = "cuda"
        self.eval = False               # hold out the test split
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        group = super().extract(args)
        group.source_path = os.path.abspath(group.source_path)
        return group


class PipelineParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.depth_ratio = 0.0
        self.debug = False

        # Monte Carlo samples per shading point
        self.diffuse_sample_num = 128           # cosine-weighted hemisphere samples
        self.specular_sample_num = 32           # GGX samples
        self.light_sample_num = 128             # emitter samples at inference
        self.train_light_sample_num = 128       # emitter samples during optimization
        self.light_sampling_start = 0

        # Shading
        self.indirect_scale = 1.0
        self.fresnel_f0 = 0.04
        self.shadow_clearance = 0.15
        self.blocker_sharpness = 10.0
        self.specular_blocker_sharpness = 50.0
        self.sg_rho_max_softplus_pre = -3.0     # cap on the emitter falloff power (pre-softplus)

        # Visibility: mesh extracted from the Gaussians + Gaussian disk BVH
        self.estimate_mesh = True
        self.mesh_voxel_divisor = 768.0
        self.mesh_keep_cc_frac = 1e-3
        self.mesh_camera_stride = 1
        self.mesh_double_sided = False
        self.use_gaussian_raytracer = True
        self.gaussian_raytracer_t_eps = 2e-2
        self.gaussian_raytracer_refresh_every = 200
        self.gaussian_raytracer_opacity_floor = 0.10
        super().__init__(parser, "Pipeline Parameters", sentinel)


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        # Schedule: joint geometry/material/emitter stage, then emitter-only refinement
        self.iterations = 20_000
        self.optimize_geometry_until = 15_000
        self.emitter_only_start = 15_000
        self.mesh_rebuild_interval = 1000
        self.trace_num_rays = 2 ** 16

        # Learning rates
        self.base_color_lr = 0.01
        self.metallic_lr = 0.01
        self.roughness_lr = 0.01
        self.envmap_cubemap_lr = 0.001
        self.position_lr_init = 1.6e-4
        self.position_lr_final = 1.6e-6
        self.scaling_lr = 5e-3
        self.rotation_lr = 1e-3
        self.opacity_lr = 1e-2
        self.material_lr_decay_start = 5000
        self.material_lr_decay_end = 15_000
        self.light_lr_decay_start = 5000
        self.light_lr_decay_end = 15_000

        # Material initialization
        self.init_base_color_value = 0.3
        self.init_roughness_value = 0.6
        self.init_metallic_value = 0.2

        # Photometric loss
        self.focus_multiplier = 5.0
        self.lambda_dssim = 0.2
        self.lambda_sh = 0.0
        self.lambda_mask_entropy = 0.0

        # Material priors (DiffusionRenderer maps) and regularization
        self.lambda_base_color_l1 = 1.0
        self.lambda_roughness_l1 = 1.0
        self.lambda_metallic_l1 = 1.0
        self.base_color_loss_start = 0
        self.roughness_loss_start = 0
        self.metallic_loss_start = 0
        self.lambda_material_tv = 1.0
        self.tv_weight_kd = 0.5
        self.tv_weight_rho = 0.25
        self.lambda_base_color_smooth = 0.0
        self.lambda_roughness_smooth = 0.0
        self.lambda_metallic_smooth = 0.25
        self.lambda_roughness_prior = 0.05
        self.roughness_prior_target = 0.7
        self.roughness_prior_start = 0
        self.roughness_prior_end = -1
        self.lambda_metallic_prior = 0.05
        self.metallic_prior_target = 0.0
        self.metallic_prior_start = 0
        self.metallic_prior_end = -1
        self.lambda_normal_smooth = 0.05
        self.normal_smooth_start = 0
        self.normal_smooth_end = -1
        self.lambda_light = 0.0
        self.lambda_light_smooth = 0.0

        # Emitter regularization
        self.lambda_area = 0.5
        self.lambda_bounds = 0.5
        self.lambda_white = 0.1
        self.lambda_surface_snap = 0.1
        self.lambda_balance = 0.05
        self.lobe_cap_ratio = 3.0
        self.lambda_sparsity = 0.0
        self.lambda_repulsion = 0.0
        self.lambda_downward = 0.0
        self.lambda_mask_anchor = 0.05
        self.mask_anchor_radius = 0.10

        # Emitter initialization from ground-truth emitter masks (off by default)
        self.use_light_mask_init = False
        self.light_mask_min_view_support = 0.10
        self.extra_unmasked_lights = 0
        self.extra_unmasked_emission_scale = 0.08

        # Adaptive emitter control (split / prune)
        self.adaptive_interval = 1000
        self.start_adaptive = 5000
        self.end_adaptive = 15_000
        self.prune_energy_threshold = 0.1
        self.split_energy_threshold = 5.0
        self.split_size_threshold = 0.2
        self.max_lights = 32
        self.light_prune_bounds_margin = 0.05
        self.mask_light_prune_bounds_margin = 0.30
        super().__init__(parser, "Optimization Parameters")


class _NamedFloats(ast.NodeTransformer):
    """Replace the bare names `inf` and `nan`, as printed by `repr(float)`, with float constants."""

    def visit_Name(self, node):
        if node.id in ("inf", "nan"):
            return ast.copy_location(ast.Constant(float(node.id)), node)
        return node


def parse_cfg_args(text):
    """Parse the `Namespace(key=value, ...)` text of a `cfg_args` file into a dict.

    Only literal values (numbers, strings, booleans, None, lists, tuples, dicts) are
    accepted, and nothing in the file is executed.
    """
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as err:
        raise ValueError(f"cfg_args is not a Namespace(...) expression: {err}") from err
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "Namespace" and not node.args):
        raise ValueError("cfg_args is not a Namespace(key=value, ...) expression")
    cfg = {}
    for keyword in node.keywords:
        if keyword.arg is None:
            raise ValueError("cfg_args must not use ** unpacking")
        try:
            cfg[keyword.arg] = ast.literal_eval(_NamedFloats().visit(keyword.value))
        except (ValueError, SyntaxError) as err:
            raise ValueError(f"cfg_args value of '{keyword.arg}' is not a literal") from err
    return cfg


def read_cfg_args(model_path):
    """Return the training configuration saved in `<model_path>/cfg_args` as a dict."""
    with open(os.path.join(model_path, "cfg_args")) as cfg_file:
        return parse_cfg_args(cfg_file.read())


def get_combined_args(parser: ArgumentParser):
    """Merge the command line with the `cfg_args` saved by `train.py`.

    Priority: explicit command-line flags, then the saved training
    configuration, then the built-in defaults. Build the parameter groups
    with `sentinel=True` so unset flags do not shadow the saved values.
    """
    args_cmdline = parser.parse_args(sys.argv[1:])
    merged = dict(DEFAULTS)
    cfg_path = os.path.join(args_cmdline.model_path or "", "cfg_args")
    if os.path.exists(cfg_path):
        print(f"Config file found: {cfg_path}")
        merged.update(read_cfg_args(args_cmdline.model_path or ""))
    else:
        print(f"No config file at {cfg_path}; using defaults.")
    merged.update({k: v for k, v in vars(args_cmdline).items() if v is not None})
    return Namespace(**merged)
