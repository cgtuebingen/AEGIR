#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr
#

import os
import sys
from argparse import ArgumentParser, Namespace
from random import randint

import torch
from torchvision.utils import save_image, make_grid
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, OptimizationParams
from gaussian_renderer import render_ir
from scene import Scene, GaussianModel
from utils.general_utils import load_checkpoint, safe_state, to_builtin
from utils.graphics_utils import visualize_virtual_light_sources, render_val_envmap
from utils.image_utils import psnr, visualize_depth
from utils.loss_utils import calculate_loss2
from utils.mesh_extraction import resolve_mesh_tracer
from utils.system_utils import searchForMaxIteration


def compute_robust_room_bounds(xyz, lower_quantile=0.02, upper_quantile=0.98):
    """Per-axis quantile bounding box of `xyz` [N, 3], as [[min_xyz], [max_xyz]] lists."""
    with torch.no_grad():
        robust_min = torch.quantile(xyz.float(), lower_quantile, dim=0)
        robust_max = torch.quantile(xyz.float(), upper_quantile, dim=0)
        return [robust_min.tolist(), robust_max.tolist()]


def compute_room_scale(xyz):
    """Return the diagonal length of the robust room bounding box."""
    room_bounds = compute_robust_room_bounds(xyz)
    min_b, max_b = torch.tensor(room_bounds[0]), torch.tensor(room_bounds[1])
    room_extents = max_b - min_b
    room_max_extent = torch.norm(room_extents)
    return room_max_extent.item()


def training(dataset, opt, pipe, testing_iterations, checkpoint_iterations, checkpoint, dn_splatter_checkpoint, model_path):
    """Optimize a scene: joint geometry/material/emitter stage, then emitter-only refinement."""
    first_iter = 0

    gaussians = GaussianModel(dataset.sh_degree)
    set_gaussian_para(gaussians, opt)
    # The emitter rho cap must be set before the emitters are built.
    if hasattr(pipe, "sg_rho_max_softplus_pre"):
        gaussians.sg_rho_max_softplus_pre = pipe.sg_rho_max_softplus_pre

    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = load_checkpoint(checkpoint)
        gaussians.restore(model_params, opt)
    else:
        # Nerfstudio checkpoints hold more than tensors, so this file is unpickled without
        # restrictions: pass only a checkpoint you trained yourself or trust.
        checkpoint_args = torch.load(dn_splatter_checkpoint, weights_only=False)
        gaussians.restore_from_refgs(checkpoint_args, scene.getTrainCameras(), opt)

    # Joint stage: the 2DGS geometry is optimized with materials and emitters
    # until `optimize_geometry_until`.
    geo_until = int(getattr(opt, "optimize_geometry_until", 0))
    mesh_every = int(getattr(opt, "mesh_rebuild_interval", 0))
    emitter_only_start = int(getattr(opt, "emitter_only_start", 0))
    if geo_until > 0:
        gaussians.enable_geometry_optimization(opt, scene.cameras_extent)
        if mesh_every > 0 and not getattr(pipe, "estimate_mesh", False):
            raise RuntimeError("--mesh_rebuild_interval needs --estimate_mesh (mesh is re-extracted from the Gaussians)")
    if emitter_only_start > 0:
        print(f"[schedule] emitter-only refinement from iteration {emitter_only_start}")
    if checkpoint:
        gaussians.load_optimizer_state()
        if 0 < geo_until <= first_iter:
            gaussians.freeze_geometry_groups()

    # Visibility mesh for shadow and indirect rays.
    resolve_mesh_tracer(gaussians, scene=scene, pipe=pipe)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0
    ema_base_color_for_log = 0.0
    ema_roughness_for_log = 0.0
    ema_metallic_for_log = 0.0
    psnr_test = 0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    iteration = first_iter

    while iteration < opt.iterations + 1:
        iter_start.record()

        if iteration > pipe.light_sampling_start:
            pipe.light_sample_num = pipe.train_light_sample_num

        # Adaptive emitter split/prune.
        if opt.start_adaptive <= iteration <= opt.end_adaptive:
            if (iteration - opt.start_adaptive) % opt.adaptive_interval == 0:
                gaussians.get_envmap.step_adaptive_control(
                    gaussians.optimizer,
                    room_bounds=compute_robust_room_bounds(gaussians.get_xyz),
                    prune_energy_threshold=opt.prune_energy_threshold,
                    split_energy_threshold=opt.split_energy_threshold,
                    split_size_threshold=opt.split_size_threshold,
                    max_lights=opt.max_lights,
                    bounds_margin=getattr(opt, "light_prune_bounds_margin", 0.05),
                    mask_bounds_margin=getattr(opt, "mask_light_prune_bounds_margin", 0.30))

        # Learning-rate decay of the materials and of the emitters.
        if opt.material_lr_decay_start <= iteration <= opt.material_lr_decay_end:
            gaussians.update_learning_rate(
                max(iteration - opt.material_lr_decay_start, 0),
                update_group=["base_color", "roughness", "metallic"])
        if opt.light_lr_decay_start <= iteration <= opt.light_lr_decay_end:
            gaussians.update_learning_rate(
                max(iteration - opt.light_lr_decay_start, 0),
                update_group=["env"])

        # Random training camera, drawn without replacement per epoch.
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        scene_scale = compute_room_scale(gaussians.get_xyz)
        render_pkg = render_ir(viewpoint_cam, gaussians, pipe, background, opt=opt, iteration=iteration, training=True, scene_scale=scene_scale)

        gt_image = viewpoint_cam.original_image.cuda()

        total_loss, tb_dict = calculate_loss2(viewpoint_cam, gaussians, render_pkg, opt, iteration)
        light_reg_loss = gaussians.get_envmap.compute_regularization_loss(
            lambda_sparsity=opt.lambda_sparsity,
            lambda_area=opt.lambda_area,
            lambda_repulsion=opt.lambda_repulsion,
            lambda_surface_snap=opt.lambda_surface_snap,
            lambda_white=opt.lambda_white,
            lambda_downward=opt.lambda_downward,
            lambda_bounds=opt.lambda_bounds,
            lambda_mask_anchor=getattr(opt, "lambda_mask_anchor", 0.0),
            mask_anchor_radius=getattr(opt, "mask_anchor_radius", 0.15),
            lambda_balance=getattr(opt, "lambda_balance", 0.0),
            lobe_cap_ratio=getattr(opt, "lobe_cap_ratio", 3.0),
            room_bounds=compute_robust_room_bounds(gaussians.get_xyz),
            gaussians=gaussians)
        if light_reg_loss is not None:
            total_loss = total_loss + light_reg_loss
            tb_dict["loss_light_reg"] = light_reg_loss.item()
        loss = tb_dict["loss"]
        base_color_loss, roughness_loss, metallic_loss = tb_dict["loss_base_color_l1"], tb_dict["loss_roughness_l1"], tb_dict["loss_metallic_l1"]

        total_loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Stage control, applied after the schedules above: geometry LR decay
            # during the joint stage, then frozen geometry.
            if geo_until > 0:
                if iteration <= geo_until:
                    gaussians.update_learning_rate(iteration, update_group=list(gaussians.GEOMETRY_GROUPS))
                elif iteration == geo_until + 1:
                    gaussians.freeze_geometry_groups()
                    print(f"[ITER {iteration}] joint geometry stage finished; geometry frozen.")
            # Emitter-only refinement: zero every learning rate but the emitters'.
            if emitter_only_start > 0 and iteration >= emitter_only_start:
                if iteration == emitter_only_start:
                    print(f"[ITER {iteration}] emitter-only refinement: freezing materials and geometry.")
                for param_group in gaussians.optimizer.param_groups:
                    if param_group["name"] != "env":
                        param_group['lr'] = 0.0
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                if hasattr(gaussians.get_envmap, "clamp_safe_parameters"):
                    gaussians.get_envmap.clamp_safe_parameters()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # Re-extract the visibility mesh every `mesh_rebuild_interval`
            # iterations of the joint stage and once when it ends.
            if geo_until > 0 and mesh_every > 0 and iteration <= geo_until and (
                    iteration % mesh_every == 0 or iteration == geo_until):
                resolve_mesh_tracer(gaussians, scene=scene, pipe=pipe)
                torch.cuda.empty_cache()

            if iteration % 500 == 0 or iteration == first_iter + 1 or iteration == opt.iterations:
                scene.save(iteration)
                save_training_vis(viewpoint_cam, gaussians, background, render_ir, pipe, opt, iteration)

            ema_loss_for_log = 0.4 * loss + 0.6 * ema_loss_for_log
            ema_base_color_for_log = 0.4 * base_color_loss + 0.6 * ema_base_color_for_log
            ema_roughness_for_log = 0.4 * roughness_loss + 0.6 * ema_roughness_for_log
            ema_metallic_for_log = 0.4 * metallic_loss + 0.6 * ema_metallic_for_log
            mask = render_pkg["mask"]
            ray_rgb_gt = gt_image.permute(1, 2, 0)[mask]
            ema_psnr_for_log = 0.4 * psnr(render_pkg["ray_rgb"], ray_rgb_gt).mean().double().item() + 0.6 * ema_psnr_for_log

            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.5f}",
                    "BaseColor": f"{ema_base_color_for_log:.5f}",
                    "Roughness": f"{ema_roughness_for_log:.5f}",
                    "Metallic": f"{ema_metallic_for_log:.5f}",
                    "Points": f"{gaussians.get_xyz.shape[0]}",
                    "PSNR-train": f"{ema_psnr_for_log:.4f}",
                    "PSNR-test": f"{psnr_test:.4f}",
                }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                save_path = model_path + f"/chkpnt{iteration}.pth"
                torch.save(to_builtin((gaussians.capture(), iteration)), save_path)

            if iteration in testing_iterations:
                psnr_test = evaluate_psnr(scene, render_ir, {
                    "pipe": pipe, "bg_color": background, "opt": opt,
                }, iteration)
        iteration += 1


def set_gaussian_para(gaussians, opt):
    """Push the initial material values from the optimization config into the model."""
    gaussians.init_base_color_value = opt.init_base_color_value
    gaussians.init_metallic_value = opt.init_metallic_value
    gaussians.init_roughness_value = opt.init_roughness_value


def save_training_vis(viewpoint_cam, gaussians, background, render_fn, pipe, opt, iteration):
    """Save a grid of render, material, geometry and lighting buffers for one view, plus emitter plots."""
    with torch.no_grad():
        scene_scale = compute_room_scale(gaussians.get_xyz)
        render_pkg = render_fn(viewpoint_cam, gaussians, pipe, background, opt=opt,
                               scene_scale=scene_scale)

        visualization_list = [
            viewpoint_cam.original_image.cuda(),
            render_pkg["render"],
            render_pkg["diffuse"],
            render_pkg["specular"],
            render_pkg["base_color"],
            render_pkg["roughness"].repeat(3, 1, 1),
            render_pkg["metallic"].repeat(3, 1, 1),
            render_pkg["light_shadow"].repeat(3, 1, 1),
            render_pkg["rend_alpha"].repeat(3, 1, 1),
            visualize_depth(render_pkg["surf_depth"]),
            render_pkg["rend_normal"] * 0.5 + 0.5,
            render_pkg["render_sh"],
            render_pkg["light"],
            render_pkg["light_direct"],
            render_pkg["light_indirect"],
        ]

        # Mask background and mirror pixels in every panel.
        if viewpoint_cam.mask is not None:
            fgm = viewpoint_cam.mask.float().cuda()
            if fgm.dim() == 2:
                fgm = fgm.unsqueeze(0)
            visualization_list = [v * fgm for v in visualization_list]

        grid = torch.stack(visualization_list, dim=0)
        grid = make_grid(grid, nrow=4)
        save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}.png"))

        try:
            loaded_iter = searchForMaxIteration(os.path.join(os.path.dirname(args.visualize_path), "point_cloud"))
            point_cloud_path = os.path.join(os.path.dirname(args.visualize_path), "point_cloud", f"iteration_{loaded_iter}/point_cloud.ply")
            render_val_envmap(gaussians.env_map, output_path=os.path.join(args.visualize_path, f"{iteration:06d}_envmap_soft.png"), roughness=0.2, spp=16)
            render_val_envmap(gaussians.env_map, output_path=os.path.join(args.visualize_path, f"{iteration:06d}_envmap_sharp.png"), roughness=0.0, spp=1)
            visualize_virtual_light_sources(gaussians.env_map, point_cloud_path, envmap_path=viewpoint_cam.envmap_path, output_path=os.path.join(args.visualize_path, f"{iteration:06d}_vpls.html"))
        except Exception as e:
            print(f"Could not save VPL visualization: {e}")


@torch.no_grad()
def evaluate_psnr(scene, renderFunc, renderkwargs, iteration):
    """Mean PSNR over the test views, also written to `eval/ours_<iter>/psnr.txt`."""
    eval_path = os.path.join(scene.model_path, "eval", f"ours_{iteration}")
    os.makedirs(eval_path, exist_ok=True)
    psnr_test = 0.0
    if len(scene.getTestCameras()):
        for idx, viewpoint in enumerate(tqdm(scene.getTestCameras())):
            scene_scale = compute_room_scale(scene.gaussians.get_xyz)
            render_pkg = renderFunc(viewpoint, scene.gaussians, scene_scale=scene_scale, **renderkwargs)
            image = torch.clamp(render_pkg["render"], 0.0, 1.0)
            gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
            psnr_test += psnr(image, gt_image).mean().double()
        psnr_test /= len(scene.getTestCameras())
        print(f"\n[ITER {iteration}] Evaluating test set: PSNR {psnr_test}")
        with open(os.path.join(eval_path, "psnr.txt"), 'w') as psnr_f:
            psnr_f.write(str(psnr_test))
    torch.cuda.empty_cache()
    return psnr_test


if __name__ == "__main__":
    parser = ArgumentParser(description="AEGIR training")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--dn_splatter_checkpoint", type=str, required=True,
                        help="DN-Splatter checkpoint that initializes the 2D Gaussian geometry")
    parser.add_argument("-c", "--start_checkpoint", type=str, default=None, help="resume from an AEGIR checkpoint")
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    every_5k = list(range(5000, args.iterations + 1, 5000))
    args.test_iterations.append(args.iterations)
    args.checkpoint_iterations += every_5k + [args.iterations]

    os.makedirs(args.model_path, exist_ok=True)
    full_cmd = f"python {' '.join(sys.argv)}"
    print("Command: " + full_cmd)
    with open(os.path.join(args.model_path, "cmd.txt"), 'w') as cmd_f:
        cmd_f.write(full_cmd)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    args.visualize_path = os.path.join(args.model_path, "visualize")
    os.makedirs(args.visualize_path, exist_ok=True)
    print(f"Output folder: {args.model_path}")

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.checkpoint_iterations,
             args.start_checkpoint, args.dn_splatter_checkpoint, args.model_path)
    print("\nTraining complete.")
