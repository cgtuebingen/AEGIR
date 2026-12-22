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

import cv2
import numpy as np
import torch

from scene.cameras import Camera
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal, focal2fov

WARNED = False


def loadCam(args, id, cam_info, resolution_scale):
    """Build a `Camera` from a `CameraInfo`.

    `args.resolution` in {1, 2, 4, 8} is a downscale factor, -1 caps the width
    at 1600 px, and any other value is the target width.
    """
    orig_w, orig_h = cam_info.image.size

    if args.resolution in [1, 2, 4, 8]:
        scale = float(resolution_scale * args.resolution)
        resolution = round(orig_w / scale), round(orig_h / scale)
    else:
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                          "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    HWK = None
    if cam_info.K is not None:
        K = cam_info.K.copy()
        K[:2] = K[:2] / scale
        HWK = (resolution[1], resolution[0], K)

    if len(cam_info.image.split()) > 3:
        # RGBA: the alpha channel becomes the alpha mask.
        resized_image_rgb = torch.cat([PILtoTorch(im, resolution) for im in cam_info.image.split()[:3]], dim=0)
        loaded_mask = PILtoTorch(cam_info.image.split()[3], resolution)
        gt_image = resized_image_rgb
    else:
        resized_image_rgb = PILtoTorch(cam_info.image, resolution)
        loaded_mask = None
        gt_image = resized_image_rgb

    gt_base_color = PILtoTorch(cam_info.base_color, resolution) if cam_info.base_color is not None else None
    gt_roughness = PILtoTorch(cam_info.roughness, resolution) if cam_info.roughness is not None else None
    gt_metallic = PILtoTorch(cam_info.metallic, resolution) if cam_info.metallic is not None else None

    if cam_info.depth is not None:
        # Nearest resize keeps metric depth values unblended.
        gt_depth = torch.from_numpy(cam_info.depth).permute(2, 0, 1).unsqueeze(0)
        target_size = (resolution[1], resolution[0])
        gt_depth = torch.nn.functional.interpolate(gt_depth, size=target_size, mode='nearest').squeeze(0)
    else:
        gt_depth = None

    gt_normal = PILtoTorch(cam_info.normal, resolution) if cam_info.normal is not None else None
    if gt_normal is not None:
        # Normals are stored as (n + 1) / 2 in OpenCV camera space; decode and rotate to world space.
        gt_normal = gt_normal.permute(1, 2, 0) * 2.0 - 1.0
        gt_normal = torch.nn.functional.normalize(gt_normal, p=2, dim=-1)
        R_c2w = torch.from_numpy(cam_info.R).float()  # OpenCV c2w rotation (Camera.R = c2w[:3, :3])
        gt_normal = gt_normal @ R_c2w.T  # row-vec form of n_world = R_c2w @ n_cam
        gt_normal = torch.nn.functional.normalize(gt_normal, p=2, dim=-1)
        gt_normal = gt_normal.permute(2, 0, 1)

    if cam_info.mask is not None:
        if cam_info.mask.shape[:2] != resolution[::-1]:
            mask = cv2.resize(cam_info.mask.astype(np.float32), resolution)
        else:
            mask = cam_info.mask.astype(np.float32)
        mask = torch.from_numpy(mask).bool().unsqueeze(0)
    else:
        mask = None

    # Nearest resize keeps the emitter mask binary.
    if cam_info.light_mask is not None:
        if cam_info.light_mask.shape[:2] != resolution[::-1]:
            light_mask = cv2.resize(cam_info.light_mask.astype(np.float32), resolution,
                                    interpolation=cv2.INTER_NEAREST)
        else:
            light_mask = cam_info.light_mask.astype(np.float32)
        light_mask = torch.from_numpy(light_mask).bool().unsqueeze(0)
    else:
        light_mask = None

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id,
                  data_device=args.data_device, HWK=HWK, mask=mask, image_path=cam_info.image_path,
                  base_color=gt_base_color, roughness=gt_roughness, metallic=gt_metallic,
                  envmap_path=cam_info.envmap_path, normal=gt_normal, depth=gt_depth,
                  light_mask=light_mask)


def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    """Build the `Camera` list of a list of `CameraInfo`."""
    return [loadCam(args, id, c, resolution_scale) for id, c in enumerate(cam_infos)]


def camera_to_JSON(id, camera: Camera):
    """Serialize the pose and intrinsics of a `CameraInfo` as a cameras.json entry."""
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    return {
        'id': id,
        'img_name': camera.image_name,
        'width': camera.width,
        'height': camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy': fov2focal(camera.FovY, camera.height),
        'fx': fov2focal(camera.FovX, camera.width),
    }


def JSON_to_camera(json_cam):
    """Rebuild a `Camera` (with a black image) from a cameras.json entry."""
    rot = np.array(json_cam['rotation'])
    pos = np.array(json_cam['position'])
    W2C = np.zeros((4, 4))
    W2C[:3, :3] = rot
    W2C[:3, 3] = pos
    W2C[3, 3] = 1
    Rt = np.linalg.inv(W2C)
    R = Rt[:3, :3].transpose()
    T = Rt[:3, 3]
    H, W = json_cam['height'], json_cam['width']
    image = torch.zeros(3, H, W)
    if 'cx' not in json_cam:
        if 'fx' in json_cam:
            FovX = focal2fov(json_cam["fx"], W)
            FovY = focal2fov(json_cam["fy"], H)
        else:
            FovX = json_cam["FoVx"]
            FovY = json_cam["FoVy"]
        camera = Camera(colmap_id=0, R=R, T=T, FoVx=FovX, FoVy=FovY,
                        image=image, image_name=json_cam['img_name'],
                        uid=json_cam['id'], data_device='cuda',
                        gt_alpha_mask=None)
    else:
        camera = Camera(colmap_id=0, R=R, T=T, FoVx=None, FoVy=None,
                        image=image, image_name=json_cam['img_name'],
                        uid=json_cam['id'], data_device='cuda',
                        gt_alpha_mask=None)
    return camera
