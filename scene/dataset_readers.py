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

import json
import os
from pathlib import Path
from typing import NamedTuple

import cv2
import imageio
import numpy as np
import pyexr
from PIL import Image
from plyfile import PlyData, PlyElement
from tqdm import tqdm

from scene.gaussian_model import BasicPointCloud
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal, rgb_to_srgb
from utils.sh_utils import SH2RGB


class CameraInfo(NamedTuple):
    """One loaded view: pose, intrinsics, image and the optional per-pixel priors."""
    uid: int
    R: np.array
    T: np.array
    K: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    mask: np.array
    base_color: np.array
    roughness: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    metallic: np.array = None
    depth: np.array = None
    normal: np.array = None
    envmap_path: str = None
    light_mask: np.array = None


class SceneInfo(NamedTuple):
    """A loaded scene: initial point cloud, cameras, normalization and optional mesh path."""
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str
    mesh_path: str = None


def getNerfppNorm(cam_info):
    """NeRF++ normalization: translation to the mean camera center and bounding radius."""

    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []
    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1
    translate = -center
    return {"translate": translate, "radius": radius}


def fetchPly(path):
    """Read a PLY into a `BasicPointCloud`; random colors and normals if missing."""
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    try:
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
        normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    except:
        print('Load Ply color and normals failed, random init')
        colors = np.random.rand(*positions.shape) / 255.0
        normals = np.random.rand(*positions.shape)
        normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    """Write a PLY with positions, zero normals and RGB colors."""
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def load_img_rgb(path):
    """Load an RGB image in [0, 1]; linear EXR images are converted to sRGB."""
    if path.endswith(".exr"):
        exr_file = pyexr.open(path)
        img = exr_file.get()
        img[..., 0:3] = rgb_to_srgb(img[..., 0:3])
    else:
        img = imageio.imread(path)
        img = img / 255
    return img


def load_mask_bool(mask_file):
    """Load a single-channel mask as a float array with nonzero pixels set to 1."""
    mask = imageio.imread(mask_file, mode='L')
    mask = mask.astype(np.float32)
    mask[mask > 0.5] = 1.0
    return mask


def warn_missing_priors(cam_infos, path):
    """Warn when training views come without material priors, which are then left out of the losses."""
    for field, folder in (("base_color", "albedo_prior"), ("roughness", "roughness_prior"), ("metallic", "metallic_prior")):
        missing = sum(getattr(c, field) is None for c in cam_infos)
        if missing:
            print(f"[Warning] {missing}/{len(cam_infos)} training views have no `{folder}/` image in {path}; "
                  "their material prior is not used.")


def readCamerasFromTransforms5(path, transformsfile, white_background, extension=".jpg", debug=False):
    """Read the cameras of a ScanNet++ / Replica style transforms file.

    Optional folders next to the image folder (`rgb/` or `results/`), same file names:
    `masks/`, `albedo_prior/`, `roughness_prior/`, `metallic_prior/` (material priors),
    `depth/*.npy`, `light_masks/` (emitter masks), `mirror_masks/`.
    """
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)

        fl_x = contents.get("fl_x")
        fl_y = contents.get("fl_y")
        cx = contents.get("cx")
        cy = contents.get("cy")
        W = contents.get("w")
        H = contents.get("h")

        # FOV from the intrinsics, else `camera_angle_x`, else about 40 degrees.
        if fl_x is not None and W is not None:
            fovx = 2 * np.arctan(W / (2 * fl_x))
            fovy = 2 * np.arctan(H / (2 * fl_y))
        elif "camera_angle_x" in contents:
            fovx = contents["camera_angle_x"]
        else:
            print("[Warning] No focal length or camera angle found. Using default FOV.")
            fovx = 0.691111207

        frames = contents["frames"]
        for idx, frame in enumerate(tqdm(frames)):
            file_path_str = frame["file_path"]

            if os.path.splitext(file_path_str)[1] != "":
                full_image_path = os.path.join(path, file_path_str)
            else:
                full_image_path = os.path.join(path, file_path_str + extension)

            # Sibling folders: ScanNet++ frames live under `rgb/`, Replica frames under `results/`.
            image_path = full_image_path
            if f"{os.sep}rgb{os.sep}" in image_path:
                img_dir_token = f"{os.sep}rgb{os.sep}"
                sibling = lambda name: image_path.replace(img_dir_token, f"{os.sep}{name}{os.sep}")
            else:
                sibling = lambda name: image_path.replace("results", name)
            mask_path = sibling("masks")
            albedo_path = sibling("albedo_prior")
            roughness_path = sibling("roughness_prior")
            metallic_path = sibling("metallic_prior")
            depth_path = sibling("depth").replace(extension, ".npy")
            light_mask_path = sibling("light_masks")
            mirror_mask_path = sibling("mirror_masks")

            image_name = Path(image_path).stem

            c2w = np.array(frame["transform_matrix"])
            if c2w.shape == (3, 4):
                c2w = np.vstack([c2w, np.array([0, 0, 0, 1])])

            # OpenGL (y up, z back) to OpenCV (y down, z forward) camera axes.
            c2w[:3, 1:3] *= -1

            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])
            T = w2c[:3, 3]

            if os.path.exists(image_path):
                image = load_img_rgb(image_path)
            else:
                print(f"[Warning] Image not found: {image_path}")
                continue

            if os.path.exists(mask_path):
                mask = load_mask_bool(mask_path).astype(np.float32)
            else:
                mask = np.ones((image.shape[0], image.shape[1]), dtype=np.float32)

            # Mirror pixels are treated as background.
            if os.path.exists(mirror_mask_path):
                mirror_mask = load_mask_bool(mirror_mask_path).astype(np.float32)
                if mirror_mask.shape[:2] != mask.shape[:2]:
                    mirror_mask = cv2.resize(mirror_mask, (mask.shape[1], mask.shape[0]),
                                             interpolation=cv2.INTER_NEAREST)
                mask = mask * (1.0 - mirror_mask)
            else:
                mirror_mask = None

            if os.path.exists(albedo_path):
                albedo = imageio.imread(albedo_path) / 255.0
                albedo = cv2.resize(albedo, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                albedo = None
            if os.path.exists(roughness_path):
                roughness = imageio.imread(roughness_path) / 255.0
                roughness = cv2.resize(roughness, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                roughness = None
            if os.path.exists(metallic_path):
                metallic = imageio.imread(metallic_path) / 255.0
                metallic = cv2.resize(metallic, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                metallic = None

            bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])

            arr = image[..., :3] * mask[..., None] + bg * (1 - mask[..., None])
            image = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")

            if albedo is not None:
                albedo = albedo[..., :3] * mask[..., None]
                albedo = Image.fromarray(np.array(albedo * 255.0, dtype=np.uint8), "RGB")

            if roughness is not None:
                if roughness.ndim == 3:
                    roughness = roughness[..., 0]
                roughness = roughness[..., None] * mask[..., None]
                roughness = Image.fromarray(np.array(roughness[..., 0] * 255.0, dtype=np.uint8), "L")

            if metallic is not None:
                if metallic.ndim == 3:
                    metallic = metallic[..., 0]
                metallic = metallic[..., None] * mask[..., None]
                metallic = Image.fromarray(np.array(metallic[..., 0] * 255.0, dtype=np.uint8), "L")

            if os.path.exists(depth_path):
                depth = np.load(depth_path)
                # Nearest resize keeps metric depth values unblended.
                if depth.shape[:2] != mask.shape[:2]:
                    depth = cv2.resize(depth, (mask.shape[1], mask.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)
                depth = depth[..., None] * mask[..., None]
            else:
                depth = None

            # Optional binary emitter mask (1 = emitter pixel) for emitter initialization.
            if os.path.exists(light_mask_path):
                light_mask = load_mask_bool(light_mask_path).astype(np.float32)
                if light_mask.shape[:2] != mask.shape[:2]:
                    light_mask = cv2.resize(light_mask, (mask.shape[1], mask.shape[0]),
                                            interpolation=cv2.INTER_NEAREST)
                # No emitters are initialized inside mirrors.
                if mirror_mask is not None:
                    light_mask = light_mask * (1.0 - mirror_mask)
            else:
                light_mask = None

            width_img, height_img = image.size

            # Missing intrinsics default to a centered principal point and the FOV focal.
            cx_val = cx if cx is not None else width_img / 2.0
            cy_val = cy if cy is not None else height_img / 2.0
            fl_x_val = fl_x if fl_x is not None else fov2focal(fovx, width_img)
            fl_y_val = fl_y if fl_y is not None else fl_x_val

            K = np.array([
                [fl_x_val, 0, cx_val],
                [0, fl_y_val, cy_val],
                [0, 0, 1],
            ])

            FovX = focal2fov(fl_x_val, width_img)
            FovY = focal2fov(fl_y_val, height_img)

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, K=K, FovY=FovY, FovX=FovX, image=image, mask=mask,
                                        base_color=albedo, roughness=roughness, metallic=metallic,
                                        depth=depth, normal=None,
                                        image_path=image_path, image_name=image_name,
                                        width=width_img, height=height_img, light_mask=light_mask))
    return cam_infos


def readRealIndoorInfo(path, white_background, eval, debug=False):
    """Load a ScanNet++ / Replica style scene (`transforms_{train,test}.json`, `points3d.ply`, optional mesh)."""
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms5(path, "transforms_train.json", white_background, ".jpg", debug=debug)
    warn_missing_priors(train_cam_infos, path)
    if eval:
        print("Reading Test Transforms")
        test_cam_infos = readCamerasFromTransforms5(path, "transforms_test.json", white_background, ".jpg", debug=debug)
    else:
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        storePly(ply_path, xyz, SH2RGB(shs) * 255)

    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    # Optional scene mesh for the ray tracer: `scene.obj`, else `scene.ply`.
    mesh_path = None
    for candidate in ("scene.obj", "scene.ply"):
        cp = os.path.join(path, candidate)
        if os.path.exists(cp):
            mesh_path = cp
            break

    return SceneInfo(point_cloud=pcd,
                     train_cameras=train_cam_infos,
                     test_cameras=test_cam_infos,
                     nerf_normalization=nerf_normalization,
                     ply_path=ply_path,
                     mesh_path=mesh_path)


def readCamerasFromTransforms6(path, transformsfile, white_background, extension=".png", debug=False):
    """Read the cameras of a Hypersim / FIPT style transforms file.

    Optional folders next to the image folder (e.g. `rgb/`, `Image/`), same file names:
    `masks/`, `albedo_prior/`, `roughness_prior/`, `metallic_prior/` (material priors), `normal/`,
    `depth/*.npy`, `light_masks/` (emitter masks), `mirror_masks/`.
    """
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)

        fl_x = contents.get("fl_x")
        fl_y = contents.get("fl_y")
        cx = contents.get("cx")
        cy = contents.get("cy")
        W = contents.get("w")
        H = contents.get("h")

        if fl_x is not None and W is not None:
            fovx = 2 * np.arctan(W / (2 * fl_x))
            fovy = 2 * np.arctan(H / (2 * fl_y))
        elif "camera_angle_x" in contents:
            fovx = contents["camera_angle_x"]
        else:
            print("[Warning] No focal length or camera angle found. Using default FOV.")
            fovx = 0.691111207

        frames = contents["frames"]
        for idx, frame in enumerate(tqdm(frames)):
            file_path_str = frame["file_path"]

            if os.path.splitext(file_path_str)[1] != "":
                full_image_path = os.path.join(path, file_path_str)
            else:
                full_image_path = os.path.join(path, file_path_str + extension)

            image_path = full_image_path
            # Sibling folders sit next to the image folder, whatever its name.
            if os.path.dirname(file_path_str):
                _img_base = os.path.dirname(os.path.dirname(image_path))
                _img_file = os.path.basename(image_path)

                def _sibling(name, _b=_img_base, _f=_img_file):
                    return os.path.join(_b, name, _f)
            else:
                def _sibling(name, _p=image_path):
                    return _p.replace("rgb", name)
            mask_path = _sibling("masks")
            albedo_path = _sibling("albedo_prior")
            roughness_path = _sibling("roughness_prior")
            metallic_path = _sibling("metallic_prior")
            normal_path = _sibling("normal")
            depth_path = _sibling("depth").replace(extension, ".npy")
            light_mask_path = _sibling("light_masks")
            mirror_mask_path = _sibling("mirror_masks")

            image_name = Path(image_path).stem

            c2w = np.array(frame["transform_matrix"])
            if c2w.shape == (3, 4):
                c2w = np.vstack([c2w, np.array([0, 0, 0, 1])])

            # OpenGL (y up, z back) to OpenCV (y down, z forward) camera axes.
            c2w[:3, 1:3] *= -1

            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])
            T = w2c[:3, 3]

            if os.path.exists(image_path):
                image = load_img_rgb(image_path)
            else:
                print(f"[Warning] Image not found: {image_path}")
                continue

            if os.path.exists(mask_path):
                mask = load_mask_bool(mask_path).astype(np.float32)
            else:
                mask = np.ones((image.shape[0], image.shape[1]), dtype=np.float32)

            # Mirror pixels are treated as background.
            if os.path.exists(mirror_mask_path):
                mirror_mask = load_mask_bool(mirror_mask_path).astype(np.float32)
                if mirror_mask.shape[:2] != mask.shape[:2]:
                    mirror_mask = cv2.resize(mirror_mask, (mask.shape[1], mask.shape[0]),
                                             interpolation=cv2.INTER_NEAREST)
                mask = mask * (1.0 - mirror_mask)
            else:
                mirror_mask = None

            if os.path.exists(albedo_path):
                albedo = imageio.imread(albedo_path) / 255.0
                albedo = cv2.resize(albedo, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                albedo = None
            if os.path.exists(roughness_path):
                roughness = imageio.imread(roughness_path) / 255.0
                roughness = cv2.resize(roughness, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                roughness = None
            if os.path.exists(metallic_path):
                metallic = imageio.imread(metallic_path) / 255.0
                metallic = cv2.resize(metallic, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                metallic = None
            if os.path.exists(normal_path):
                normal = imageio.imread(normal_path) / 255.0
                normal = cv2.resize(normal, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                normal = None

            bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])

            arr = image[..., :3] * mask[..., None] + bg * (1 - mask[..., None])
            image = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")

            if albedo is not None:
                albedo = albedo[..., :3] * mask[..., None]
                albedo = Image.fromarray(np.array(albedo * 255.0, dtype=np.uint8), "RGB")

            if roughness is not None:
                if roughness.ndim == 3:
                    roughness = roughness[..., 0]
                roughness = roughness[..., None] * mask[..., None]
                roughness = Image.fromarray(np.array(roughness[..., 0] * 255.0, dtype=np.uint8), "L")

            if metallic is not None:
                if metallic.ndim == 3:
                    metallic = metallic[..., 0]
                metallic = metallic[..., None] * mask[..., None]
                metallic = Image.fromarray(np.array(metallic[..., 0] * 255.0, dtype=np.uint8), "L")

            if normal is not None:
                normal = normal[..., :3] * mask[..., None]
                normal = Image.fromarray(np.array(normal * 255.0, dtype=np.uint8), "RGB")

            if os.path.exists(depth_path):
                depth = np.load(depth_path)
                # Nearest resize keeps metric depth values unblended.
                if depth.shape[:2] != mask.shape[:2]:
                    depth = cv2.resize(depth, (mask.shape[1], mask.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)
                depth = depth[..., None] * mask[..., None]
            else:
                depth = None

            # Optional binary emitter mask (1 = emitter pixel) for emitter initialization.
            if os.path.exists(light_mask_path):
                light_mask = load_mask_bool(light_mask_path).astype(np.float32)
                if light_mask.shape[:2] != mask.shape[:2]:
                    light_mask = cv2.resize(light_mask, (mask.shape[1], mask.shape[0]),
                                            interpolation=cv2.INTER_NEAREST)
                # No emitters are initialized inside mirrors.
                if mirror_mask is not None:
                    light_mask = light_mask * (1.0 - mirror_mask)
            else:
                light_mask = None

            width_img, height_img = image.size

            cx_val = cx if cx is not None else width_img / 2.0
            cy_val = cy if cy is not None else height_img / 2.0
            fl_x_val = fl_x if fl_x is not None else fov2focal(fovx, width_img)
            fl_y_val = fl_y if fl_y is not None else fl_x_val

            K = np.array([
                [fl_x_val, 0, cx_val],
                [0, fl_y_val, cy_val],
                [0, 0, 1],
            ])

            FovX = focal2fov(fl_x_val, width_img)
            FovY = focal2fov(fl_y_val, height_img)

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, K=K, FovY=FovY, FovX=FovX, image=image, mask=mask,
                                        base_color=albedo, roughness=roughness, metallic=metallic,
                                        depth=depth, normal=normal,
                                        image_path=image_path, image_name=image_name,
                                        width=width_img, height=height_img, light_mask=light_mask))
    return cam_infos


def readSyntheticIndoorInfo(path, white_background, eval, debug=False):
    """Load a Hypersim / FIPT style scene (`transforms_{train,test}.json`, `points3d.ply`, optional mesh)."""
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms6(path, "transforms_train.json", white_background, ".png", debug=debug)
    warn_missing_priors(train_cam_infos, path)
    if eval:
        print("Reading Test Transforms")
        test_cam_infos = readCamerasFromTransforms6(path, "transforms_test.json", white_background, ".png", debug=debug)
    else:
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        storePly(ply_path, xyz, SH2RGB(shs) * 255)

    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    # Optional scene mesh for the ray tracer: `scene.obj`, else `scene.ply`.
    mesh_path = None
    for candidate in ("scene.obj", "scene.ply"):
        cp = os.path.join(path, candidate)
        if os.path.exists(cp):
            mesh_path = cp
            break

    return SceneInfo(point_cloud=pcd,
                     train_cameras=train_cam_infos,
                     test_cameras=test_cam_infos,
                     nerf_normalization=nerf_normalization,
                     ply_path=ply_path,
                     mesh_path=mesh_path)


sceneLoadTypeCallbacks = {
    "RealIndoor": readRealIndoorInfo,
    "SyntheticIndoor": readSyntheticIndoorInfo,
}
