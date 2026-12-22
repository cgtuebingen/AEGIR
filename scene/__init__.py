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
import random

from arguments import ModelParams
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.system_utils import searchForMaxIteration


class Scene:
    """Loads a dataset, builds the train/test camera lists and initializes or reloads the `GaussianModel`."""

    gaussians: GaussianModel

    def __init__(self, args: ModelParams, gaussians: GaussianModel, load_iteration=None,
                 shuffle=True, resolution_scales=[1.0], skip_train=False, skip_test=False):
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print(f"Loading trained model at iteration {self.loaded_iter}")

        self.train_cameras = {}
        self.test_cameras = {}

        if not os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            raise FileNotFoundError(f"transforms_train.json not found in {args.source_path}")
        readers = {"hypersim": "SyntheticIndoor", "scannetpp": "RealIndoor"}
        if getattr(args, "dataset", "") not in readers:
            raise ValueError('--dataset must be "hypersim" (Hypersim / FIPT layout) or '
                             '"scannetpp" (ScanNet++ / Replica layout)')
        scene_info = sceneLoadTypeCallbacks[readers[args.dataset]](args.source_path, args.white_background, args.eval)

        # First run: copy the input point cloud and dump the cameras to JSON.
        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, \
                 open(os.path.join(self.model_path, "input.ply"), 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            if not skip_train:
                print("Loading Training Cameras")
                self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            if not skip_test:
                print("Loading Test Cameras")
                self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                 "point_cloud",
                                                 f"iteration_{self.loaded_iter}",
                                                 "point_cloud.ply"))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, args)

        # `--mesh_path` overrides the mesh found by the reader (which may be None).
        cli_mesh_path = getattr(args, "mesh_path", "") or ""
        self.mesh_path = cli_mesh_path if cli_mesh_path else scene_info.mesh_path

    def save(self, iteration):
        """Write the Gaussians to `point_cloud/iteration_<iteration>/point_cloud.ply`."""
        point_cloud_path = os.path.join(self.model_path, f"point_cloud/iteration_{iteration}")
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
