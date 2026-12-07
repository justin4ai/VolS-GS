#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import random
import shutil

from arguments import ModelParams
from scene.cameras import Camera
from scene.dataset_readers import readSceneInfo
from scene.gaussian_model import GaussianModel
from utils.system_utils import searchForMaxIteration


class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True):
        self.model_path = args.model_path
        self.gaussians = gaussians
        self.loaded_iter = load_iteration
        if load_iteration == -1:
            self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))

        scene_info = readSceneInfo(args.source_path, args.view_num)
        if shuffle:
            random.shuffle(scene_info.train_cameras)
            random.shuffle(scene_info.test_cameras)
        self.cameras_extent = scene_info.radius
        self.train_cameras = [Camera(info, args.data_device) for info in scene_info.train_cameras]
        self.test_cameras = [Camera(info, args.data_device) for info in scene_info.test_cameras]

        if self.loaded_iter:
            print("Loading trained model at iteration {}".format(self.loaded_iter))
            self.gaussians.load_ply(os.path.join(self.model_path, "point_cloud",
                                                 "iteration_" + str(self.loaded_iter), "point_cloud.ply"))
        else:
            shutil.copyfile(scene_info.ply_path, os.path.join(self.model_path, "input.ply"))
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)

    def save(self, iteration):
        self.gaussians.save_ply(os.path.join(self.model_path, "point_cloud",
                                             "iteration_{}".format(iteration), "point_cloud.ply"))

    def getTrainCameras(self):
        return self.train_cameras

    def getTestCameras(self):
        return self.test_cameras
