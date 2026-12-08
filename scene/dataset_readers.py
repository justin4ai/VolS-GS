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

import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from tqdm import tqdm

from utils.graphics_utils import BasicPointCloud, focal2fov, getWorld2View


class CameraInfo(NamedTuple):
    R: np.array
    T: np.array
    FovY: float
    FovX: float
    cx: float
    cy: float
    image: np.array
    image_name: str
    pl_pos: np.array


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    radius: float
    ply_path: str


def getSceneRadius(cam_infos):
    centers = np.stack([np.linalg.inv(getWorld2View(cam.R, cam.T))[:3, 3] for cam in cam_infos])
    return np.linalg.norm(centers - centers.mean(axis=0, keepdims=True), axis=1).max() * 1.1


def fetchPly(path):
    vertices = PlyData.read(path)['vertex']
    return BasicPointCloud(points=np.vstack([vertices['x'], vertices['y'], vertices['z']]).T)


def storePly(path, xyz):
    elements = np.empty(xyz.shape[0], dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
    elements['x'], elements['y'], elements['z'] = xyz.T
    PlyData([PlyElement.describe(elements, 'vertex')]).write(path)


def readCamerasFromTransforms(path, transformsfile, view_num):
    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)

    frames = contents["frames"]
    if view_num > 0 and len(frames) > view_num:
        step = len(frames) / float(view_num)
        frames = [frames[int(i * step)] for i in range(view_num)]

    cam_infos = []
    for frame in tqdm(frames):
        # NeRF 'transform_matrix' is a camera-to-world transform
        c2w = np.array(frame["transform_matrix"])
        # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
        c2w[:3, 1:3] *= -1

        # get the world-to-camera transform and set R, T
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])  # R is stored transposed due to 'glm' in CUDA code
        T = w2c[:3, 3]

        image = np.array(Image.open(os.path.join(path, frame["file_path"] + ".png")).convert("RGBA")) / 255.0
        image[:, :, :3] *= image[:, :, 3:4]
        image = (image * 255.0).astype(np.uint8)

        cx, cy, fx, fy = frame.get("camera_intrinsics", contents.get("camera_intrinsics"))
        cam_infos.append(CameraInfo(R=R, T=T, FovY=focal2fov(fy, image.shape[0]), FovX=focal2fov(fx, image.shape[1]),
                                    cx=cx, cy=cy, image=image, image_name=Path(frame["file_path"]).stem,
                                    pl_pos=frame["pl_pos"]))
    return cam_infos


def readSceneInfo(path, view_num):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", view_num)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", view_num)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        storePly(ply_path, np.random.random((num_pts, 3)) * 1.0 - 0.5)

    return SceneInfo(point_cloud=fetchPly(ply_path),
                     train_cameras=train_cam_infos,
                     test_cameras=test_cam_infos,
                     radius=getSceneRadius(train_cam_infos),
                     ply_path=ply_path)
