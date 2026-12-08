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

import torch

from utils.graphics_utils import getWorld2View


class Camera:
    znear = 0.01
    zfar = 100.0

    def __init__(self, cam_info, data_device):
        self.image_name = cam_info.image_name
        self.FoVx = cam_info.FovX
        self.FoVy = cam_info.FovY
        self.cx = cam_info.cx
        self.cy = cam_info.cy

        image = torch.from_numpy(cam_info.image).permute(2, 0, 1).to(data_device) / 255.0
        self.original_image = image[:3]
        self.gt_alpha = image[3:4]
        self.image_width = image.shape[2]
        self.image_height = image.shape[1]

        self.pl_pos = torch.tensor(cam_info.pl_pos, dtype=torch.float32).unsqueeze(0).cuda()
        self.world_view_transform = torch.tensor(getWorld2View(cam_info.R, cam_info.T)).transpose(0, 1).cuda()
        self.camera_center = self.world_view_transform.inverse()[3, :3]
