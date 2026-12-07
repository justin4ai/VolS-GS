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

import math
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from diff_gaussian_rasterization_light import GaussianRasterizationSettings, GaussianRasterizer
from gsplat import rasterization

from scene.gaussian_model import GaussianModel
from utils.cuda_graph import GraphedFunction
from utils.general_utils import normalize, positional_encoding
from utils.graphics_utils import fov2focal, getProjectionMatrix, look_at


def _activate(pc : GaussianModel):
    return SimpleNamespace(
        xyz=pc.get_xyz,
        xyz_enc=positional_encoding(pc.get_xyz, 4),
        opacity=pc.get_opacity,
        scaling=pc.get_scaling,
        rotation=pc.get_rotation,
        kd=pc.get_kd,
        ks=pc.get_ks,
        ksss=pc.get_ksss,
        alpha_asg=pc.get_alpha_asg,
        neural_material=pc.get_neural_material,
        local_axis=pc.get_local_axis,
        asg_scales=pc.asg_func.get_asg_lam_miu,
        asg_sigmas=pc.asg_func.get_asg_sigma,
        asg_axises=pc.asg_func.get_asg_axis,
        center=pc.get_xyz.mean(dim=0).detach().cpu().numpy(),
    )


class RenderCache:
    def __init__(self, pc : GaussianModel):
        self.attributes = _activate(pc)
        self.surface = GraphedFunction(partial(_surface_terms, pc, self.attributes))
        self.compose = GraphedFunction(partial(_compose, pc, self.attributes))


def _light_visibility(camera, g, light_pos, bg_color, is_train):
    light_np = light_pos[0].detach().cpu().numpy()
    camera_np = camera.camera_center.detach().cpu().numpy()

    # calculate the fov for shadow splatting
    f_scale_ratio = np.sqrt(np.sum(light_np * light_np) / np.sum(camera_np * camera_np))
    tanfovx = math.tan(camera.FoVx * 0.5) / f_scale_ratio
    tanfovy = math.tan(camera.FoVy * 0.5) / f_scale_ratio

    # calculate the project matrix of shadow splatting
    world_view = torch.tensor(look_at(light_np, g.center, up_dir=np.array([0, 0, 1])),
                              device="cuda", dtype=torch.float32)
    projection = getProjectionMatrix(znear=camera.znear, zfar=camera.zfar,
                                     fovX=2 * math.atan(tanfovx),
                                     fovY=2 * math.atan(tanfovy)).transpose(0, 1).cuda()
    rasterizer = GaussianRasterizer(raster_settings=GaussianRasterizationSettings(
        image_height=camera.image_height,
        image_width=camera.image_width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color[:3],
        scale_modifier=1.0,
        viewmatrix=world_view,
        projmatrix=world_view @ projection,
        sh_degree=0,
        campos=light_pos[0],
        prefiltered=False,
        debug=False,
    ))
    weight = torch.zeros(g.xyz.shape[0], device="cuda")
    _, out_weight, _, visibility = rasterizer(
        means3D=g.xyz,
        means2D=torch.zeros_like(g.xyz),
        shs=None,
        colors_precomp=torch.zeros((2, 3), device="cuda"),
        opacities=g.opacity,
        scales=g.scaling,
        rotations=g.rotation,
        cov3D_precomp=None,
        non_trans=weight,
        offset=0.015,
        thres=4,
        is_train=is_train)
    return (visibility / weight.clamp_min(1e-6))[:, None], out_weight


def _cosine(normal, wi, a=0.01):
    offset = a * (1. - 1 / math.e)
    return (F.elu((normal * wi).sum(-1, keepdim=True), alpha=a) + offset) / (1. + offset)


def _surface_terms(pc, g, camera_center, light_pos, disable_specular=False):
    wo = F.normalize(camera_center - g.xyz, dim=-1, eps=1e-8)
    to_light = light_pos - g.xyz
    falloff = 1.0 / (to_light ** 2).sum(-1, keepdim=True)
    wi = to_light * torch.sqrt(falloff)
    normal = g.local_axis[:, :, 2]

    diffuse = g.kd / math.pi * _cosine(normal, wi) * falloff
    if disable_specular:
        specular = torch.zeros_like(diffuse)
    else:
        wi_local = torch.einsum('Ki,Kij->Kj', wi, g.local_axis)
        wo_local = torch.einsum('Ki,Kij->Kj', wo, g.local_axis)
        specular = g.ks * pc.asg_func(wi_local, wo_local, g.alpha_asg,
                                      g.asg_scales, g.asg_sigmas, g.asg_axises) * falloff

    features = torch.cat([
        positional_encoding(normalize(wi), 4),
        positional_encoding(normalize(wo), 4),
        g.xyz_enc,
        normal,
        g.neural_material,
    ], dim=-1)
    return wi, wo, normal, diffuse, specular, features


def _compose(pc, g, wi, visibility, diffuse, specular, sss, T_light, T_view,
             disable_scatter=False, disable_shadow=False):
    direct = diffuse + specular
    sss_mean = sss.detach().mean(-1, keepdim=True)
    direct_mean = direct.detach().mean(-1, keepdim=True)
    hint = torch.cat([
        visibility,
        T_light,
        T_view,
        torch.log1p(sss_mean / direct_mean.clamp_min(1e-8)).clamp(0.0, 6.0),
        (sss.detach()[:, 0:1] / sss_mean.clamp_min(1e-12)).clamp(0.0, 4.0),
    ], dim=-1)
    shadow = pc.shadow_mlp(wi, g.xyz, g.neural_material, hint)

    scatter = torch.zeros_like(diffuse) if disable_scatter else g.ksss * sss
    color = (direct if disable_shadow else direct * shadow) + scatter
    return torch.cat([color, diffuse, specular, scatter, shadow], dim=-1)


def render(viewpoint_camera, pc : GaussianModel, bg_color : torch.Tensor,
           disable_specular=False, disable_scatter=False, disable_shadow=False,
           is_train=False, cache : RenderCache = None):
    if cache is not None:
        g, surface, compose = cache.attributes, cache.surface, cache.compose
    else:
        g = _activate(pc)
        surface = partial(_surface_terms, pc, g, disable_specular=disable_specular)
        compose = partial(_compose, pc, g, disable_scatter=disable_scatter, disable_shadow=disable_shadow)
    light_pos = viewpoint_camera.pl_pos

    with torch.no_grad():
        visibility, out_weight = _light_visibility(viewpoint_camera, g, light_pos, bg_color, is_train)

    wi, wo, normal, diffuse, specular, features = surface(viewpoint_camera.camera_center, light_pos)
    sss, T_light, T_view = pc.volumetric_sss(features, g.xyz, normal, wo, g.scaling, light_pos)
    colors = compose(wi, visibility, diffuse, specular, sss, T_light, T_view)

    width, height = viewpoint_camera.image_width, viewpoint_camera.image_height
    K = torch.tensor([[fov2focal(viewpoint_camera.FoVx, width), 0, viewpoint_camera.cx],
                      [0, fov2focal(viewpoint_camera.FoVy, height), viewpoint_camera.cy],
                      [0., 0., 1.]], device="cuda")
    image, alpha, meta = rasterization(
        means=g.xyz,
        quats=g.rotation,
        scales=g.scaling,
        opacities=g.opacity.squeeze(-1),
        colors=colors,
        viewmats=viewpoint_camera.world_view_transform.transpose(0, 1)[None],
        Ks=K[None],
        width=width,
        height=height,
        near_plane=viewpoint_camera.znear,
        far_plane=viewpoint_camera.zfar,
        eps2d=0.3,
        sh_degree=None,
        packed=False,
        backgrounds=bg_color[None])
    if meta["means2d"].requires_grad:
        meta["means2d"].retain_grad()

    image = image[0].permute(2, 0, 1)
    radii = meta["radii"].squeeze(0)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": image[0:3],
            "diffuse": image[3:6],
            "specular": image[6:9],
            "scatter": image[9:12],
            "shadow": image[12:13],
            "alpha": alpha[0].permute(2, 0, 1),
            "viewspace_points": meta["means2d"],
            "visibility_filter": radii > 0,
            "radii": radii,
            "out_weight": out_weight}
