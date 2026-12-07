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

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from torch import nn

from scene.mixture_ASG import Mixture_of_ASG
from scene.shadow_mlp import ShadowMLP
from scene.volumetric_sss import VolumetricSSS
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.graphics_utils import BasicPointCloud


class GaussianModel:
    ATTRIBUTES = ("xyz", "opacity", "scaling", "rotation", "kd", "ks", "ksss",
                  "alpha_asg", "local_q", "neural_material")

    def __init__(self, args):
        self.neural_material_size = args.neural_material_size
        self.basis_asg_num = args.basis_asg_num
        self.maximum_gs = args.maximum_gs
        self.asg_func = Mixture_of_ASG(args.basis_asg_num)
        self.shadow_mlp = ShadowMLP(args.shadow_hidden_size, args.shadow_hidden_layers,
                                    args.shadow_frequency, args.neural_material_size).cuda()
        self.volumetric_sss = VolumetricSSS(args.neural_material_size, sigma_max=args.sigma_max,
                                            eta=args.sss_eta, scatter_steps=args.scatter_steps,
                                            rebuild_interval=args.grid_rebuild_interval).cuda()
        self.optimizer = None
        self.spatial_lr_scale = 0

    @property
    def networks(self):
        return {"asg": self.asg_func, "shadow_mlp": self.shadow_mlp, "volumetric_sss": self.volumetric_sss}

    def eval(self):
        for network in self.networks.values():
            network.eval()

    def capture(self):
        return {
            "attributes": {name: getattr(self, "_" + name) for name in self.ATTRIBUTES},
            "networks": {name: network.state_dict() for name, network in self.networks.items()},
            "optimizer": self.optimizer.state_dict(),
            "spatial_lr_scale": self.spatial_lr_scale,
            "densification": (self.max_radii2D, self.xyz_gradient_accum, self.out_weights_accum, self.denom),
        }

    def load_networks(self, state):
        for name, network in self.networks.items():
            network.load_state_dict(state["networks"][name])

    def restore(self, state, training_args):
        self._set_attributes(state["attributes"])
        self.load_networks(state)
        self.spatial_lr_scale = state["spatial_lr_scale"]
        self.training_setup(training_args)
        self.optimizer.load_state_dict(state["optimizer"])
        self.max_radii2D, self.xyz_gradient_accum, self.out_weights_accum, self.denom = state["densification"]

    def _set_attributes(self, tensors):
        for name, tensor in tensors.items():
            setattr(self, "_" + name, nn.Parameter(tensor.detach().clone().requires_grad_(True)))

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return nn.functional.normalize(self._rotation)

    @property
    def get_kd(self):
        return nn.functional.softplus(self._kd)

    @property
    def get_ks(self):
        return nn.functional.softplus(self._ks)

    @property
    def get_ksss(self):
        return nn.functional.softplus(self._ksss)

    @property
    def get_alpha_asg(self):
        return nn.functional.softplus(self._alpha_asg)

    @property
    def get_local_axis(self):
        return build_rotation(self._local_q) # (K, 3, 3)

    @property
    def get_neural_material(self):
        return self._neural_material

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        xyz = torch.tensor(np.asarray(pcd.points)).float().cuda()
        n = xyz.shape[0]
        print("Number of points at initialisation : ", n)

        dist2 = torch.clamp_min(distCUDA2(xyz), 0.0000001)
        identity = torch.zeros((n, 4), device="cuda")
        identity[:, 0] = 1
        self._set_attributes({
            "xyz": xyz,
            "opacity": inverse_sigmoid(0.1 * torch.ones((n, 1), device="cuda")),
            "scaling": torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3),
            "rotation": identity,
            "kd": torch.full((n, 3), 0.5, device="cuda"),
            "ks": torch.full((n, 3), 0.5, device="cuda"),
            "ksss": torch.full((n, 3), 0.5, device="cuda"),
            "alpha_asg": torch.zeros((n, self.basis_asg_num), device="cuda"),
            "local_q": identity,
            "neural_material": torch.ones((n, self.neural_material_size), device="cuda"),
        })

    def _reset_densification_stats(self):
        n = self.get_xyz.shape[0]
        self.xyz_gradient_accum = torch.zeros((n, 1), device="cuda")
        self.out_weights_accum = torch.zeros((n, 1), device="cuda")
        self.denom = torch.zeros((n, 1), device="cuda")
        self.max_radii2D = torch.zeros((n), device="cuda")

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self._reset_densification_stats()

        lrs = {
            "xyz": training_args.position_lr_init * self.spatial_lr_scale,
            "opacity": training_args.opacity_lr,
            "scaling": training_args.scaling_lr,
            "rotation": training_args.rotation_lr,
            "kd": training_args.kd_lr,
            "ks": training_args.ks_lr,
            "ksss": training_args.ksss_lr,
            "alpha_asg": training_args.asg_lr_init,
            "local_q": training_args.local_q_lr_init,
            "neural_material": training_args.shadow_mlp_lr_init,
        }
        groups = [{"params": [getattr(self, "_" + name)], "lr": lrs[name], "name": name} for name in self.ATTRIBUTES]
        groups += [
            {"params": self.asg_func.parameters(), "lr": training_args.asg_lr_init, "name": "asg"},
            {"params": self.shadow_mlp.parameters(), "lr": training_args.shadow_mlp_lr_init, "name": "shadow_mlp"},
            {"params": self.volumetric_sss.parameters(), "lr": training_args.scatter_lr_init, "name": "volumetric_sss"},
        ]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)

        def schedule(prefix, scale=1.0):
            return get_expon_lr_func(lr_init=getattr(training_args, prefix + "_lr_init") * scale,
                                     lr_final=getattr(training_args, prefix + "_lr_final") * scale,
                                     lr_delay_mult=getattr(training_args, prefix + "_lr_delay_mult"),
                                     max_steps=getattr(training_args, prefix + "_lr_max_steps"))

        position = schedule("position", self.spatial_lr_scale), 0
        asg = schedule("asg"), training_args.asg_lr_freeze_step
        local_q = schedule("local_q"), training_args.local_q_lr_freeze_step
        shadow_mlp = schedule("shadow_mlp"), training_args.shadow_mlp_lr_freeze_step
        scatter = schedule("scatter"), training_args.scatter_lr_freeze_step
        self.schedulers = {"xyz": position, "alpha_asg": asg, "asg": asg, "local_q": local_q,
                           "neural_material": shadow_mlp, "shadow_mlp": shadow_mlp, "volumetric_sss": scatter}

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for group in self.optimizer.param_groups:
            if group["name"] in self.schedulers:
                schedule, freeze_step = self.schedulers[group["name"]]
                group["lr"] = schedule(max(0, iteration - freeze_step))

    def save_ply(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        columns = {}
        for name in self.ATTRIBUTES:
            values = getattr(self, "_" + name).detach().cpu().numpy()
            for i in range(values.shape[1]):
                columns["xyz"[i] if name == "xyz" else "{}_{}".format(name, i)] = values[:, i]
        elements = np.empty(self.get_xyz.shape[0], dtype=[(name, "f4") for name in columns])
        for name, values in columns.items():
            elements[name] = values
        PlyData([PlyElement.describe(elements, "vertex")]).write(path)

    def load_ply(self, path):
        vertex = PlyData.read(path)["vertex"]
        names = [p.name for p in vertex.properties]
        tensors = {}
        for attribute in self.ATTRIBUTES:
            if attribute == "xyz":
                keys = ["x", "y", "z"]
            else:
                keys = [name for name in names if name.rsplit("_", 1)[0] == attribute]
                keys = sorted(keys, key=lambda x: int(x.split("_")[-1]))
            tensors[attribute] = torch.tensor(np.stack([vertex[k] for k in keys], axis=1), dtype=torch.float, device="cuda")
        self._set_attributes(tensors)

    def _replace_parameters(self, fn, state_fn):
        for group in self.optimizer.param_groups:
            name = group["name"]
            if name not in self.ATTRIBUTES:
                continue
            old = group["params"][0]
            state = self.optimizer.state.pop(old, None)
            new = nn.Parameter(fn(name, old.detach()).requires_grad_(True))
            if state is not None:
                state["exp_avg"] = state_fn(name, state["exp_avg"])
                state["exp_avg_sq"] = state_fn(name, state["exp_avg_sq"])
                self.optimizer.state[new] = state
            group["params"][0] = new
            setattr(self, "_" + name, new)

    def reset_opacity(self):
        opacity = inverse_sigmoid(torch.clamp_max(self.get_opacity.detach(), 0.01))
        for group in self.optimizer.param_groups:
            if group["name"] == "opacity":
                state = self.optimizer.state.pop(group["params"][0])
                state["exp_avg"] = torch.zeros_like(opacity)
                state["exp_avg_sq"] = torch.zeros_like(opacity)
                self._opacity = nn.Parameter(opacity.requires_grad_(True))
                group["params"][0] = self._opacity
                self.optimizer.state[self._opacity] = state

    def prune_points(self, mask):
        valid = ~mask
        self._replace_parameters(lambda _, x: x[valid], lambda _, x: x[valid])
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid]
        self.out_weights_accum = self.out_weights_accum[valid]
        self.denom = self.denom[valid]
        self.max_radii2D = self.max_radii2D[valid]

    def _append_points(self, new):
        self._replace_parameters(lambda name, x: torch.cat((x, new[name])),
                                 lambda name, x: torch.cat((x, torch.zeros_like(new[name]))))
        self._reset_densification_stats()

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected = torch.norm(grads, dim=-1) >= grad_threshold
        selected = selected & (self.get_scaling.max(dim=1).values <= self.percent_dense * scene_extent)
        self._append_points({name: getattr(self, "_" + name).detach()[selected] for name in self.ATTRIBUTES})

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected = padded_grad >= grad_threshold
        selected = selected & (self.get_scaling.max(dim=1).values > self.percent_dense * scene_extent)

        new = {name: getattr(self, "_" + name).detach()[selected].repeat(N, 1) for name in self.ATTRIBUTES}
        stds = torch.exp(new["scaling"])
        samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
        new["xyz"] = new["xyz"] + torch.bmm(build_rotation(new["rotation"]), samples.unsqueeze(-1)).squeeze(-1)
        new["scaling"] = torch.log(stds / (0.8 * N))
        self._append_points(new)

        prune_filter = torch.cat((selected, torch.zeros(N * selected.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)
        return prune_filter

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        out_weights = self.out_weights_accum

        self.densify_and_clone(grads, max_grad, extent)
        split_filter = self.densify_and_split(grads, max_grad, extent)

        out_weights = out_weights[~split_filter[:out_weights.shape[0]]].squeeze(-1)
        padded_out_weights = torch.full((self.get_xyz.shape[0],), out_weights.max().item(), device="cuda")
        padded_out_weights[:out_weights.shape[0]] = out_weights

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = prune_mask | big_points_vs | big_points_ws
        n_excess = self.get_xyz.shape[0] - self.maximum_gs
        if n_excess > 0:
            prune_mask[torch.topk(padded_out_weights, n_excess, largest=False).indices] = True
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_points, visibility_filter, radii, width, height, out_weights):
        # Keep track of max radii in image-space for pruning
        self.max_radii2D[visibility_filter] = torch.max(self.max_radii2D[visibility_filter], radii[visibility_filter])
        # Normalize the gradient to [-1, 1] screen size
        grad = viewspace_points.grad.squeeze(0) # [N, 2]
        grad[:, 0] *= width * 0.5
        grad[:, 1] *= height * 0.5
        self.xyz_gradient_accum[visibility_filter] += torch.norm(grad[visibility_filter, :2], dim=-1, keepdim=True)
        self.denom[visibility_filter] += 1
        self.out_weights_accum += out_weights
