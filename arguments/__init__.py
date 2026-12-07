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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            flags = ["--" + key.lstrip("_")]
            if key.startswith("_"):
                flags.append("-" + key[1])
            group.add_argument(*flags, default=None if fill_none else value, type=type(value))

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self._source_path = ""
        self._model_path = ""
        self.data_device = "cpu"
        # input images upper limit
        self.view_num = 2000
        self.shadow_hidden_size = 32
        self.shadow_hidden_layers = 3
        self.shadow_frequency = 4
        # latent size
        self.neural_material_size = 6
        # basis angular Gaussian num
        self.basis_asg_num = 8
        # maximum gaussian number
        self.maximum_gs = 550_000
        self.sigma_max = 25.0
        self.sss_eta = 1.0
        self.scatter_steps = 32
        self.grid_rebuild_interval = 300
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 60_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 50_000

        self.kd_lr = 0.01
        self.ks_lr = 0.01
        self.ksss_lr = 0.01

        self.shadow_start_step = 5_000
        self.scatter_start_step = 9_000
        self.specular_start_step = 16_000
        # ASG is initialized as aniso and freezed for a quick convergence
        self.asg_freeze_step = 22_000
        self.scatter_freeze_step = 13_000
        self.scatter_unfreeze_step = 20_000
        self.gain_freeze_step = 20_000

        self.scatter_lr_freeze_step = 50_000
        self.scatter_lr_init = 0.001
        self.scatter_lr_final = 0.00001
        self.scatter_lr_delay_mult = 0.01
        self.scatter_lr_max_steps = 50_000

        # ASG lr
        self.asg_lr_freeze_step = 40_000
        self.asg_lr_init = 0.01
        self.asg_lr_final = 0.0001
        self.asg_lr_delay_mult = 0.01
        self.asg_lr_max_steps = 50_000

        # local frame lr
        self.local_q_lr_freeze_step = 40_000
        self.local_q_lr_init = 0.01
        self.local_q_lr_final = 0.0001
        self.local_q_lr_delay_mult = 0.01
        self.local_q_lr_max_steps = 50_000

        # latent and MLP lr
        self.shadow_mlp_lr_freeze_step = 50_000
        self.shadow_mlp_lr_init = 0.001
        self.shadow_mlp_lr_final = 0.00001
        self.shadow_mlp_lr_delay_mult = 0.01
        self.shadow_mlp_lr_max_steps = 50_000

        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.densification_interval = 100
        self.opacity_reset_interval = 3_000
        self.densify_from_iter = 500
        self.densify_until_iter = 50_000
        self.densify_grad_threshold = 0.0002

        self.lambda_dssim = 0.2
        self.lambda_alpha = 0.2
        self.lambda_medium = 0.05
        self.lambda_leak = 0.05

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    args_cmdline = parser.parse_args(sys.argv[1:])
    cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
    with open(cfgfilepath) as cfg_file:
        print("Config file found: {}".format(cfgfilepath))
        merged_dict = vars(eval(cfg_file.read()))
    for k, v in vars(args_cmdline).items():
        if v is not None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
