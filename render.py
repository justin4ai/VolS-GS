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
import shutil
import statistics
from argparse import ArgumentParser

import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, get_combined_args
from gaussian_renderer import RenderCache, render
from scene import Scene, GaussianModel
from utils.general_utils import safe_state

def render_set(model_path, name, iteration, views, gaussians, background, cache, components):
    base_path = os.path.join(model_path, name, "ours_{}".format(iteration))
    folders = ["renders", "gt"]
    if components:
        folders += ["diffuse", "specular", "scatter", "shadow"]
    for folder in folders:
        shutil.rmtree(os.path.join(base_path, folder), ignore_errors=True)
        os.makedirs(os.path.join(base_path, folder))

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    frame_times = []
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        start.record()
        render_pkg = render(view, gaussians, background, cache=cache)
        end.record()
        torch.cuda.synchronize()
        frame_times.append(start.elapsed_time(end))

        images = {"renders": render_pkg["render"], "gt": view.original_image}
        for folder in folders:
            image = images[folder] if folder in images else render_pkg[folder]
            torchvision.utils.save_image(image, os.path.join(base_path, folder, '{0:05d}'.format(idx) + ".png"))

    if len(frame_times) > 20:
        ms = statistics.median(frame_times[20:])
        print("{}: {:.2f} ms/frame, {:.1f} FPS".format(name, ms, 1000.0 / ms))

@torch.no_grad()
def render_sets(dataset, iteration, skip_train, skip_test, components):
    gaussians = GaussianModel(dataset)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    checkpoint = os.path.join(dataset.model_path, "chkpnt{}.pth".format(scene.loaded_iter))
    model_params, _ = torch.load(checkpoint, weights_only=False)
    gaussians.load_networks(model_params)
    gaussians.eval()

    background = torch.zeros(13, device="cuda")
    cache = RenderCache(gaussians)

    if not skip_train:
        render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, background, cache, components)

    if not skip_test:
        render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, background, cache, components)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--components", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, args.skip_train, args.skip_test, args.components)
