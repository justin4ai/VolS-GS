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

from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
from lpipsPyTorch import LPIPS
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser

def readImage(path):
    return tf.to_tensor(Image.open(path)).unsqueeze(0)[:, :3, :, :].cuda()

@torch.no_grad()
def evaluate(model_paths, split):
    lpips = LPIPS('vgg', '0.1').cuda()
    for scene_dir in model_paths:
        model_dir = Path(scene_dir) / split
        print("Scene:", model_dir)
        results = {}
        per_view = {}
        for method in sorted(os.listdir(model_dir)):
            print("Method:", method)
            scores = {"SSIM": {}, "PSNR": {}, "LPIPS": {}}
            for name in tqdm(sorted(os.listdir(model_dir / method / "renders")), desc="Metric evaluation progress"):
                render = readImage(model_dir / method / "renders" / name)
                gt = readImage(model_dir / method / "gt" / name)
                scores["SSIM"][name] = ssim(render, gt).item()
                scores["PSNR"][name] = psnr(render, gt).item()
                scores["LPIPS"][name] = lpips(render, gt).item()
            per_view[method] = scores
            results[method] = {metric: sum(values.values()) / len(values) for metric, values in scores.items()}
            for metric, value in results[method].items():
                print("  {:<5}: {:>12.7f}".format(metric, value))

        with open(Path(scene_dir) / f"results_{split}.json", 'w') as fp:
            json.dump(results, fp, indent=True)
        with open(Path(scene_dir) / f"per_view_{split}.json", 'w') as fp:
            json.dump(per_view, fp, indent=True)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Evaluation script parameters")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    args = parser.parse_args()

    if not args.skip_train:
        evaluate(args.model_paths, "train")

    if not args.skip_test:
        evaluate(args.model_paths, "test")
