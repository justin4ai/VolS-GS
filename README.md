<div align="center">
<h1>VolS-GS</h1>
<h4>Relightable Gaussian Splatting with Volumetric Subsurface Scattering</h4>
<a href="https://justin4ai.github.io">Junyeong Ahn</a><sup>1</sup>  · 
<a href="https://sites.google.com/site/jaegulchoo/">Jaegul Choo</a><sup>1,†</sup>
<br/><br/>
<sup>1</sup> KAIST AI
<br/>
<sub>† Corresponding author</sub>
<br/><br/>

[![arXiv](https://img.shields.io/badge/arXiv-2610.04007-b31b1b.svg)](https://arxiv.org/abs/2610.04007)
[![Page](https://img.shields.io/badge/Project-Homepage-blue.svg)](https://justin4ai.github.io/VolS-GS/)
[![Video](https://img.shields.io/badge/Video-YouTube-red.svg)](https://youtu.be/pBBVwziFHc4)

![static/teaser.jpg](static/teaser.jpg)

</div>

VolS-GS reconstructs relightable objects from one-light-at-a-time (OLAT) captures and renders them under novel lighting and viewpoints. Rather than modeling subsurface scattering with a local kernel at each primitive, we use the spatial support of the Gaussian scene as the domain of a differentiable finite-volume transport solve, so that light entering the object at one location can emerge at another.

## 🚀 Code Release

The following VolS-GS components are planned for release by the end of December 2026:

- ✅ Environment Setting
- ✅ Code Release
- ✅ Code Usage
- ⬜ Dataset

Give this repo a ⭐ to stay in the loop as each item above goes public.

## Installation

Tested on Linux with Python 3.10, PyTorch 2.4.1 and CUDA 12.4.

```bash
git clone https://github.com/justin4ai/VolS-GS.git
cd VolS-GS

conda create -n vols-gs python=3.10
conda activate vols-gs
conda install -c nvidia/label/cuda-12.4.1 cuda-nvcc cuda-cudart-dev cuda-libraries-dev
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

export CUDA_HOME=$CONDA_PREFIX
pip install "setuptools<80" wheel ninja
pip install --no-build-isolation -r requirements.txt
```

Some CUDA kernels are compiled the first time you train or render, so the first run takes a few extra minutes. Keep `CUDA_HOME` set when running the code.

## Data

Each scene is a folder of OLAT images with one point light per frame:

```
<scene>
├── train/*.png
├── test/*.png
├── transforms_train.json
├── transforms_test.json
└── points3d.ply          # optional, random points are used if missing
```

Images are RGBA. The `transforms_*.json` files hold `camera_intrinsics` as `[cx, cy, fx, fy]` and a list of `frames`, each with `file_path` (without extension), `transform_matrix` (camera-to-world, Blender convention) and `pl_pos` (light position).

## Usage

The default arguments are the settings used in the paper.

```bash
# Training (60k iterations)
python train.py -s <scene> -m <output>

# Rendering the test views
python render.py -m <output> --skip_train

# PSNR, SSIM and LPIPS
python metrics.py -m <output> --skip_train
```

- Add `--components` to `render.py` to also save the diffuse, specular, scattering and shadow images.
- `render.py` precomputes the transfer basis on the first frame. The reported FPS excludes the first 20 frames.
- To resume training, save checkpoints with `--checkpoint_iterations` and pass one to `--start_checkpoint`.

## Citation

If you find this work interesting, please consider citing our paper:

```bibtex
@article{ahn2026volsgs,
  title   = {VolS-GS: Relightable Gaussian Splatting with Volumetric Subsurface Scattering},
  author  = {Ahn, Junyeong and Choo, Jaegul},
  journal = {arXiv preprint arXiv:2610.04007},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [SSD-GS](https://github.com/irisfreesiri/SSD-GS) and [gsplat](https://github.com/nerfstudio-project/gsplat).
