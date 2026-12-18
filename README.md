<div align="center">
<h1>VolS-GS</h1>
<h4>Relightable Gaussian Splatting with Volumetric Subsurface Scattering</h4>
<a href="https://justin4ai.github.io">Junyeong Ahn</a><sup>1</sup>  · 
<a href="https://sites.google.com/site/jaegulchoo/">Jaegul Choo</a><sup>1,†</sup>
<br/><br/>
<sup>1</sup> KAIST AI
<br/>
<sub>† Corresponding author</sub>

<h3>ICLR 2027</h3>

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
- ✅ Dataset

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

This repository includes the five synthetic scenes and three of the real scenes of the [SSS-GS dataset](https://huggingface.co/datasets/CGTuebingen/SSS-GS). The dataset is released for non-commercial research and educational use.

### 1. Download

**Synthetic** (`bunny`, `candle`, `dragon`, `soap`, `statue`): follow the [SSD-GS dataset preparation](https://github.com/irisfreesiri/SSD-GS#-dataset-preparation) and unzip the scenes of `Synthetic_SSS-GS` into `data/Synthetic_SSS-GS`.

**Real** (`clear_crystal`, `joyful_yell`, `physalis`): download the archives from Hugging Face (about 8 GB in total).

```bash
for scene in clear_crystal joyful_yell physalis; do
    mkdir -p data/Real_SSS-GS/$scene
    wget https://huggingface.co/datasets/CGTuebingen/SSS-GS/resolve/main/real_world/$scene.tar
    tar -xf $scene.tar -C data/Real_SSS-GS/$scene
done
```

```
data
├── Synthetic_SSS-GS
│   ├── bunny_small
│   ├── candle_small
│   ├── dragon_small
│   ├── soap_small
│   └── statue_small
└── Real_SSS-GS
    ├── clear_crystal
    ├── joyful_yell
    └── physalis
```

### 2. Prepare

Run this once before training:

```bash
python prepare_data.py data/Synthetic_SSS-GS/*_small data/Real_SSS-GS/*
```

The script edits the scene folders in place and keeps the original files as `*_original.*`. For the real scenes, it writes one frame per image, skips the images in `exclude_list.txt`, and picks 2000 training and 400 test images at even intervals. For the synthetic scenes, it removes the duplicated frames described below. It also sets aside the provided `points3d.ply`, because we start from random points.

<details>
<summary><b>⚠️ Duplicated frames in the synthetic scenes</b></summary>

In the synthetic scenes, some images are listed twice in `transforms_train.json` and `transforms_test.json`, with a different camera and light each time. There is only one image file for the two entries, so at least one of them has the wrong camera and light.

| Scene | Duplicated in `train/` | Duplicated in `test/` | Train images | Test images |
|---|---|---|---|---|
| bunny | `r_69_l_23`, `r_75_l_16` | `r_9_l_110`, `r_43_l_3` | 500 → 498 | 500 → 496 |
| candle | `r_19_l_103`, `r_31_l_106`, `r_72_l_111` | `r_34_l_68`, `r_85_l_87` | 500 → 497 | 500 → 496 |
| dragon | `r_19_l_103`, `r_31_l_106`, `r_72_l_111` | `r_34_l_68`, `r_85_l_87` | 500 → 497 | 500 → 496 |
| soap | `r_25_l_107`, `r_93_l_7` | `r_58_l_80`, `r_60_l_57`, `r_69_l_98`, `r_98_l_97` | 500 → 498 | 500 → 492 |
| statue | `r_21_l_97`, `r_88_l_45`, `r_95_l_53` | `r_22_l_64`, `r_47_l_16`, `r_51_l_62`, `r_71_l_111` | 500 → 497 | 500 → 492 |

`prepare_data.py` corrects them as follows. To do it by hand, edit the `frames` list in the same way:

- `transforms_train.json`: keep only the last entry of each duplicated `file_path`.
- `transforms_test.json`: remove both entries of each duplicated `file_path`.

The numbers in our paper use the corrected scenes. Use the same correction for every method you compare.

</details>

### Custom scenes

Each scene is a folder of OLAT images with one point light per frame:

```
<scene>
├── train/*.png
├── test/*.png
├── transforms_train.json
├── transforms_test.json
└── points3d.ply          # optional, random points are used if missing
```

Images are RGBA. The `transforms_*.json` files hold a list of `frames`, each with `file_path` (without extension), `transform_matrix` (camera-to-world, Blender convention) and `pl_pos` (light position). `camera_intrinsics` is `[cx, cy, fx, fy]`, given once for the whole file or per frame.

## Usage

The default arguments are the settings used in the paper.

```bash
# Training (60k iterations)
python train.py -s data/Synthetic_SSS-GS/bunny_small -m output/bunny

# Rendering the test views
python render.py -m output/bunny --skip_train

# PSNR, SSIM and LPIPS
python metrics.py -m output/bunny --skip_train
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
