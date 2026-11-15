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

- ⬜ Environment Setting
- ⬜ Code Release
- ⬜ Code Usage
- ⬜ Dataset

Give this repo a ⭐ to stay in the loop as each item above goes public.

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
