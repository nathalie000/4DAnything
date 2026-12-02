<h1 align="center">4DAnything: Generalizable Feed-Forward 4D Reconstruction In-The-Wild</h1>

<p align="center">
  <a href="https://www.linkedin.com/in/nathalie-chang-503a68271">Nathalie Claire Chang*</a>&emsp;
  <a href="https://yehonathanlitman.github.io/">Yehonathan Litman*</a>&emsp;
  <a href="https://shirleymaxx.github.io/">Xiaoxuan Ma</a>&emsp;
  <a href="https://nicolasugrinovic.github.io/">Nicolás Ugrinovic</a>&emsp;
  <a href="https://www.cs.cmu.edu/~ftorre/">Fernando De la Torre</a>&emsp;
  <br>
  <a href="https://kriskitani.github.io/">Kris Kitani</a>&emsp;
  <a href="https://shubhtuls.github.io/">Shubham Tulsiani</a>
</p>

<p align="center">
  Carnegie Mellon University
  <br>
  <sub>*Equal Contribution</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/TODO">
    <img src="https://img.shields.io/badge/arXiv-4DAnything-d55c5c?logo=arxiv&style=flat" alt="arXiv">
  </a>
  &nbsp;
  <a href="https://4danything.github.io">
    <img src="https://img.shields.io/badge/Project-Page-6bbf59?logo=googlechrome&style=flat" alt="Project Page">
  </a>
  &nbsp;
  <a href="https://4danything.github.io/#scene">
    <img src="https://img.shields.io/badge/Interactive-4D-f2c14e?logo=unity&style=flat" alt="Interactive 4D">
  </a>
  &nbsp;
  <a href="https://huggingface.co/ncc2/4DAnything">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-blue?style=flat" alt="Weights">
  </a>
</p>

<h3 align="center">
  ⚡️ TL;DR: Reconstruct complete 4D objects from casual monocular videos in a single forward pass.
</h3>

<div align="center">
  <img width="600" height="338" alt="teaser" src="https://github.com/user-attachments/assets/43917ef0-280b-43e0-b2f6-249fe1241084" />
</div>

## 🆕 Updates

- **12/01/2026**: inference code and weights released.

## ⚙️ Installation

### Requirements

- Linux and an NVIDIA GPU with at least 24 GB of memory for 32 frames (about 48 GB for 50 frames).
- Python 3.11 and CUDA 12.4. Developed with torch 2.6.0 and torchvision 0.21.0.

### 1. Clone and install dependencies

```bash
git clone https://github.com/nathalie000/4DAnything.git
cd 4DAnything
git submodule update --init --recursive
conda create -n 4danything python=3.11 -y && conda activate 4danything
pip install -r requirements.txt
pip install -e .
```

### 2. Download weights

The SAM 3D Objects and VGGT-Omega weights are gated: request access to [facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects) and [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) on Hugging Face first. VGGT-Omega downloads on first use.

```bash
hf auth login
bash scripts/download_checkpoints.sh
```

| Model | Local path |
| --- | --- |
| SAM 3D Objects | `checkpoints/sam3d/` |
| SAM 3D Objects, object scale | `checkpoints/sam3d_objscale/` |
| 4DAnything (`ss.pt`, `slat.pt`, `decoder.pt`) | `checkpoints/4danything/` |

## 🚀 Quick Start

Run from the repository root. Three steps, each writing into one folder per clip (`outputs/kangaroo/`):

```bash
python inference/precompute.py --input assets/examples/kangaroo.mp4   # masks, pointmaps, camera poses
python inference/infer.py --out outputs/kangaroo                       # 4DAnything reconstruction
python inference/visualize.py --out outputs/kangaroo                   # rendered videos
```

1. **Precompute** generates object masks, pointmaps, and camera poses for every frame.
2. **Infer** runs 4DAnything on the whole clip.
3. **Visualize** renders the result into videos.

## 🎨 Examples

Outputs of the Quick Start commands. Top: input video, the reconstruction rendered from the input camera, and the reconstruction over the input. Bottom: an orbit around the reconstructed object in the scene.

<p align="center"><img src="assets/docs/example_horse_scene.gif" width="100%"></p>
<p align="center"><img src="assets/docs/example_kangaroo_scene.gif" width="100%"></p>

## 🎬 Input

One object per run. With several objects in view, pick one with `--prompt`, `--box` or `--point`, and run once per object.

### Masks

By default the most salient object on the middle frame is picked ([BiRefNet](https://github.com/ZhengPeng7/BiRefNet)) and [SAM 2.1](https://github.com/facebookresearch/sam2) tracks it through the clip. With `--prompt`, [Grounding-DINO](https://github.com/IDEA-Research/GroundingDINO) finds the named object instead.

> **Tip:** check `precompute/masks/`. If the wrong object is picked, name it (`--prompt dog`), draw a box (`--box 120,80,560,400`) or click it (`--point 420,260`), or pass your own masks with `--masks`.

### Pointmaps and camera poses

[VGGT-Omega](https://github.com/facebookresearch/vggt-omega) reconstructs the whole clip in one pass, so depth scale and cameras stay consistent across frames.

## 🏛️ License

See [LICENSE](LICENSE). The SAM 3D Objects and VGGT-Omega weights are under their own licenses (VGGT-Omega: FAIR Noncommercial Research License).

## 🙏 Acknowledgements

| Project | Use |
| --- | --- |
| [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) | backbone and Gaussian decoder |
| [TRELLIS](https://github.com/microsoft/TRELLIS) | sparse structured latents |
| [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) | pointmaps and cameras |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | default object pick (salient object) |
| [Grounding-DINO](https://github.com/IDEA-Research/GroundingDINO) | text-prompted object box |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | rendering |
| [SAM 2](https://github.com/facebookresearch/sam2) | video object masks |
| [MoGe](https://github.com/microsoft/MoGe) | optional per-frame pointmaps |
| [PAD3R](https://github.com/pad3r/pad3r-public) | node deformation and skinning |

## 📚 Citation

If you find this work useful, please cite:
```bibtex
@article{chang20264danything,
  author  = {Chang, Nathalie Claire and Litman, Yehonathan and Ma, Xiaoxuan and
             Ugrinovic, Nicol{\'a}s and De la Torre, Fernando and Kitani, Kris and
             Tulsiani, Shubham},
  title   = {{4DAnything}: Generalizable Feed-Forward {4D} Reconstruction In-The-Wild},
  journal = {arXiv preprint arXiv:TODO},
  year    = {2026},
}
```
