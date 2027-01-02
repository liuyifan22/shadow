# Patronus: Lighting as Geometric Supervision for 3D Gaussian Splatting

[![arXiv](https://img.shields.io/badge/arXiv-2612.47729-b31b1b.svg)](https://arxiv.org/abs/2612.47729) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/liuyifan22/shadow)

**Paper:** [arXiv:2612.47729](https://arxiv.org/abs/2612.47729)

Official code for the paper. **Patronus** is a one-sided shadow-consistency loss for 3D Gaussian Splatting (3DGS):
a pixel that the image shows as lit sees the light, so no opaque Gaussian may stand between its surface point and the
light. The term renders a shadow map of the current Gaussians from the scene light and penalises `max(0, S_hat - S)`
against the observed shadow map `S`, which removes floaters without asking for new geometry. Shadow maps and the light
are predicted from the input images by a network trained only on simulated ProcTHOR houses, so the term runs on real
captures, and it plugs into existing 3DGS methods unchanged.

> **For coding agents:** read *Repository map* and *Quick start* first. Every command runs from the repository root.
> Scene directories follow [docs/data_format.md](docs/data_format.md). Run outputs are
> `outputs/<scene>/<method>/metrics_30000.json`. Do not change defaults marked "paper" unless asked.

## Repository map

| Path | What it is | Main entry point |
|---|---|---|
| `shadowgs/` | 3DGS trainer (gsplat) with the shadow term, base methods, evaluation | `python -m shadowgs.train` |
| `shadowgs/shadow.py`, `shadowgs/occ_fused.py`, `shadowgs/csrc/` | opacity shadow maps from the light (stock gsplat, or one-pass fused CUDA kernel, JIT-compiled on first use) | used by the trainer |
| `shadownet/predictor/` | shadow/light predictor (DINOv3 ViT-B + DPT head + DETR light queries), training, inference | `python -m shadownet.predictor.infer` |
| `shadownet/` (top level) | training-data generator: SAPIEN renders of ProcTHOR rooms with per-light shadow maps | `python -m shadownet.gen` |
| `datagen/` | benchmark scene builders (iTHOR, ReplicaCAD, HM3D, DL3DV, ScanNet, 3RScan); see [datagen/README.md](datagen/README.md) | `python -m datagen.<builder>` |
| `scripts/` | paper runs, DL3DV reference geometry, DN-Splatter priors, result tables | see below |
| `third_party/fsgs/` | driver that runs FSGS (cloned separately) with the shadow term | `python third_party/fsgs/train_shadowgs.py` |
| `third_party/dn_splatter/` | DSINE normal predictor vendored from DN-Splatter (Apache-2.0) | used by `scripts/dn_priors.py` |
| `docs/data_format.md` | scene directory format: the contract between `datagen/`, `shadownet/` and `shadowgs/` | — |

## Installation

Tested with Python 3.10, CUDA 12.4, PyTorch 2.4.1 and gsplat 1.5.3 on NVIDIA A40/A6000 GPUs.

```bash
conda create -n patronus python=3.10 -y && conda activate patronus
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

- The fused shadow kernel is compiled by `torch.utils.cpp_extension` the first time the trainer runs with the shadow
  term (about a minute; needs `nvcc`, so set `CUDA_HOME`). If it does not build, pass `--occ-kernel slices`, which gives
  the same values with stock gsplat, only slower.
- Optional extras: `sapien==3.0.0` and a Vulkan-capable GPU (training-data generator only), `mani_skill` (to download the
  AI2-THOR / ReplicaCAD assets), `transformers` (ZoeDepth priors for the DN-Splatter baseline).

### Predictor checkpoint

Download the predictor weights from [Hugging Face](https://huggingface.co/liuyifan22/shadow) (395 MB) to `checkpoints/patronus_predictor.pt`
(or pass `--ckpt`, or set `$PATRONUS_PREDICTOR_CKPT`).

The encoder is fine-tuned from Meta's DINOv3 ViT-B/16 weights, so the checkpoint is also subject to the
[DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

## Quick start (one scene)

```bash
# 1. Build a benchmark scene (needs the ManiSkill AI2-THOR assets, see datagen/README.md)
MS_ASSET_DIR=data/assets/maniskill python -m mani_skill.utils.download_asset AI2THOR
python -m datagen.generate_room --dataset iTHOR --name FloorPlan1_physics --out data/ithor_kitchen1

# 2. Predict shadow maps and the light -> twin scene data/ithor_kitchen1_pred
python -m shadownet.predictor.infer scene data/ithor_kitchen1 --ckpt checkpoints/patronus_predictor.pt

# 3. Train 3DGS without and with the shadow term (20 training views, as in the paper)
python -m shadowgs.train --data data/ithor_kitchen1      --out outputs/ithor_kitchen1/none --n-train 20 --init depth
python -m shadowgs.train --data data/ithor_kitchen1_pred --out outputs/ithor_kitchen1/ours --n-train 20 --init depth --shadow one

# 4. Compare (Mass = floater mass as % of 3DGS)
python scripts/summarize.py --methods none ours --group iTHOR ithor_kitchen1
```

With the shadow term, a 30k-iteration run takes roughly 40 minutes on one A40 with the fused kernel.

## How the pieces fit

```
datagen/  ──► data/<scene>/        images, mask, depth, mesh.ply (or surface_pts.npy), scene.json [, shadows/ (simulated)]
                 │
shadownet.predictor.infer ──► data/<scene>_pred/   symlinks to the above + predicted shadows/, conf/, slots/,
                 │                                   scene.json with "light" = light triangulated from the train views
shadowgs.train ──► outputs/<scene>/<method>/        gaussians.pt, metrics_{10000,20000,30000}.json, eval images
                 │
scripts/summarize.py ──► table rows (PSNR, depth error, floater Mass, Share)
```

- The trainer reads a twin exactly like a normal scene. Only the shadow maps of the training views enter the loss;
  evaluation always uses the reference geometry.
- Simulated scenes (iTHOR, ReplicaCAD) also carry ground-truth shadows and lights, so `--data data/<scene>` with
  `--shadow one` trains with ground-truth shadows (the paper's upper reference).
- HM3D and real scenes have no ground-truth shadows; use only their `_pred` twins with the shadow term.

## Trainer reference (`python -m shadowgs.train --help`)

| Flag | Default | Meaning |
|---|---|---|
| `--data`, `--out` | required | scene directory, output directory |
| `--n-train` | all | number of evenly spaced training views (paper: 20; denser setting: 150 iTHOR / 60 DL3DV) |
| `--init` | `random` | `depth` for simulated scenes (back-projected depth with noise and outliers, SfM-like), `ply` for real scenes (`<data>/init.ply`) |
| `--shadow` | `none` | `one`: the Patronus term (paper); `two`: symmetric ablation |
| `--lambda-s`, `--shadow-warmup`, `--shadow-every` | 0.5, 3000, 4 | weight, RGB-only warm-up steps, apply every k steps (paper) |
| `--bias-std-mult` | 2.0 | adaptive self-shadowing bias (paper); 0 = fixed 3 cm bias (ablation) |
| `--shadow-dilate-px` | 2 | dilation of the observed shadow map (paper); 0 = ablation |
| `--shadow-gt` | `gt` | controls: `zero` treats every pixel as lit, `one` as shadowed |
| `--shadow-conf` | off | weight points by predictor confidence (ablation) |
| `--shadow-flip-frac`, `--shadow-add-frac`, `--shadow-drop-frac`, `--shadow-blur-px` | 0 | corrupt the given shadow maps (robustness study) |
| `--opacity-reg 0.001` | 0 | base method: Opacity L1 |
| `--grad-scale` | off | base method: Floaters No More (gradient scaling, reference distance `--grad-scale-ref 1.0`) |
| `--dn-splatter` | off | base method: DN-Splatter (needs `data/<scene>/dn_priors_n<N>.npz`, see below) |
| `--occ-kernel` | `fused` | `slices` = stock-gsplat fallback with identical values |
| `--iters`, `--eval-every`, `--seed` | 30000, 10000, 0 | schedule and seed (paper: seed 0) |

Metrics (`metrics_<step>.json`):
- `test.psnr` (and `test.psnr_roi`, used for ScanNet / 3RScan, whose test views are only partly seen in training).
- `test.depth_median_err_roi`: median depth error in the region of interest, in metres.
- `floaters.floater_mass_free@0.1`: opacity-weighted volume of Gaussians in observed free space and at least 10 cm from
  the reference surface. The paper reports it as % of 3DGS in the same scene ("Mass").
- `floaters.mass_total`: total Gaussian mass ("Share" = floater mass / total mass).

## Reproducing the paper

Benchmarks (all with 20 training views, seed 0):

| Benchmark | Scenes (directory names) | Build |
|---|---|---|
| iTHOR (sim.) | `ithor_kitchen1 ithor_living201 ithor_bedroom301 ithor_bathroom401` | `datagen.generate_room --dataset iTHOR` |
| ReplicaCAD (sim., unseen assets) | `replica_kitchen replica_living replica_dining replica_lounge` | `datagen.generate_room --dataset ReplicaCAD` |
| HM3D (sim., real textures) | `hm3d_living844 hm3d_kitchen877 hm3d_kitchen823 hm3d_living800 hm3d_bedroom871 hm3d_bedroom821` | `datagen.hm3d_to_scene build` |
| DL3DV (real) | `dl3dv_restaurant dl3dv_coffee dl3dv_classroom dl3dv_dental dl3dv_lobby dl3dv_reception` | `datagen.dl3dv_to_scene` + reference |
| ScanNet (real) | `scannet_0000 scannet_0002 scannet_0331 scannet_0404 scannet_0465 scannet_0646` | `datagen.scannet_to_scene` |
| 3RScan (real) | `3rscan_5ed77dd8 3rscan_bcb0fe0a 3rscan_50e7c0ad 3rscan_422885e9 3rscan_7747a50c 3rscan_4fbad31a` | `datagen.threerscan_to_scene` |

[datagen/README.md](datagen/README.md) has the exact build command and source ID of every scene. ScanNet uses
`scene0000_02, scene0002_01, scene0331_01, scene0404_02, scene0465_00, scene0646_01`; 3RScan uses the scans whose
IDs start with the suffixes above.

Steps per scene:

1. **Build the scene** with its `datagen` builder.
2. **DL3DV only: reference geometry.** DL3DV has no scanned mesh, so depth and floater metrics are measured against a
   dense 3DGS reconstruction on all training views:
   ```bash
   python -m shadowgs.train --data data/dl3dv_coffee --out outputs/dl3dv_coffee/reference --init ply
   python scripts/build_reference.py data/dl3dv_coffee outputs/dl3dv_coffee/reference/gaussians.pt
   ```
   Build the reference before step 3, so that the twin links `depth/` and `surface_pts.npy`.
3. **Predicted-shadow twin:** `python -m shadownet.predictor.infer scene data/<scene>`.
4. **DN-Splatter priors** (only for the DN-Splatter rows): `python scripts/dn_priors.py data/<scene> --n-train 20`.
5. **Train all methods:** `scripts/run_paper_scene.sh <scene> 20` runs 3DGS, Opacity L1, Floaters No More and
   DN-Splatter, each without and with the term (`none ours opl1 opl1_ours fnm fnm_ours dn dn_ours`), into
   `outputs/<scene>/<method>/`. Pass method names after the view count to run a subset.
6. **FSGS rows:** clone [FSGS](https://github.com/VITA-Group/FSGS) at commit `a536a64` into `third_party/FSGS`, install it
   as its README describes, then
   ```bash
   python third_party/fsgs/train_shadowgs.py --data data/<scene>      --out outputs/<scene>/fsgs      --n-train 20 --init sfm
   python third_party/fsgs/train_shadowgs.py --data data/<scene>_pred --out outputs/<scene>/fsgs_ours --n-train 20 --init sfm \
       --shadow one --bias-std-mult 2
   ```
   For real scenes use `--init ply --depth_pseudo_weight 0.03`.
7. **Tables:**
   ```bash
   python scripts/summarize.py --methods none ours opl1 opl1_ours fnm fnm_ours fsgs fsgs_ours dn dn_ours \
       --group iTHOR ithor_kitchen1 ithor_living201 ithor_bedroom301 ithor_bathroom401 \
       --group DL3DV dl3dv_restaurant dl3dv_coffee dl3dv_classroom dl3dv_dental dl3dv_lobby dl3dv_reception
   ```
   Mass is relative to 3DGS (`--base none`). For DN-Splatter compare Share: its scale loss flattens the Gaussians, so its
   absolute Mass is not comparable.

Paper ablations map to trainer flags on the `ours` run: two-sided loss `--shadow two`; fixed bias `--bias-std-mult 0`;
no dilation `--shadow-dilate-px 0`; confidence weighting `--shadow-conf`; all lit `--shadow-gt zero`; all shadowed
`--shadow-gt one`; ground-truth shadows: train `--shadow one` on the simulated scene itself; perturbed ground truth
`--shadow-flip-frac p --shadow-add-frac p`. Training-time light optimization (an ablation that did not help) is not
included. 3DGS training is not bit-wise deterministic on GPUs (atomic additions), so expect small run-to-run variation.

## Shadow/light predictor

Inference (the main entry point):

```bash
python -m shadownet.predictor.infer scene data/<scene> [data/<scene2> ...] [--ckpt checkpoints/patronus_predictor.pt] \
    [--suffix _pred | --out <twin dir>]
```

- Input: a scene directory (`scene.json`, `images/`). If `shadows/` and `mask/` exist, it also reports accuracy against them.
- Output: `<scene>_pred/` with symlinks to the source's `images/ depth/ mask/ mesh.ply surface_pts.npy init.ply`,
  predicted `shadows/*.png` (uint16 combined shadow probability, same encoding as ground truth), `conf/*.png`,
  `slots/*.npz` (per-light maps and light parameters), and `scene.json`. In that file, `light` is the light
  triangulated from the training views (RANSAC plus weighted least squares, best-supported light), and `light_gt` keeps
  the original.
- Python API: `from shadownet.predictor.infer import load, predict, triangulate, build_twin`.
- Needs a CUDA GPU (bf16 autocast).

Training data and training (only needed to retrain the predictor):

```bash
# assets: ManiSkill AI2-THOR scenes (ProcTHOR-10k, iTHOR), then repaired GLB copies (once)
MS_ASSET_DIR=data/assets/maniskill python -m mani_skill.utils.download_asset AI2THOR
python -m shadownet.fix_glbs
# render: 10K ProcTHOR houses (+ val/test and iTHOR test rooms), 8 views x 3 lightings of 1-6 lights per room,
# per-light shadow maps; parallelise with --worker i --n-workers N (needs sapien and a Vulkan GPU)
python -m shadownet.gen --units shadownet/units/all.txt --dest data/shadownet --worker 0 --n-workers 1
# validation cache and training (released model: 80k steps, global batch 32)
python -m shadownet.predictor.data build data/shadownet_cache/val1000.npz --root data/shadownet --split val --n 1000 --stride 23
torchrun --nproc_per_node 4 -m shadownet.predictor.train_full --out outputs/predictor --steps 80000 \
    --data-root data/shadownet --val data/shadownet_cache/val1000.npz
```

Shards are parquet files under `<dest>/<split>/<source>/`. Re-running `gen` skips finished units. The DINOv3 weights are
fetched by timm from the Hugging Face hub at training time.

## Environment variables

| Variable | Default | Used by |
|---|---|---|
| `PATRONUS_PREDICTOR_CKPT` | `checkpoints/patronus_predictor.pt` | predictor inference, `datagen.dl3dv_to_scene --scale auto` |
| `MS_ASSET_DIR` | `data/assets/maniskill` | ManiSkill AI2-THOR / ReplicaCAD assets |
| `SHADOWNET_FIXED_GLBS` | `data/assets_fixed` | repaired GLB copies for the generator |
| `SHADOWNET_DATA` | `data/shadownet` | predictor training shards |
| `HM3D_DIR`, `DL3DV_BENCHMARK_DIR`, `SCANNET_DIR`, `THREERSCAN_DIR` | `data/raw/...` | raw datasets for the converters (also CLI flags) |
| `FSGS_DIR` | `third_party/FSGS` | FSGS clone for the FSGS driver |

## Troubleshooting

- **The fused kernel fails to compile:** set `CUDA_HOME` to a CUDA toolkit matching your PyTorch build, optionally
  `TORCH_CUDA_ARCH_LIST` (e.g. `8.6`), or use `--occ-kernel slices`.
- **Out of memory in the shadow step:** lower `--shadow-pixels` or `--light-res`; the term is already back-propagated
  one cube-map face at a time.
- **`--shadow-conf` raises:** the scene has no `conf/`; only predicted twins have it.
- **No floater metrics in `metrics_*.json`:** the scene has neither `mesh.ply` nor `surface_pts.npy` (for DL3DV, build the
  reference first).

## License

The code is released under the [MIT License](LICENSE). Vendored and external components keep their own licenses (see
LICENSE); the predictor checkpoint is additionally subject to the DINOv3 License.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{liu2026patronuslightinggeometricsupervision,
      title={Patronus: Lighting as Geometric Supervision for 3D Gaussian Splatting}, 
      author={Yifan Liu},
      year={2026},
      eprint={2612.47729},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.47729}, 
}
```
