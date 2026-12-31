# datagen: benchmark scenes

Builds the multi-view scenes used by the 3DGS trainer, in the format of [../docs/data_format.md](../docs/data_format.md): RGB images, grey shadow maps `S` (synthetic scenes only), z-depth, masks, the GT mesh and `scene.json` (cameras, light, bbox, splits).

Run every command from the repository root (`python -m datagen.<script> ...`; `python datagen/<script>.py` works too).

## Synthetic scenes (iTHOR, ReplicaCAD, procedural)

Everything is rendered by an **exact ray caster** (trimesh + embree, CPU only) against the same mesh that is written to `mesh.ply`, so shadows, depth and mesh are consistent by construction.

### Shadow map definition

`S(u)` = fraction of direct light blocked at the surface point seen by pixel `u`:

```
I_on  = max(0, n_geo·l) · V        (white material, direct light only)
I_off = max(0, n_geo·l)
S     = 1 − I_on / I_off           (S = 1 where I_off ≈ 0: attached shadow)
```

- `V` is an exact shadow-ray test. For a point light, only hits before the light count.
- `S` is **purely geometric**: rendered with a white material and the geometric (camera-facing) normal. An albedo-weighted ratio would mark lit *black* objects as shadowed, and asset shading normals can tilt far from the surface; both would ask a two-sided loss to grow occluders.
- Grey values come only from 3×3 supersampling at shadow edges (about 0.4–1.4% of pixels), or from soft shadows (`--sun_radius`).
- RGB = `albedo · (ambient + E · max(0, n_shade·l) · V)`, stored as `255 · linear^(1/2.2)`. Shading normals are used only within ~45° of the geometric normal. For point lights, `E` falls off as inverse square (normalised at 2.5 m, capped at 2×). `E` affects RGB only.
- `depth/` and `mask/` come from each pixel's centre sample. Pixel centres are at `(u+0.5, v+0.5)`.

### Indoor rooms: iTHOR / ReplicaCAD (`generate_room.py`)

Needs ManiSkill's scene assets under `$MS_ASSET_DIR` (default `data/assets/maniskill`):

```bash
MS_ASSET_DIR=data/assets/maniskill python -m mani_skill.utils.download_asset AI2THOR      # iTHOR / ProcTHOR / ArchitecTHOR
MS_ASSET_DIR=data/assets/maniskill python -m mani_skill.utils.download_asset ReplicaCAD
```

Benchmark scenes of the paper:

```bash
python -m datagen.generate_room --dataset iTHOR --name FloorPlan1_physics   --out data/ithor_kitchen1
python -m datagen.generate_room --dataset iTHOR --name FloorPlan201_physics --out data/ithor_living201
python -m datagen.generate_room --dataset iTHOR --name FloorPlan301_physics --out data/ithor_bedroom301
python -m datagen.generate_room --dataset iTHOR --name FloorPlan401_physics --out data/ithor_bathroom401
python -m datagen.generate_room --dataset ReplicaCAD --name apt_0 --room_center -1.0 -1.75 --room_half 1.75 2.5 --out data/replica_kitchen
python -m datagen.generate_room --dataset ReplicaCAD --name apt_1 --room_center 2.05 -6.1 --room_half 2.5 2.1 --out data/replica_living
python -m datagen.generate_room --dataset ReplicaCAD --name apt_2 --room_center 2.15 -1.6 --room_half 2.45 2.4 --out data/replica_dining
python -m datagen.generate_room --dataset ReplicaCAD --name v3_sc1_staging_05 --room_center 2.05 -6.1 --room_half 2.5 2.1 --out data/replica_lounge
```

- Scenes are posed exactly like ManiSkill's `scene_builder/ai2thor` and `scene_builder/replicacad` (habitat y-up → z-up; ProcTHOR stages get an extra Ry(−90°); ReplicaCAD articulated furniture at its closed configuration, plus a flat ceiling since the stage has none).
- Transparent materials (window glass, alpha < 0.6) are dropped from both the render and `mesh.ply`. Windows therefore show the black void with mask 0.
- Light: a point lamp 0.3 m below the ceiling, offset from the room centre.
- Cameras (`indoor.py`), all inside the room at 1.0–1.6 m:
  - 150 train: a walk-through loop cycling inward / inward / tangent / outward views. Outward views need ≥ 1.6 m clear in front.
  - 50 test: the same loop at in-between phases.
  - 30 `test_near`: views of an *object* surface 0.5–1.2 m away.
- `bbox` = room interior, floor to ceiling. Multi-room houses / apartments: `--room_center x y --room_half hx hy`.
- iTHOR numbering: 1–30 kitchens, 201–230 living rooms, 301–330 bedrooms, 401–430 bathrooms.
- About 2 min per room on a 40-core CPU (`--workers`).

### Procedural object scenes (`generate.py`)

Debug scenes with a directional "sun" light, a ground slab ±25 m and procedural 3D textures:

```bash
python -m datagen.generate --scene {tabletop,overhang,room} [--out data/X] [--light_azim 30 --light_elev 50] [--sun_radius 0]
```

Cameras: 100 train / 50 test on a hemisphere band, plus 30 `test_near` at 0.55× the radius. `bbox` = objects + 1 m margin (`--roi_margin`).

### Checks

```bash
python -m datagen.check data/X      # exit code 1 on failure; grid image in logs/datagen_check_<X>.png
```

1. Files and `scene.json` are complete. `bbox` is an ROI (< 20 m). A point light lies inside `bbox`. Background away from silhouettes is black.
2. Visual grid (RGB / S / depth / mask) for train, test and test_near views.
3. Depth reprojected with intrinsics + `c2w` lands on `mesh.ply`: median < 1 mm, p99 < 1 cm.
4. (a) Light convention: lit pixels have `n·l > 0`. (b) An independent shadow ray from the reprojected points agrees with `S` on > 99.5% of points.

## HM3D rooms (`hm3d_to_scene.py`)

Textured HM3D v0.2 scans rendered **unlit** (the capture lighting is baked into the textures), so there is no GT shadow map and no controllable light; only the predicted-shadow twin carries shadows. Rooms come from the HM3D semantic annotation. Needs HM3D v0.2 with semantics (https://aihabitat.org/datasets/hm3d-semantics/) under `$HM3D_DIR` / `--hm3d-dir` (default `data/raw/hm3d/v0.2`, layout `<split>/<scene>/*.glb`).

```bash
python -m datagen.hm3d_to_scene rooms --scene 00844-q5QZSEeHe5g                      # list candidate rooms
python -m datagen.hm3d_to_scene build --scene 00844-q5QZSEeHe5g --room 1 --out data/hm3d_living844
```

## Real scenes (`dl3dv_to_scene.py`, `scannet_to_scene.py`, `threerscan_to_scene.py`)

All three write `images/`, `mask/`, `init.ply` (sparse / sensor points for initialisation, never the mesh) and `scene.json` with `"real": true`.

- **DL3DV-10K** (https://github.com/DL3DV-10K/Dataset): `images_4` undistorted to pinhole, nerfstudio poses → OpenCV, every 8th frame test, COLMAP points → `init.ply`. `--scale auto` runs the shadow/light predictor (`--ckpt`) on the train views, triangulates the dominant light and converts the scene to metres. No GT mesh: `depth/`, `mask/` and `surface_pts.npy` for evaluation come from a dense vanilla-3DGS reference (`scripts/build_reference.py`).
  ```bash
  python -m datagen.dl3dv_to_scene 06da796666 --out data/dl3dv_restaurant --benchmark-dir data/raw/DL3DV-10K-Benchmark \
      --dl3dv-dir data/raw/DL3DV-ALL-960P --colmap-dir data/raw/DL3DV-ALL-ColmapCache --ckpt checkpoints/patronus_predictor.pt
  ```
- **ScanNet v2** (http://www.scan-net.org/): the `scannet_frames_25k` subset plus `<scene>_vh_clean_2.ply` meshes under `--scannet-dir` (default `data/raw/scannet`: `frames_25k/scannet_frames_25k/<scene>/`, `scans/<scene>/`). 20 evenly spaced train views; test views are masked to mesh pixels covisible with a train view (frames with < 70% coverage become `uncovered`); depth ray-cast from the mesh for evaluation.
  ```bash
  python -m datagen.scannet_to_scene scene0465_00 --out data/scannet_0465
  ```
- **3RScan** (https://github.com/WaldJohannesU/3RScan): `sequences/<id>/sequence.zip` and `scans/<id>/mesh.refined.v2.obj` under `--root` (default `data/raw/3rscan`). The sharpest frame of each of 60 chunks, 20 train, rotated upright (portrait 432×768), same masking as ScanNet.
  ```bash
  python -m datagen.threerscan_to_scene 5ed77dd8-c4f5-27a0-85c7-c9cfc4feb6dd --out data/3rscan_5ed77dd8
  ```

Real and HM3D scenes carry a placeholder light; `python -m shadownet.predictor.infer scene data/<scene>` builds the `<scene>_pred` twin with predicted shadows and the triangulated light.

## Files

- `thor.py`: AI2-THOR / ReplicaCAD loader (stage + objects, textures, normals) → one world-posed trimesh.
- `raycast.py`: exact ray-casting renderer and shaders.
- `cameras.py`: outdoor rigs, intrinsics, light direction.
- `indoor.py`: indoor rigs, free-space queries, lamp placement.
- `scenes.py`: procedural scene definitions and 3D textures.
- `generate.py`: procedural CLI and the shared `render_all`.
- `generate_room.py`: indoor room CLI.
- `hm3d_to_scene.py`, `dl3dv_to_scene.py`, `scannet_to_scene.py`, `threerscan_to_scene.py`: dataset converters.
- `check.py`: checks for synthetic scenes.
