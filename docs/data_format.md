# Data format (contract between `datagen/` and `shadowgs/`)

One directory per scene: `data/<scene_name>/`.

```
data/<scene>/
  scene.json          # cameras, light, bbox, splits (below)
  images/000.png      # RGB uint8, rendered WITH shadows, directional light + ambient
  shadows/000.png     # uint16 grey: S = round(65535 * blocked_fraction)
  depth/000.npy       # float32 [H,W], z-depth in camera frame (metres), 0 where no hit
  mask/000.png        # uint8 {0,255}: 255 where a ray hits geometry
  mesh.ply            # GT geometry in WORLD coordinates (all objects + ground)
```

## Conventions

- World frame: **z up**, metres. Scene centred near the origin.
- `bbox` is the **region of interest**, not the extent of all geometry: it holds every object plus the ground area around them that casts or receives the shadows we care about (a few metres, e.g. objects' footprint + 1 m margin). The ground plane in `mesh.ply` may extend far beyond it so every camera ray hits something. The trainer uses `bbox` for random init and for the light camera's footprint, so a huge bbox wrecks shadow-map resolution.
- Cameras: OpenCV convention (x right, y down, z forward). `c2w` is a 4x4 camera-to-world matrix.
- Pinhole intrinsics `fx, fy, cx, cy`, image size `w, h`. Default 512x512.
- Background (pixels with no hit) is **black (0,0,0)** in `images/`. The trainer composites onto black.
- **Pixel centres** (added by datagen): the ray of pixel `(u, v)` (column, row, 0-based) goes through image point `(u + 0.5, v + 0.5)`, i.e. `x_cam = (u + 0.5 − cx) / fx`. `cx = w/2, cy = h/2` is the image centre. This matches gsplat. Use the same when unprojecting `depth/`.
- **Colour encoding** (added by datagen): `images/` are sRGB-like, `255 · clip(linear)^(1/2.2)`. `S` is computed in linear space. `depth/` and `mask/` come from the centre sample of each pixel (never blended across silhouettes); `images/` and `shadows/` are 3×3 supersampled.

## scene.json

```json
{
  "bbox": [[xmin, ymin, zmin], [xmax, ymax, zmax]],
  "light": {
    "type": "directional",
    "direction": [dx, dy, dz],
    "position": null
  },
  "frames": [
    {"id": "000", "split": "train", "c2w": [[...4x4...]],
     "fx": 0.0, "fy": 0.0, "cx": 0.0, "cy": 0.0, "w": 512, "h": 512}
  ]
}
```

- `light.direction` is a unit vector pointing **from the scene toward the light** (so `n·direction > 0` means a surface faces the light).
- For a point light: `"type": "point"`, `"position": [x, y, z]`, `"direction": null`.
- `split` ∈ {`train`, `test`, `test_near`}. `test_near` are test cameras closer to the scene / between training cameras (where near-camera floaters show up). The trainer builds sparse subsets of `train` itself, so datagen only needs a dense train split (~100 views).

## Shadow map definition

`S(u)` = fraction of *direct* light from the scene light blocked at the surface point seen by pixel `u`.

- Render the direct-light-only image with shadow casting ON (`I_on`) and OFF (`I_off`), ambient = 0. Then `S = 1 − I_on / I_off` where `I_off > eps`.
- Surfaces facing away from the light (`I_off ≤ eps`, attached shadow): `S = 1`.
- (added by datagen) `I_on` / `I_off` are rendered with a **white material and geometric normals**, so `S` is purely geometric: defined on black surfaces too (an albedo-weighted ratio would mark lit black objects as attached shadow), and independent of asset shading normals. "Faces away from the light" means the geometric normal (camera-facing side) has `n·l ≤ 0`.
- Background pixels (no hit): `S = 0`, with mask = 0. The trainer ignores them.
- Grey values come from soft shadows (a light with a non-zero angular size) and anti-aliasing at shadow edges. Hard shadows are fine.
