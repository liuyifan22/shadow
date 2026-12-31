"""Pseudo ground truth for a real scene (DL3DV) from a dense 3DGS reference reconstruction.

    # 1. dense reference on all train views
    python -m shadowgs.train --data data/dl3dv_coffee --out outputs/dl3dv_coffee/reference --init ply
    # 2. reference depth + surface points into the scene dir
    python scripts/build_reference.py data/dl3dv_coffee outputs/dl3dv_coffee/reference/gaussians.pt

Renders the reference from every view (train and test) and writes into the scene dir:
  depth/{id}.npy     reference z-depth (float16), 0 where reference alpha < 0.5 or outside the valid mask
  surface_pts.npy    back-projected reference surface points (float32), the "mesh" for floater distances
  reference.json     which run, how many points
The reference is trained on all train views (not the test views), so test-view depth is a held-out
prediction of the reference, not a fit. Methods are trained on sparse subsets of the same train views.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shadowgs.data import Scene, backproject  # noqa: E402
from shadowgs.train import render  # noqa: E402


@torch.no_grad()
def main(scene_dir, ckpt, pts_per_view=20000, sh_degree=3):
    scene = Scene(scene_dir, "cuda")
    sd = torch.load(ckpt, map_location="cuda")
    params = {k: v.cuda() for k, v in sd.items()}
    os.makedirs(f"{scene_dir}/depth", exist_ok=True)
    pts = []
    g = torch.Generator(device="cuda").manual_seed(0)
    for v in scene.views:
        _, depth, alpha, _ = render(params, v, sh_degree)
        d = torch.where((alpha > 0.5) & v.mask, depth, torch.zeros_like(depth))
        np.save(f"{scene_dir}/depth/{v.id}.npy", d.cpu().numpy().astype(np.float16))
        ys, xs = torch.nonzero(d > 0, as_tuple=True)
        if ys.numel():
            sel = torch.randint(0, ys.numel(), (min(pts_per_view, ys.numel()),), generator=g, device="cuda")
            pts.append(backproject(v, d, torch.stack([xs[sel], ys[sel]], 1)).cpu().numpy())
    P = np.concatenate(pts).astype(np.float32)
    np.save(f"{scene_dir}/surface_pts.npy", P)
    json.dump(dict(reference=ckpt, n_points=int(len(P)), pts_per_view=pts_per_view), open(f"{scene_dir}/reference.json", "w"), indent=1)
    print(scene_dir, len(scene.views), "views,", len(P), "surface points")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
