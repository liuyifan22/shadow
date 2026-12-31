"""Generate a procedural object scene (tabletop / overhang / room, directional light) in the scene format of
docs/data_format.md; also provides `render_all`, shared by generate_room.py and hm3d_to_scene.py.

  python -m datagen.generate --scene tabletop
  python -m datagen.generate --scene room --light_azim -30 --light_elev 55 --out data/room_l2

Backend: exact ray casting (trimesh + embree) against the GT mesh, so shadows,
depth and mesh.ply are geometrically consistent by construction.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per worker
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from multiprocessing import get_context

import cv2
import imageio.v2 as imageio
import numpy as np
import trimesh

if __package__ in (None, ""):  # also allow `python datagen/<script>.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen import cameras, raycast  # noqa: E402
from datagen.scenes import SCENES, merge  # noqa: E402


def _job(args):
    i, fid, c2w, K, light, opts, out = args
    r = raycast.render_view(np.asarray(c2w), K, light, seed=i, **opts)
    imageio.imwrite(f"{out}/images/{fid}.png", r["rgb"])
    cv2.imwrite(f"{out}/shadows/{fid}.png", np.round(r["shadow"] * 65535).astype(np.uint16))
    np.save(f"{out}/depth/{fid}.npy", r["depth"])
    imageio.imwrite(f"{out}/mask/{fid}.png", (r["mask"] * 255).astype(np.uint8))
    return fid, float(r["mask"].mean()), float(r["shadow"][r["mask"]].mean()) if r["mask"].any() else 0.0


def render_all(out, mesh, shader, cnormals, frames, light, opts, workers=32, tag="scene"):
    """Render every frame in parallel and write images/shadows/depth/mask."""
    for sub in ("images", "shadows", "depth", "mask"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    K_of = lambda fr: {k: fr[k] for k in ("fx", "fy", "cx", "cy", "w", "h")}
    jobs = [(i, fr["id"], fr["c2w"], K_of(fr), light, opts, out) for i, fr in enumerate(frames)]
    t0 = time.time()
    with get_context("fork").Pool(workers, initializer=raycast.init_worker,
                                  initargs=(mesh, shader, cnormals)) as pool:
        stats = []
        for k, s in enumerate(pool.imap_unordered(_job, jobs)):
            stats.append(s)
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print(f"[{tag}] {k + 1}/{len(jobs)} views  {time.time() - t0:.0f}s", flush=True)
    cov = np.array([s[1] for s in stats]); sh = np.array([s[2] for s in stats])
    print(f"done: {out}  faces={len(mesh.faces)}  mask coverage mean={cov.mean():.3f} min={cov.min():.3f}  "
          f"mean S on mask={sh.mean():.3f}  light={light}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=sorted(SCENES))
    ap.add_argument("--out", default=None, help="default: data/<scene>")
    ap.add_argument("--light_type", default="directional", choices=["directional", "point"])
    ap.add_argument("--light_azim", type=float, default=None, help="deg from +x toward +y (scene default)")
    ap.add_argument("--light_elev", type=float, default=None, help="deg above horizon (scene default)")
    ap.add_argument("--light_dist", type=float, default=6.0, help="point light: distance from target")
    ap.add_argument("--sun_radius", type=float, default=0.0, help="angular radius (deg); 0 = hard shadows")
    ap.add_argument("--ambient", type=float, default=0.3)
    ap.add_argument("--ss", type=int, default=3, help="supersampling per axis (odd)")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--fov", type=float, default=40.0)
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=50)
    ap.add_argument("--n_near", type=int, default=30)
    ap.add_argument("--roi_margin", type=float, default=1.0, help="xy margin (m) of bbox around objects")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = a.out or os.path.join(root, "data", a.scene)
    for sub in ("images", "shadows", "depth", "mask"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    spec = SCENES[a.scene]()
    mesh, face_obj = merge(spec.objects)
    az = spec.light_azim if a.light_azim is None else a.light_azim
    el = spec.light_elev if a.light_elev is None else a.light_elev
    ldir = cameras.light_direction(az, el)
    if a.light_type == "directional":
        light = {"type": "directional", "direction": ldir.tolist(), "position": None}
    else:
        light = {"type": "point", "direction": None,
                 "position": (np.asarray(spec.target) + a.light_dist * ldir).tolist()}

    K = cameras.intrinsics(a.res, a.res, a.fov)
    rig = cameras.make_rig(spec, a.n_train, a.n_test, a.n_near, seed=a.seed)
    frames = []
    for i, (split, c2w) in enumerate(rig):
        frames.append({"id": f"{i:03d}", "split": split, "c2w": c2w.tolist(), **K})

    # GT mesh with per-object base colour as vertex colour (for viewing only)
    vcol = np.concatenate([np.tile((np.asarray(o.color) * 255).astype(np.uint8), (len(o.mesh.vertices), 1))
                           for o in spec.objects])
    gt = trimesh.Trimesh(mesh.vertices, mesh.faces, vertex_colors=vcol, process=False)
    gt.export(os.path.join(out, "mesh.ply"))

    # bbox = region of interest (contract): objects' footprint + margin in xy, ground to top + 0.3 in z
    ob = np.array([o.mesh.bounds for o in spec.objects if not o.is_ground])
    lo, hi = ob[:, 0].min(0), ob[:, 1].max(0)
    roi = np.array([[lo[0] - a.roi_margin, lo[1] - a.roi_margin, min(lo[2], 0.0) - 0.05],
                    [hi[0] + a.roi_margin, hi[1] + a.roi_margin, hi[2] + 0.3]])
    sky = (0.0, 0.0, 0.0)  # contract: background is black
    meta = {
        "bbox": roi.tolist(),
        "mesh_bounds": mesh.bounds.tolist(),
        "light": light,
        "frames": frames,
        "scene": a.scene,
        "renderer": "raycast-embree",
        "light_azim_deg": az, "light_elev_deg": el,
        "sun_radius_deg": a.sun_radius,
        "ambient": a.ambient,
        "gamma": 2.2,
        "objects": [o.name for o in spec.objects],
    }
    with open(os.path.join(out, "scene.json"), "w") as f:
        json.dump(meta, f, indent=1)

    opts = dict(ss=a.ss, ambient=a.ambient, sun_radius_deg=a.sun_radius, sky=sky)
    shader, cn = raycast.procedural_setup(mesh, face_obj, spec.objects)
    render_all(out, mesh, shader, cn, frames, light, opts, a.workers, tag=a.scene)


if __name__ == "__main__":
    main()
