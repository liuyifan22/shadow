"""Convert a 3RScan scan (sequence.zip RGB-D frames + mesh.refined.v2.obj GT mesh) to the shadowgs scene format.

    python -m datagen.threerscan_to_scene <scan id> --out data/3rscan_<short> [--n-frames 60] [--n-train 20] [--scale 0.8] \
        [--root data/raw/3rscan]

Source (read-only) under --root / $THREERSCAN_DIR (default data/raw/3rscan):
  sequences/<id>/sequence.zip (read in place, never unpacked): _info.txt, frame-XXXXXX.{color.jpg 960x540,
  depth.pgm 224x172 mm, pose.txt camera-to-world in the mesh frame, OpenCV axes, metres}
  scans/<id>/mesh.refined.v2.obj (+ texture): GT mesh, z up.
Same conventions as datagen/scannet_to_scene.py (mesh = GT, ray-cast depth for eval only, train masks all pixels,
init.ply from train-view sensor depth only, covisibility test masks, metric scale 1), plus:
- frame pool: the sequence is cut into --n-frames equal chunks and the sharpest frame (variance of Laplacian) of
  each chunk is kept (Tango video has motion blur); --n-train of these, evenly spaced, are train.
- orientation: Tango frames are stored sideways. Each scene is rotated by k*90 deg (majority vote over frames of
  where world +z points in the image) so that up is image -y; K and the camera axes are rotated with the image.
- images scaled by --scale (default 0.8: 960x540 -> 432x768 portrait after rotation).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile

import cv2
import numpy as np
import trimesh

if __package__ in (None, ""):  # also allow `python datagen/<script>.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen.scannet_to_scene import covisibility, raycast_depth, write_ply  # noqa: E402

ROOT = os.environ.get("THREERSCAN_DIR", "data/raw/3rscan")


def rot_cw(img_hw, K, c2w):
    """One 90 deg clockwise image rotation: (u, v) -> (H-1-v, u). New x = -old y, new y = old x."""
    H, W = img_hw
    K2 = np.array([[K[1, 1], 0, H - K[1, 2]], [0, K[0, 0], K[0, 2]], [0, 0, 1.0]])
    c = c2w.copy()
    c[:3, 0], c[:3, 1] = -c2w[:3, 1], c2w[:3, 0]
    return (W, H), K2, c


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--scale", type=float, default=0.8)
    ap.add_argument("--n-init", type=int, default=100_000)
    ap.add_argument("--max-depth", type=float, default=6.0)
    ap.add_argument("--min-cover", type=float, default=0.7)
    ap.add_argument("--root", default=None, help=f"3RScan root with sequences/ and scans/ (default {ROOT})")
    a = ap.parse_args()
    ROOT = a.root or ROOT
    z = zipfile.ZipFile(f"{ROOT}/sequences/{a.scan}/sequence.zip")
    info = dict(l.split(" = ", 1) for l in z.read("_info.txt").decode().strip().splitlines())
    Kc0 = np.array(info["m_calibrationColorIntrinsic"].split(), float).reshape(4, 4)[:3, :3]
    Kd = np.array(info["m_calibrationDepthIntrinsic"].split(), float).reshape(4, 4)[:3, :3]
    names = sorted(n[:-len(".color.jpg")] for n in z.namelist() if n.endswith(".color.jpg"))
    poses, sharp, dropped = {}, {}, 0
    for n in names:
        try:
            P = np.array(z.read(f"{n}.pose.txt").decode().split(), float).reshape(4, 4)
        except KeyError:
            P = np.full((4, 4), np.nan)
        if not np.isfinite(P).all():
            dropped += 1
            continue
        poses[n] = P
        g = cv2.imdecode(np.frombuffer(z.read(f"{n}.color.jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
        sharp[n] = float(cv2.Laplacian(cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA), cv2.CV_64F).var())
    valid = [n for n in names if n in poses]
    chunks = np.array_split(np.arange(len(valid)), a.n_frames)
    pool = [valid[c[np.argmax([sharp[valid[j]] for j in c])]] for c in chunks if len(c)]
    # orientation: where world up (+z) points in the stored image
    ups = np.array([poses[n][:3, :3].T @ np.array([0, 0, 1.0]) for n in pool])[:, :2].mean(0)  # (x, y) in camera
    # want up = -y. up ~ -x -> 1 CW turn; up ~ +y -> 2; up ~ +x -> 3; up ~ -y -> 0
    k = int({(-1, 0): 1, (0, 1): 2, (1, 0): 3, (0, -1): 0}[tuple(np.sign(np.round(ups / np.abs(ups).max())).astype(int))
                                                             if np.abs(ups).max() > 0 else (0, -1)])
    W0, H0 = int(info["m_colorWidth"]), int(info["m_colorHeight"])
    Ws, Hs = round(W0 * a.scale), round(H0 * a.scale)
    Ks = Kc0.copy()
    Ks[0] *= Ws / W0
    Ks[1] *= Hs / H0
    train = set(np.linspace(0, len(pool) - 1, a.n_train).round().astype(int).tolist())

    mesh = trimesh.load(f"{ROOT}/scans/{a.scan}/mesh.refined.v2.obj", force="mesh", process=False)
    isect = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    for d in ("images", "depth", "mask"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    mesh.export(f"{a.out}/mesh.ply")

    recs, init_xyz, init_rgb, checks = [], [], [], []
    for i, n in enumerate(pool):
        fid, split, P = f"{i:03d}", ("train" if i in train else "test"), poses[n]
        im0 = cv2.imdecode(np.frombuffer(z.read(f"{n}.color.jpg"), np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im0, (Ws, Hs), interpolation=cv2.INTER_AREA)
        hw, K, c2w = (Hs, Ws), Ks.copy(), P.copy()
        for _ in range(k):
            im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
            hw, K, c2w = rot_cw(hw, K, c2w)
        H, W = im.shape[:2]
        cv2.imwrite(f"{a.out}/images/{fid}.png", im)
        zr = raycast_depth(isect, c2w, K, W, H)
        np.save(f"{a.out}/depth/{fid}.npy", zr)
        cv2.imwrite(f"{a.out}/mask/{fid}.png", np.full((H, W), 255, np.uint8))  # covisibility() rewrites non-train masks
        ds = cv2.imdecode(np.frombuffer(z.read(f"{n}.depth.pgm"), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        hd, wd = ds.shape
        zm = raycast_depth(isect, P, Kd, wd, hd)
        both, sens = (ds > 0) & (zm > 0), ds > 0
        checks.append(dict(id=fid, src=n, split=split, sharp=sharp[n],
                           med_abs_dz=float(np.median(np.abs(ds[both] - zm[both]))) if both.any() else None,
                           med_dz=float(np.median(ds[both] - zm[both])) if both.any() else None,
                           hole_frac=float((sens & (zm <= 0)).sum() / max(sens.sum(), 1)),
                           mesh_miss_frac_color=float((zr <= 0).mean()), sensor_valid_frac=float(sens.mean())))
        if split == "train":
            ys, xs = np.nonzero((ds > 0) & (ds < a.max_depth))
            zz = ds[ys, xs]
            pc = np.stack([(xs + 0.5 - Kd[0, 2]) / Kd[0, 0] * zz, (ys + 0.5 - Kd[1, 2]) / Kd[1, 1] * zz, zz], 1)
            pw = pc @ P[:3, :3].T + P[:3, 3]
            u = pc[:, 0] / pc[:, 2] * Kc0[0, 0] + Kc0[0, 2]
            v = pc[:, 1] / pc[:, 2] * Kc0[1, 1] + Kc0[1, 2]
            ok = (u >= 0) & (u < W0 - 1) & (v >= 0) & (v < H0 - 1)
            init_xyz.append(pw[ok])
            init_rgb.append(im0[v[ok].astype(int), u[ok].astype(int)][:, ::-1])
        recs.append(dict(id=fid, split=split, c2w=c2w.tolist(), src=n, fx=float(K[0, 0]), fy=float(K[1, 1]),
                         cx=float(K[0, 2]), cy=float(K[1, 2]), w=W, h=H))
        print(f"\r{a.scan[:8]} {i + 1}/{len(pool)}", end="", flush=True)
    print()
    xyz = np.concatenate(init_xyz)
    rgb = np.concatenate(init_rgb).astype(np.uint8)
    _, first = np.unique(np.floor(xyz / 0.01).astype(np.int64), axis=0, return_index=True)
    xyz, rgb = xyz[first], rgb[first]
    if len(xyz) > a.n_init:
        sel = np.random.default_rng(0).choice(len(xyz), a.n_init, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    write_ply(f"{a.out}/init.ply", xyz.astype(np.float32), rgb)
    lo, hi = mesh.bounds
    light = dict(type="point", direction=None, position=[float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(hi[2] - 0.3)])
    meta = dict(bbox=[lo.tolist(), hi.tolist()], scene=f"3RScan/{a.scan}", renderer="real (3RScan, Google Tango RGB-D)",
                source=dict(sequence=f"{ROOT}/sequences/{a.scan}/sequence.zip", mesh=f"{ROOT}/scans/{a.scan}/mesh.refined.v2.obj"),
                metric_scale_m_per_unit=1.0, light=light, rotation_cw_quarter_turns=k,
                light_note="placeholder (unused without a shadow term); the _pred twin triangulates the light",
                frames=recs, real=True, mesh_bounds=[lo.tolist(), hi.tolist()], dropped_nonfinite_poses=dropped,
                n_source_frames=len(names))
    json.dump(meta, open(f"{a.out}/scene.json", "w"))
    meds = [c["med_abs_dz"] for c in checks if c["med_abs_dz"] is not None]
    summ = dict(scene=a.scan, n_source=len(names), n_frames=len(recs), n_train=len(train), rot_k=k, dropped_nonfinite_poses=dropped,
                init_points=len(xyz), bbox_size_m=np.round(hi - lo, 2).tolist(), median_abs_dz_m=float(np.median(meds)),
                p90_abs_dz_m=float(np.percentile(meds, 90)), median_dz_m=float(np.median([c["med_dz"] for c in checks if c["med_dz"] is not None])),
                hole_frac=float(np.mean([c["hole_frac"] for c in checks])),
                mesh_miss_frac_color=float(np.mean([c["mesh_miss_frac_color"] for c in checks])),
                sharp_median=float(np.median([c["sharp"] for c in checks])))
    summ.update(covisibility(a.out, a.min_cover))
    json.dump(dict(summary=summ, views=checks), open(f"{a.out}/check.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
