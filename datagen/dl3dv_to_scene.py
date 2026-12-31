"""Convert a DL3DV-10K scene (nerfstudio transforms + COLMAP sparse points) to the shadowgs scene format.

    python -m datagen.dl3dv_to_scene <hash> --out data/dl3dv_<name> [--scale auto|<m per unit>] \
        [--benchmark-dir DL3DV-10K-Benchmark] [--dl3dv-dir DL3DV-ALL-960P] [--colmap-dir DL3DV-ALL-ColmapCache]

Sources (searched in this order; <hash> may be a prefix of the scene hash):
  1. DL3DV-10K-Benchmark: <benchmark-dir>/<hash>/nerfstudio/{images_4, transforms.json, colmap/sparse/0/points3D.bin}
     (or <hash>/gaussian_splat/sparse/0/points3D.bin);
  2. DL3DV-10K 960P: <dl3dv-dir>/<hash>/{images_4, transforms.json} with the COLMAP points from
     <colmap-dir>/<hash>/colmap/sparse/0/points3D.bin.

- images: images_4 (960x540), undistorted with the OPENCV k1,k2,p1,p2 of transforms.json -> pinhole K.
- poses: nerfstudio (OpenGL) c2w -> OpenCV c2w; COLMAP points mapped by applied_transform.
- split: every 8th frame (sorted by name) is a test view, the rest train (no test_near).
- metric scale: "auto" runs the shadow/light predictor on the train views, triangulates the dominant light
  and takes the median ratio predicted distance / triangulated distance (metres per unit); everything is
  then scaled to metres, so the shadow term's metric constants (3 cm bias, 5 cm normal offset) apply.
- init.ply: COLMAP sparse points (xyz in metres, rgb), used with `--init ply`.
- depth/, mask/, surface_pts.npy: written later by scripts/build_reference.py from a dense
  vanilla-3DGS reference (pseudo ground truth for the depth and floater metrics); until then mask is all
  valid pixels and depth is absent.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import cv2
import numpy as np

if __package__ in (None, ""):  # also allow `python datagen/<script>.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BENCH = os.environ.get("DL3DV_BENCHMARK_DIR", "data/raw/DL3DV-10K-Benchmark")
P960 = os.environ.get("DL3DV_960P_DIR", "data/raw/DL3DV-ALL-960P")
CCACHE = os.environ.get("DL3DV_COLMAP_DIR", "data/raw/DL3DV-ALL-ColmapCache")


def find_source(h):
    """(images dir, transforms.json, points3D.bin)"""
    full = [d for d in os.listdir(BENCH) if d.startswith(h)] if os.path.isdir(BENCH) else []
    for d in full:
        ns = f"{BENCH}/{d}/nerfstudio"
        pts = [f"{ns}/colmap/sparse/0/points3D.bin", f"{BENCH}/{d}/gaussian_splat/sparse/0/points3D.bin"]
        pts = next((p for p in pts if os.path.exists(p)), None)
        if os.path.isdir(f"{ns}/images_4") and os.listdir(f"{ns}/images_4") and pts:
            return f"{ns}/images_4", f"{ns}/transforms.json", pts
    full = [d for d in os.listdir(P960) if d.startswith(h)] if os.path.isdir(P960) else []
    for d in full:
        pts = f"{CCACHE}/{d}/colmap/sparse/0/points3D.bin"
        tj = f"{P960}/{d}/transforms.json"
        if os.path.exists(pts) and os.path.exists(tj):
            return f"{P960}/{d}/images_4", tj, pts
    raise FileNotFoundError(h)


def read_points3d_bin(path):
    xyz, rgb, err = [], [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid, x, y, z, r, g, b, e = struct.unpack("<QdddBBBd", f.read(43))
            tl = struct.unpack("<Q", f.read(8))[0]
            f.seek(8 * tl, 1)
            xyz.append((x, y, z)); rgb.append((r, g, b)); err.append(e)
    return np.asarray(xyz), np.asarray(rgb, np.uint8), np.asarray(err)


def write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\n"
                f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
        a = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        a["x"], a["y"], a["z"] = xyz.T; a["r"], a["g"], a["b"] = rgb.T
        f.write(a.tobytes())


def main():
    global BENCH, P960, CCACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("hash")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", default="auto", help="'auto' (from the predictor's light distance) or metres per unit")
    ap.add_argument("--ckpt", default=None, help="predictor checkpoint for --scale auto (default: infer.CKPT)")
    ap.add_argument("--benchmark-dir", default=None, help=f"DL3DV-10K-Benchmark root (default {BENCH})")
    ap.add_argument("--dl3dv-dir", default=None, help=f"DL3DV-10K 960P root holding <hash>/ dirs (default {P960})")
    ap.add_argument("--colmap-dir", default=None, help=f"DL3DV COLMAP cache root holding <hash>/ dirs (default {CCACHE})")
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=0, help="subsample frames evenly to at most this many (0 = all)")
    a = ap.parse_args()
    BENCH, P960, CCACHE = a.benchmark_dir or BENCH, a.dl3dv_dir or P960, a.colmap_dir or CCACHE
    img_dir, tj_path, pts_path = find_source(a.hash)
    tj = json.load(open(tj_path))
    frames = sorted(tj["frames"], key=lambda f: f["file_path"])
    if a.max_frames and len(frames) > a.max_frames:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, a.max_frames).round().astype(int)]
    probe = cv2.imread(f"{img_dir}/{os.path.basename(frames[0]['file_path'])}")
    H, W = probe.shape[:2]
    s = W / tj["w"]
    K0 = np.array([[tj["fl_x"] * s, 0, tj["cx"] * s], [0, tj["fl_y"] * s, tj["cy"] * s], [0, 0, 1]])
    dist = np.array([tj.get("k1", 0), tj.get("k2", 0), tj.get("p1", 0), tj.get("p2", 0)])
    K1, roi = cv2.getOptimalNewCameraMatrix(K0, dist, (W, H), 0)  # alpha 0: only valid pixels
    m1, m2 = cv2.initUndistortRectifyMap(K0, dist, None, K1, (W, H), cv2.CV_32FC1)
    A = np.eye(4); A[:3, :] = np.asarray(tj.get("applied_transform", np.eye(4)[:3]))
    flip = np.diag([1.0, -1.0, -1.0, 1.0])

    xyz, rgb, err = read_points3d_bin(pts_path)
    xyz = xyz @ A[:3, :3].T + A[:3, 3]
    keep = err < np.percentile(err, 95)
    xyz, rgb = xyz[keep], rgb[keep]

    os.makedirs(f"{a.out}/images", exist_ok=True)
    os.makedirs(f"{a.out}/mask", exist_ok=True)
    recs, imgs = [], []
    for i, fr in enumerate(frames):
        im = cv2.imread(f"{img_dir}/{os.path.basename(fr['file_path'])}")
        im = cv2.remap(im, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        fid = f"{i:03d}"
        cv2.imwrite(f"{a.out}/images/{fid}.png", im)
        valid = cv2.remap(np.full((H, W), 255, np.uint8), m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        cv2.imwrite(f"{a.out}/mask/{fid}.png", cv2.erode(valid, np.ones((5, 5), np.uint8)))
        c2w = np.asarray(fr["transform_matrix"]) @ flip
        recs.append(dict(id=fid, split="test" if i % a.test_every == 0 else "train", c2w=c2w, src=os.path.basename(fr["file_path"]),
                         fx=float(K1[0, 0]), fy=float(K1[1, 1]), cx=float(K1[0, 2]), cy=float(K1[1, 2]), w=W, h=H))
        imgs.append(im[..., ::-1].copy())

    scale, light_info = 1.0, None
    if a.scale == "auto":
        from shadownet.predictor.infer import CKPT, load, predict, triangulate
        model = load(a.ckpt or CKPT)
        tr = [i for i, r in enumerate(recs) if r["split"] == "train"]
        preds = predict(model, [imgs[i] for i in tr])
        lights = triangulate(preds, [recs[i]["c2w"] for i in tr])
        if not lights:
            raise RuntimeError("no light triangulated; pass --scale")
        scale = float(np.median([l["scale_m_per_unit"] for l in lights[:1]]))
        light_info = lights
    elif a.scale:
        scale = float(a.scale)
    for r in recs:
        r["c2w"] = r["c2w"].copy(); r["c2w"][:3, 3] *= scale
        r["c2w"] = r["c2w"].tolist()
    xyz = xyz * scale
    cams = np.array([r["c2w"] for r in recs])[:, :3, 3]
    lo = np.minimum(np.percentile(xyz, 2, axis=0), cams.min(0))
    hi = np.maximum(np.percentile(xyz, 98, axis=0), cams.max(0))
    pad = 0.05 * (hi - lo)
    write_ply(f"{a.out}/init.ply", xyz.astype(np.float32), rgb)
    meta = dict(bbox=[(lo - pad).tolist(), (hi + pad).tolist()], scene=f"DL3DV/{a.hash}", renderer="real (DL3DV-10K, iPhone/camera video)",
                source=dict(images=img_dir, transforms=tj_path, points=pts_path), metric_scale_m_per_unit=scale,
                light=None, frames=recs, real=True)
    if light_info:
        meta["light"] = dict(type="point", direction=None, position=(np.asarray(light_info[0]["position"]) * scale).tolist())
        meta["light_triangulation_units"] = light_info
    json.dump(meta, open(f"{a.out}/scene.json", "w"))
    print(a.out, f"{len(recs)} frames ({sum(r['split'] == 'train' for r in recs)} train), {len(xyz)} points, scale {scale:.3f} m/unit, "
          f"bbox {np.round(hi - lo, 2).tolist()} m")


if __name__ == "__main__":
    main()
