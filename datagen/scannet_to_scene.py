"""Convert a ScanNet scene (frames_25k subset + vh_clean_2 GT mesh) to the shadowgs scene format.

    python -m datagen.scannet_to_scene scene0465_00 --out data/scannet_0465 [--n-train 20] [--downscale 2] \
        [--scannet-dir data/raw/scannet]

Source (read-only) under --scannet-dir / $SCANNET_DIR (default data/raw/scannet):
  frames_25k/scannet_frames_25k/<scene>/color/*.jpg (1296x968, every 100th frame), depth/*.png (640x480, mm),
  pose/*.txt (4x4 camera-to-world, OpenCV axes, metres), intrinsics_{color,depth}.txt
  scans/<scene>/<scene>_vh_clean_2.ply (GT mesh, metric, same world frame as the poses)

Output:
- images/: colour downscaled by --downscale (default 2 -> 648x484), pinhole K scaled accordingly
  (ScanNet ships no distortion coefficients; none applied).
- split: --n-train evenly spaced frames (sorted by frame number) are "train", every other frame "test"
  (no test_near), so `--n-train 20` trains on exactly these 20 views.
- mesh.ply: vh_clean_2 (vertex colours kept). Used for the floater metric (MeshDistance).
- depth/: z-depth ray-cast from mesh.ply for every view (embree), 0 = no hit. Eval only.
- mask/: test views = mesh hit (holes in the scan, e.g. unscanned ceiling, windows, are excluded from
  every eval metric); train views = all pixels (the mask is read by the shadow term on train views, so a
  hit mask there would leak GT geometry into training). Free-space floater counting in a train view's
  hole sees depth 0 there and never flags a Gaussian (conservative).
- bbox: mesh bounds (no pad; the metrics pad it themselves).
- init.ply: sensor depth of the train views only, back-projected (depth intrinsics, same pose), coloured
  from the colour frame, voxel-thinned and subsampled to --n-init points (RGB-D scan init; never the mesh).
- light: placeholder point light (bbox centre, 0.3 m below the top) for the vanilla scene; the predicted
  twin (python -m shadownet.predictor.infer scene data/scannet_<id>) replaces it with the triangulated light.
- check.json: per-view mesh-vs-sensor depth agreement (median |dz| where both are valid) and hole fraction
  (sensor valid but mesh miss), at the depth camera's resolution.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import trimesh

ROOT = os.environ.get("SCANNET_DIR", "data/raw/scannet")


def write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\n"
                f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
        a = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        a["x"], a["y"], a["z"] = xyz.T
        a["r"], a["g"], a["b"] = rgb.T
        f.write(a.tobytes())


def raycast_depth(isect, c2w, K, W, H, step=1):
    """z-depth [H/step, W/step] of the mesh seen from (c2w, K); 0 = miss."""
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    h, w = ys.shape
    d = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(xs, float)], -1).reshape(-1, 3)
    dirs = d @ c2w[:3, :3].T
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    org = np.repeat(c2w[None, :3, 3], len(dirs), 0)
    locs, iray, _ = isect.intersects_location(org, dirs, multiple_hits=False)
    z = np.zeros(len(dirs), np.float32)
    z[iray] = ((locs - c2w[:3, 3]) @ c2w[:3, 2]).astype(np.float32)
    return z.reshape(h, w)


def covisibility(out, min_cover, tol_abs=0.05, tol_rel=0.02):
    """Restrict evaluation to what the train views saw (frames_25k keeps every 100th frame, so with 20 of ~60 frames
    many test views look at regions no train view covers; DL3DV test frames sit between dense train frames instead).
    Non-train pixel = covered if its mesh point projects inside some train view with matching mesh depth
    (|dz| < max(tol_abs, tol_rel * z)). Non-train mask := mesh hit & covered; frames whose covered fraction of all
    pixels is < min_cover get split "uncovered" (no image/depth metrics; their covered pixels still count for the
    free-space floater test, like every other view). Train views keep the all-pixel mask. Idempotent."""
    meta = json.load(open(f"{out}/scene.json"))
    fr = meta["frames"]
    K = lambda f: np.array([[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1.0]])  # noqa: E731
    tr = [f for f in fr if f["split"] == "train"]
    trd = [np.load(f"{out}/depth/{f['id']}.npy") for f in tr]
    trw2c = [np.linalg.inv(np.asarray(f["c2w"])) for f in tr]
    stats = {}
    for f in fr:
        if f["split"] == "train":
            continue
        z = np.load(f"{out}/depth/{f['id']}.npy")
        H, W = z.shape
        ys, xs = np.nonzero(z > 0)
        zz = z[ys, xs]
        Kf, c2w = K(f), np.asarray(f["c2w"])
        pc = np.stack([(xs + 0.5 - Kf[0, 2]) / Kf[0, 0] * zz, (ys + 0.5 - Kf[1, 2]) / Kf[1, 1] * zz, zz], 1)
        pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
        cov = np.zeros(len(pw), bool)
        for t, d, w2c in zip(tr, trd, trw2c):
            p = pw @ w2c[:3, :3].T + w2c[:3, 3]
            Kt = K(t)
            u = Kt[0, 0] * p[:, 0] / np.maximum(p[:, 2], 1e-6) + Kt[0, 2]
            v = Kt[1, 1] * p[:, 1] / np.maximum(p[:, 2], 1e-6) + Kt[1, 2]
            ok = (p[:, 2] > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            dt = np.zeros(len(p), np.float32)
            dt[ok] = d[v[ok].astype(int), u[ok].astype(int)]
            cov |= ok & (dt > 0) & (np.abs(p[:, 2] - dt) < np.maximum(tol_abs, tol_rel * p[:, 2]))
        m = np.zeros((H, W), bool)
        m[ys[cov], xs[cov]] = True
        cv2.imwrite(f"{out}/mask/{f['id']}.png", m.astype(np.uint8) * 255)
        frac = float(m.mean())
        f["split"] = "test" if frac >= min_cover else "uncovered"
        f["cover"] = frac
        stats[f["id"]] = frac
    meta["mask_note"] = ("train: all pixels; test/uncovered: mesh hit & covisible with a train view "
                         f"(|dz| < max({tol_abs} m, {tol_rel} z)); test = covered fraction >= {min_cover}")
    meta["min_cover"] = min_cover
    json.dump(meta, open(f"{out}/scene.json", "w"))
    pred = f"{out}_pred/scene.json"
    if os.path.exists(pred):  # keep the predicted twin's splits in sync (its mask/ is a symlink to ours)
        pm = json.load(open(pred))
        by = {f["id"]: f for f in fr}
        for f in pm["frames"]:
            f["split"], f["cover"] = by[f["id"]]["split"], by[f["id"]].get("cover")
        pm["mask_note"], pm["min_cover"] = meta["mask_note"], min_cover
        json.dump(pm, open(pred, "w"))
    v = np.array(list(stats.values()))
    return dict(n_test=int((v >= min_cover).sum()), n_uncovered=int((v < min_cover).sum()),
                cover_mean_all=float(v.mean()), cover_mean_test=float(v[v >= min_cover].mean()) if (v >= min_cover).any() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--n-init", type=int, default=100_000)
    ap.add_argument("--max-depth", type=float, default=8.0, help="sensor depth beyond this (m) is ignored for init.ply")
    ap.add_argument("--min-cover", type=float, default=0.7, help="test frame needs this fraction of pixels covisible with train")
    ap.add_argument("--covis-only", action="store_true", help="only (re)run the covisibility pass on an existing --out")
    ap.add_argument("--scannet-dir", default=None, help=f"ScanNet root with frames_25k/ and scans/ (default {ROOT})")
    a = ap.parse_args()
    root = a.scannet_dir or ROOT
    if a.covis_only:
        print(json.dumps(dict(scene=a.scene, **covisibility(a.out, a.min_cover))))
        return
    src = f"{root}/frames_25k/scannet_frames_25k/{a.scene}"
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(f"{src}/pose"))
    poses = {n: np.loadtxt(f"{src}/pose/{n}.txt") for n in names}
    names = [n for n in names if np.isfinite(poses[n]).all()]
    dropped = len(poses) - len(names)
    Kc = np.loadtxt(f"{src}/intrinsics_color.txt")[:3, :3]
    Kd = np.loadtxt(f"{src}/intrinsics_depth.txt")[:3, :3]
    probe = cv2.imread(f"{src}/color/{names[0]}.jpg")
    H0, W0 = probe.shape[:2]
    W, H = W0 // a.downscale, H0 // a.downscale
    K = Kc.copy()
    K[0] *= W / W0
    K[1] *= H / H0
    train = set(np.linspace(0, len(names) - 1, a.n_train).round().astype(int).tolist())

    mesh = trimesh.load(f"{root}/scans/{a.scene}/{a.scene}_vh_clean_2.ply", force="mesh", process=False)
    isect = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    for d in ("images", "depth", "mask"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    mesh.export(f"{a.out}/mesh.ply")

    recs, init_xyz, init_rgb, checks = [], [], [], []
    for i, n in enumerate(names):
        fid = f"{i:03d}"
        split = "train" if i in train else "test"
        c2w = poses[n]
        im = cv2.imread(f"{src}/color/{n}.jpg")
        im_s = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{a.out}/images/{fid}.png", im_s)
        z = raycast_depth(isect, c2w, K, W, H)
        np.save(f"{a.out}/depth/{fid}.npy", z)
        mask = (z > 0) if split == "test" else np.ones_like(z, bool)
        cv2.imwrite(f"{a.out}/mask/{fid}.png", mask.astype(np.uint8) * 255)
        # sensor depth: agreement with the mesh, and (train views) init points
        ds = cv2.imread(f"{src}/depth/{n}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        hd, wd = ds.shape
        zm = raycast_depth(isect, c2w, Kd, wd, hd, step=2)
        dsub = ds[::2, ::2]
        both = (dsub > 0) & (zm > 0)
        sens = dsub > 0
        checks.append(dict(id=fid, src=n, split=split, med_abs_dz=float(np.median(np.abs(dsub[both] - zm[both]))) if both.any() else None,
                           med_dz=float(np.median(dsub[both] - zm[both])) if both.any() else None,
                           hole_frac=float((sens & (zm <= 0)).sum() / max(sens.sum(), 1)),
                           mesh_miss_frac_color=float((z <= 0).mean()), sensor_valid_frac=float(sens.mean())))
        if split == "train":
            ys, xs = np.nonzero((ds > 0) & (ds < a.max_depth))
            zz = ds[ys, xs]
            pc = np.stack([(xs + 0.5 - Kd[0, 2]) / Kd[0, 0] * zz, (ys + 0.5 - Kd[1, 2]) / Kd[1, 1] * zz, zz], 1)
            pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
            u = (pc[:, 0] / pc[:, 2]) * Kc[0, 0] + Kc[0, 2]
            v = (pc[:, 1] / pc[:, 2]) * Kc[1, 1] + Kc[1, 2]
            ok = (u >= 0) & (u < W0 - 1) & (v >= 0) & (v < H0 - 1)
            init_xyz.append(pw[ok])
            init_rgb.append(im[v[ok].astype(int), u[ok].astype(int)][:, ::-1])
        recs.append(dict(id=fid, split=split, c2w=c2w.tolist(), src=n, fx=float(K[0, 0]), fy=float(K[1, 1]),
                         cx=float(K[0, 2]), cy=float(K[1, 2]), w=W, h=H))
        print(f"\r{a.scene} {i + 1}/{len(names)}", end="", flush=True)
    print()

    xyz = np.concatenate(init_xyz)
    rgb = np.concatenate(init_rgb).astype(np.uint8)
    # voxel-thin (1 cm) so overlapping views do not dominate, then subsample
    key = np.floor(xyz / 0.01).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    xyz, rgb = xyz[first], rgb[first]
    rng = np.random.default_rng(0)
    if len(xyz) > a.n_init:
        sel = rng.choice(len(xyz), a.n_init, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    write_ply(f"{a.out}/init.ply", xyz.astype(np.float32), rgb)

    lo, hi = mesh.bounds
    light = dict(type="point", direction=None, position=[float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(hi[2] - 0.3)])
    meta = dict(bbox=[lo.tolist(), hi.tolist()], scene=f"ScanNet/{a.scene}", renderer="real (ScanNet v2, Structure sensor RGB-D)",
                source=dict(frames=src, mesh=f"{root}/scans/{a.scene}/{a.scene}_vh_clean_2.ply"), metric_scale_m_per_unit=1.0,
                light=light, light_note="placeholder (unused without a shadow term); the _pred twin triangulates the light",
                mask_note="test: mesh hit; train: all pixels", frames=recs, real=True, mesh_bounds=[lo.tolist(), hi.tolist()],
                dropped_nonfinite_poses=dropped)
    json.dump(meta, open(f"{a.out}/scene.json", "w"))
    meds = [c["med_abs_dz"] for c in checks if c["med_abs_dz"] is not None]
    summ = dict(scene=a.scene, n_frames=len(recs), n_train=len(train), dropped_nonfinite_poses=dropped, init_points=len(xyz),
                bbox_size_m=np.round(hi - lo, 2).tolist(), median_abs_dz_m=float(np.median(meds)),
                p90_abs_dz_m=float(np.percentile(meds, 90)), median_dz_m=float(np.median([c["med_dz"] for c in checks if c["med_dz"] is not None])),
                hole_frac=float(np.mean([c["hole_frac"] for c in checks])),
                mesh_miss_frac_color=float(np.mean([c["mesh_miss_frac_color"] for c in checks])))
    summ.update(covisibility(a.out, a.min_cover))
    json.dump(dict(summary=summ, views=checks), open(f"{a.out}/check.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
