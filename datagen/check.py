"""Sanity checks for a generated synthetic scene (see docs/data_format.md).

  python -m datagen.check data/tabletop

1. Files and scene.json fields are complete and well-formed.
2. Visual grid (RGB / shadow / depth / mask) -> logs/datagen_check_<scene>.png (under the repository root)
3. Depth reprojection: unproject masked depth with intrinsics + c2w (pixel centres at
   u+0.5, v+0.5) and measure the distance to mesh.ply. Median should be ~0.
4. Independent shadow check: for reprojected points whose S is exactly 0 or 1, cast a
   fresh shadow ray toward the light and compare with S. Also checks the light
   direction convention (lit pixels must have n.l > 0).
Exit code 1 if any check fails.
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import cv2
import imageio.v2 as imageio
import numpy as np
import trimesh


def load(d, fid):
    rgb = imageio.imread(f"{d}/images/{fid}.png")
    S = cv2.imread(f"{d}/shadows/{fid}.png", cv2.IMREAD_UNCHANGED).astype(np.float64) / 65535.0
    depth = np.load(f"{d}/depth/{fid}.npy")
    mask = imageio.imread(f"{d}/mask/{fid}.png") > 127
    return rgb, S, depth, mask


def unproject(fr, depth, mask, n=None, rng=None):
    v, u = np.nonzero(mask)
    if n is not None and len(u) > n:
        sel = rng.choice(len(u), n, replace=False)
        u, v = u[sel], v[sel]
    z = depth[v, u]
    x = (u + 0.5 - fr["cx"]) / fr["fx"] * z
    y = (v + 0.5 - fr["cy"]) / fr["fy"] * z
    pc = np.stack([x, y, z, np.ones_like(z)], 1)
    pw = (np.asarray(fr["c2w"]) @ pc.T).T[:, :3]
    return pw, u, v


def colorize_depth(d, m):
    out = np.zeros(d.shape + (3,), np.uint8)
    if m.any():
        lo, hi = np.percentile(d[m], [1, 99])
        x = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
        out = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
        out[~m] = 0
    return out


def main(d):
    d = os.path.abspath(d)
    ok = True
    meta = json.load(open(f"{d}/scene.json"))
    frames = meta["frames"]
    name = os.path.basename(d.rstrip("/"))

    # ---- 1. structure
    for k in ("bbox", "light", "frames"):
        assert k in meta, f"scene.json missing {k}"
    splits = {s: sum(f["split"] == s for f in frames) for s in ("train", "test", "test_near")}
    missing = [f["id"] for f in frames for sub, ext in (("images", "png"), ("shadows", "png"), ("depth", "npy"), ("mask", "png"))
               if not os.path.exists(f"{d}/{sub}/{f['id']}.{ext}")]
    L = meta["light"]
    if L["type"] == "directional":
        l = np.asarray(L["direction"], float)
        unit = abs(np.linalg.norm(l) - 1) < 1e-6
    else:
        unit = L["position"] is not None
    print(f"[1] frames={len(frames)} splits={splits} missing_files={len(missing)} light={L['type']} ok_light={unit}")
    ok &= not missing and unit and all(splits.values())

    mesh = trimesh.load(f"{d}/mesh.ply", process=False)
    isect = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)

    # ---- 2. visual grid
    pick = []
    for s in ("train", "train", "test", "test_near"):
        cands = [f for f in frames if f["split"] == s and f not in pick]
        pick.append(cands[len(cands) // 3 if pick and s == "train" else 0])
    bb = np.asarray(meta["bbox"])
    ext = bb[1] - bb[0]
    print(f"[1b] bbox (ROI) extent = {np.round(ext, 2).tolist()} m")
    ok &= bool(np.all(ext > 0) and ext.max() < 20)
    if L["type"] == "point":
        inside = bool(np.all(np.asarray(L["position"]) > bb[0]) and np.all(np.asarray(L["position"]) < bb[1]))
        print(f"[1d] point light {np.round(L['position'], 3).tolist()} inside bbox: {inside}")
        ok &= inside
    rows = []
    for fr in pick:
        rgb, S, depth, mask = load(d, fr["id"])
        bg = cv2.erode((~mask).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # away from AA edges
        if bg.any() and rgb[bg].max() > 0:
            print(f"[1c] FAIL: non-black background in {fr['id']}")
            ok = False
        sh = np.repeat((S[..., None] * 255).astype(np.uint8), 3, 2)
        mk = np.repeat((mask[..., None] * 255).astype(np.uint8), 3, 2)
        row = np.concatenate([rgb, sh, colorize_depth(depth, mask), mk], 1)
        cv2.putText(row, f"{fr['id']} {fr['split']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        rows.append(row)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    grid_path = os.path.join(root, "logs", f"datagen_check_{name}.png")
    os.makedirs(os.path.dirname(grid_path), exist_ok=True)
    imageio.imwrite(grid_path, np.concatenate(rows, 0))
    print(f"[2] grid -> {grid_path}")

    # ---- 3 + 4. reprojection and independent shadow check
    rng = np.random.default_rng(0)
    sub = frames[:: max(1, len(frames) // 18)]
    dists, agree, n_cmp, conv_bad, n_lit, grey = [], 0, 0, 0, 0, []
    for fr in sub:
        rgb, S, depth, mask = load(d, fr["id"])
        grey.append(np.mean((S[mask] > 0.01) & (S[mask] < 0.99)))
        pw, u, v = unproject(fr, depth, mask, n=4000 if len(mesh.faces) < 300000 else 1500, rng=rng)
        cp, dist, tri = trimesh.proximity.closest_point(mesh, pw)
        dists.append(dist)
        s = S[v, u]
        n = mesh.face_normals[tri]
        cam = np.asarray(fr["c2w"])[:3, 3]
        n[np.sum(n * (cam[None] - pw), 1) < 0] *= -1        # face the camera
        if L["type"] == "directional":
            ldir = np.repeat(l[None], len(pw), 0)
        else:
            lv = np.asarray(L["position"])[None] - pw
            ldir = lv / np.linalg.norm(lv, axis=1, keepdims=True)
        ndl = np.sum(n * ldir, 1)
        lit = s <= 1e-4
        n_lit += lit.sum()
        conv_bad += np.sum(lit & (ndl <= 0))
        # compare only non-attached points with an unambiguous S (exactly 0 or 1)
        cmp = ((s <= 1e-4) | (s >= 1 - 1e-4)) & (ndl > 0.05)
        if cmp.any():
            org = pw[cmp] + 2e-3 * n[cmp]
            if L["type"] == "directional":
                blocked = isect.intersects_any(org, ldir[cmp])
            else:  # point light: blocked only if the first hit is before the light
                ldist = np.linalg.norm(np.asarray(L["position"])[None] - org, axis=1)
                bl, bray, _ = isect.intersects_location(org, ldir[cmp], multiple_hits=False)
                blocked = np.zeros(len(org), bool)
                blocked[bray] = np.linalg.norm(bl - org[bray], axis=1) < ldist[bray] - 2e-3
            agree += np.sum(blocked == (s[cmp] > 0.5))
            n_cmp += cmp.sum()
    dists = np.concatenate(dists)
    med, p99, mx = np.median(dists), np.percentile(dists, 99), dists.max()
    ok3 = med < 1e-3 and p99 < 1e-2
    print(f"[3] depth reprojection to mesh.ply over {len(sub)} views, {len(dists)} pts: "
          f"median={med:.2e} m  p99={p99:.2e} m  max={mx:.2e} m  -> {'PASS' if ok3 else 'FAIL'}")
    ok &= ok3
    conv_frac = conv_bad / max(n_lit, 1)
    ok4a = conv_frac < 0.005
    print(f"[4a] light convention: lit pixels with n.l<=0: {conv_frac:.4%} -> {'PASS' if ok4a else 'FAIL'}")
    ok &= ok4a
    if n_cmp:
        acc = agree / n_cmp
        ok4b = acc > 0.995
        print(f"[4b] independent shadow rays vs S on {n_cmp} pts: agreement={acc:.4%} -> {'PASS' if ok4b else 'FAIL'}")
        ok &= ok4b
    print(f"     grey (0<S<1) fraction of masked pixels: {np.mean(grey):.4f}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
