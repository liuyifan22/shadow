"""Run the trained shadow/light predictor on a 3DGS scene and build a "predicted-shadow" twin of it.

    python -m shadownet.predictor.infer scene data/ithor_kitchen1 [more scenes] --ckpt checkpoints/patronus_predictor.pt
    python -m shadownet.predictor.infer scene data/ithor_kitchen1 --out outputs/kitchen1_pred   (one scene only)

writes data/ithor_kitchen1_pred/ (sibling; `--suffix` changes the name) with:
  images/ depth/ mask/ mesh.ply ...  symlinks to the source scene (evaluation still uses the source geometry)
  shadows/{id}.png                   predicted combined shadow probability, uint16 (same encoding as GT)
  conf/{id}.png                      per-pixel confidence |2p-1|, uint8
  slots/{id}.npz                     per-slot maps (uint8, half res), brightness b, light vectors (camera frame)
  scene.json                         copy of the source; "light" replaced by the light triangulated from the
                                     per-view predictions (train views only), "light_gt" keeps the original,
                                     "pred" records checkpoint, light error and shadow-map accuracy vs GT
                                     (when the source has GT shadows).
The 3DGS code reads the twin exactly like a normal scene; only train-view shadows enter the loss.
The checkpoint path can also be set with $PATRONUS_PREDICTOR_CKPT.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import cv2
import numpy as np
import torch

from shadownet.predictor.model import ShadowLightNet

CKPT = os.environ.get("PATRONUS_PREDICTOR_CKPT", "checkpoints/patronus_predictor.pt")


def load(ckpt=CKPT, dev="cuda"):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd.get("config", {})
    m = ShadowLightNet(cfg.get("backbone", "vit_base_patch16_dinov3.lvd1689m"), pretrained=False,
                       out_stride=cfg.get("out_stride", 2))
    m.load_state_dict(sd["model"] if "model" in sd else sd)
    return m.to(dev).eval()


def _fit16(img, max_side=512):
    """Resize so the longer side is max_side and both sides are multiples of 16."""
    H, W = img.shape[:2]
    s = max_side / max(H, W)
    h, w = max(16, int(round(H * s / 16)) * 16), max(16, int(round(W * s / 16)) * 16)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) if (h, w) != (H, W) else img


@torch.no_grad()
def predict(model, imgs, bs=8, max_side=512):
    """imgs: list of uint8 [H,W,3] RGB. Returns a list of dicts (numpy) at the network resolution:
    combined [h,w], conf [h,w], shadows [K,h,w], b [K], dir [K,3] (OpenCV camera), dist [K] (m),
    is_area [K], ext [K,2] half-extents (m), normal [K,3]."""
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(imgs), bs):
        chunk = [_fit16(im, max_side) for im in imgs[i:i + bs]]
        x = torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)[-1]
        for j in range(len(chunk)):
            out.append(dict(combined=o["combined"][j].float().cpu().numpy(), conf=o["confidence"][j].float().cpu().numpy(),
                            shadows=o["shadows"][j].float().cpu().numpy(), b=o["brightness"][j].float().cpu().numpy(),
                            dir=o["dir"][j].float().cpu().numpy(), dist=np.exp(o["log_dist"][j].float().cpu().numpy()),
                            is_area=o["is_area"][j].float().cpu().numpy(),
                            ext=np.exp(o["log_ext"][j].float().cpu().numpy()), normal=o["normal"][j].float().cpu().numpy()))
    return out


# ---------------------------------------------------------------- multi-view light triangulation
def _lsq_point(O, D, w):
    """Least-squares intersection of rays o + t d (unit d), weights w."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d, wi in zip(O, D, w):
        P = np.eye(3) - np.outer(d, d)
        A += wi * P; b += wi * P @ o
    return np.linalg.lstsq(A + 1e-9 * np.eye(3), b, rcond=None)[0]


def _ang(P, O, D):
    v = P[None] - O
    n = np.linalg.norm(v, axis=1) + 1e-9
    c = (v * D).sum(1) / n
    return np.degrees(np.arccos(np.clip(c, -1, 1))), n


def triangulate(preds, c2ws, b_thr=0.5, inlier_deg=8.0, max_lights=3, iters=2000, seed=0):
    """Cluster per-view predicted light rays into world lights (RANSAC on ray pairs, then weighted
    least squares). preds: list from predict(); c2ws: matching [4,4] OpenCV camera-to-world.
    Returns lights sorted by support: position, support (#views), mean b, is_area, metres-per-unit
    scale estimate (median predicted distance / triangulated distance), median ray residual (deg)."""
    O, D, W, R, A, V = [], [], [], [], [], []
    for vi, (p, c2w) in enumerate(zip(preds, c2ws)):
        c2w = np.asarray(c2w, np.float64)
        for k in np.nonzero(p["b"] > b_thr)[0]:
            O.append(c2w[:3, 3]); D.append(c2w[:3, :3] @ p["dir"][k]); W.append(p["b"][k]); R.append(p["dist"][k])
            A.append(p["is_area"][k]); V.append(vi)
    if len(O) < 2:
        return []
    O, D, W, R, A, V = map(np.asarray, (O, D, W, R, A, V))
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    alive = np.ones(len(O), bool)
    lights = []
    for _ in range(max_lights):
        idx = np.nonzero(alive)[0]
        if len(idx) < 2:
            break
        best, best_score = None, 0.0
        for _ in range(iters):
            i, j = rng.choice(idx, 2, replace=False)
            if V[i] == V[j]:
                continue
            P = _lsq_point(O[[i, j]], D[[i, j]], [1, 1])
            ang, dist = _ang(P, O[idx], D[idx])
            front = ((P[None] - O[idx]) * D[idx]).sum(1) > 0
            inl = (ang < inlier_deg) & front
            score = W[idx][inl].sum()
            if score > best_score:
                best, best_score = idx[inl], score
        if best is None or len(np.unique(V[best])) < 3:
            break
        P = _lsq_point(O[best], D[best], W[best])
        for _ in range(3):  # re-collect inliers around the refined point
            ang, dist = _ang(P, O[idx], D[idx])
            inl = idx[(ang < inlier_deg) & (((P[None] - O[idx]) * D[idx]).sum(1) > 0)]
            if len(inl) < 2:
                break
            best = inl
            P = _lsq_point(O[best], D[best], W[best])
        ang, dist = _ang(P, O[best], D[best])
        lights.append(dict(position=P.tolist(), support=int(len(np.unique(V[best]))), n_rays=int(len(best)),
                           mean_b=float(W[best].mean()), is_area=float(A[best].mean()),
                           scale_m_per_unit=float(np.median(R[best] / np.maximum(dist, 1e-6))),
                           resid_deg=float(np.median(ang))))
        alive[best] = False
    lights.sort(key=lambda l: -l["support"] * l["mean_b"])
    return lights


# ---------------------------------------------------------------- scene twin
def _link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst) if os.path.islink(dst) or os.path.isfile(dst) else shutil.rmtree(dst)
    os.symlink(os.path.abspath(src), dst)


def build_twin(scene, out=None, ckpt=CKPT, model=None, bs=8):
    scene = scene.rstrip("/")
    out = out or scene + "_pred"
    meta = json.load(open(f"{scene}/scene.json"))
    model = model or load(ckpt)
    frames = meta["frames"]
    imgs = [cv2.imread(f"{scene}/images/{f['id']}.png", cv2.IMREAD_COLOR)[..., ::-1].copy() for f in frames]
    preds = predict(model, imgs, bs=bs)
    os.makedirs(out, exist_ok=True)
    for d in ("images", "depth", "mask", "mesh.ply", "surface_pts.npy", "init.ply", "reference.json"):
        if os.path.exists(f"{scene}/{d}"):
            _link(f"{scene}/{d}", f"{out}/{d}")
    for d in ("shadows", "conf", "slots"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    for f, p, im in zip(frames, preds, imgs):
        H, W = im.shape[:2]
        S = cv2.resize(p["combined"], (W, H), interpolation=cv2.INTER_LINEAR)
        C = cv2.resize(p["conf"], (W, H), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(f"{out}/shadows/{f['id']}.png", (np.clip(S, 0, 1) * 65535 + 0.5).astype(np.uint16))
        cv2.imwrite(f"{out}/conf/{f['id']}.png", (np.clip(C, 0, 1) * 255 + 0.5).astype(np.uint8))
        sl = p["shadows"]
        half = np.stack([cv2.resize(s, (sl.shape[2] // 2, sl.shape[1] // 2), interpolation=cv2.INTER_AREA) for s in sl])
        np.savez_compressed(f"{out}/slots/{f['id']}.npz", shadows=(half * 255 + 0.5).astype(np.uint8),
                            **{k: p[k] for k in ("b", "dir", "dist", "is_area", "ext", "normal")})
    train = [i for i, f in enumerate(frames) if f["split"] == "train"]
    lights = triangulate([preds[i] for i in train], [frames[i]["c2w"] for i in train])
    gt = meta.get("light")
    info = dict(ckpt=ckpt, lights=lights)
    new = dict(meta)
    new["light_gt"] = gt
    if lights:
        L = lights[0]
        new["light"] = dict(type="point", direction=None, position=L["position"])
        if gt and gt.get("type") == "point" and gt.get("position") is not None and not meta.get("real"):
            info["light_err_m"] = float(np.linalg.norm(np.asarray(L["position"]) - np.asarray(gt["position"])))
            c = np.asarray([np.mean(meta["bbox"][0][i:i + 1] + meta["bbox"][1][i:i + 1]) for i in range(3)])
            a, b = np.asarray(L["position"]) - c, np.asarray(gt["position"]) - c
            info["light_err_deg_from_center"] = float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))
    else:
        info["warning"] = "no light triangulated; kept the GT light"
    # shadow-map accuracy against the GT maps, when available
    if os.path.isdir(f"{scene}/shadows"):
        ious, lit_err, sh_err = [], [], []
        for f in frames:
            if f["split"] != "train":
                continue
            g = cv2.imread(f"{scene}/shadows/{f['id']}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 > 0.5
            q = cv2.imread(f"{out}/shadows/{f['id']}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 > 0.5
            m = cv2.imread(f"{scene}/mask/{f['id']}.png", cv2.IMREAD_GRAYSCALE) > 127
            g, q = g & m, q & m
            ious.append((g & q).sum() / max((g | q).sum(), 1))
            lit_err.append((g & ~q).sum() / max(g.sum(), 1))
            sh_err.append((~g & q & m).sum() / max((~g & m).sum(), 1))
        info.update(train_iou=float(np.mean(ious)), lit_err=float(np.mean(lit_err)), shadow_err=float(np.mean(sh_err)))
    new["pred"] = info
    json.dump(new, open(f"{out}/scene.json", "w"))
    return out, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scene")
    s.add_argument("scenes", nargs="+")
    s.add_argument("--ckpt", default=CKPT)
    s.add_argument("--suffix", default="_pred", help="twin directory = <scene><suffix>")
    s.add_argument("--out", default=None, help="explicit twin directory (only with a single scene)")
    a = ap.parse_args()
    if a.cmd == "scene":
        if a.out and len(a.scenes) != 1:
            ap.error("--out needs exactly one scene")
        m = load(a.ckpt)
        for sc in a.scenes:
            out, info = build_twin(sc, a.out or sc.rstrip("/") + a.suffix, a.ckpt, m)
            print(out, json.dumps({k: v for k, v in info.items() if k != "lights"}),
                  json.dumps([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in l.items() if k != "position"} | {"pos": [round(x, 2) for x in l["position"]]} for l in info["lights"]]), flush=True)
