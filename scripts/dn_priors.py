"""Monocular priors for the DN-Splatter baseline (Turkulainen et al., WACV 2025), RGB-only variant:
  depth  : ZoeDepth ZoeD_N (NYU indoor; the model DN-Splatter's depth_from_pretrain.py uses), HF port Intel/zoedepth-nyu,
           metric-ish; scale/shift-aligned to the sparse init points inside the trainer (as DN-Splatter's align_depth.py
           aligns to SfM points);
  normals: DSINE (the normal predictor DN-Splatter ships), given the true intrinsics, converted to OpenCV camera frame
           and oriented toward the camera (raw DSINE output * -1; checked against GT-depth normals on iTHOR, 3-6 deg).
Only the n evenly spaced train views the trainer uses (Scene.train_views(n)) are processed; one file per scene:
  <scene>/dn_priors_n<N>.npz : ids [V], depth [V,H,W] float16 (m), normal [V,H,W,3] int8 (x127)
Needs `transformers` (ZoeDepth) and the DSINE predictor vendored from DN-Splatter in third_party/dn_splatter (its weights
are downloaded on first use). Run from the repository root:
  python scripts/dn_priors.py data/<scene> [data/<scene2> ...] --n-train 20
For a predicted-shadow twin (<scene>_pred) the trainer falls back to the base scene's priors file.
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import imageio.v2 as imageio
import numpy as np
import torch


def train_ids(meta, n):
    tv = [f for f in meta["frames"] if f["split"] == "train"]
    if n and n < len(tv):
        tv = [tv[i] for i in np.linspace(0, len(tv) - 1, n).round().astype(int)]
    return tv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+"); ap.add_argument("--n-train", type=int, default=20)
    a = ap.parse_args()
    from transformers import AutoImageProcessor, ZoeDepthForDepthEstimation
    from third_party.dn_splatter.dsine.dsine_predictor import DSinePredictor
    proc = AutoImageProcessor.from_pretrained("Intel/zoedepth-nyu")
    zoe = ZoeDepthForDepthEstimation.from_pretrained("Intel/zoedepth-nyu").cuda().eval()
    dsine = DSinePredictor("cuda")
    for s in a.scenes:
        s = s.rstrip("/")
        out = f"{s}/dn_priors_n{a.n_train}.npz"
        if os.path.exists(out):
            print("exists", out); continue
        t0 = time.time()
        meta = json.load(open(f"{s}/scene.json"))
        ids, D, N = [], [], []
        for f in train_ids(meta, a.n_train):
            im = imageio.imread(f"{s}/images/{f['id']}.png")[..., :3]
            with torch.no_grad():
                o = zoe(**proc(images=im, return_tensors="pt").to("cuda"))
            d = proc.post_process_depth_estimation(o, source_sizes=[im.shape[:2]])[0]["predicted_depth"].float().cpu().numpy()
            K = np.array([[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1]], np.float32)
            n = -dsine(im, K).squeeze(0).permute(1, 2, 0).float().cpu().numpy()
            n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
            ids.append(f["id"]); D.append(d.astype(np.float16)); N.append(np.round(n * 127).astype(np.int8))
        tmp = out[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, ids=np.array(ids), depth=np.stack(D), normal=np.stack(N))
        os.replace(tmp, out)
        print(f"{out}: {len(ids)} views, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
