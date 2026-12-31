"""Data for the shadow/light predictor, read from the parquet shards written by shadownet/gen.py.

Two paths:
  - CacheDataset: one decoded .npz (fixed validation / test sets), built with
      python -m shadownet.predictor.data build OUT.npz --root data/shadownet --split val --n 1000 --stride 23
  - StreamDataset: streams the committed parquet shards of a split (full training). Each (DDP rank, loader
    worker) reads a disjoint, per-epoch shuffled set of row groups, reading only the id/unit/rgb/shadows/meta
    columns (~0.32 MB of the 1.9 MB rows), keeps encoded rows in a shuffle buffer and decodes on yield.

The dataset root (default: $SHADOWNET_DATA, else data/shadownet) holds <split>/<source>/*.parquet and
manifests/*.jsonl; only rows whose unit is listed as complete in a manifest are used.

Each sample: rgb uint8 [512,512,3]; shadows uint8 [6,512,512] (zero-padded, per light, 255 = shadowed);
lights float32 [6, L_COLS] in the OpenCV camera frame (zero-padded):
  0-2 unit ray direction, 3 distance (m), 4 power_rel,
  5 is_area (1 area / 0 point), 6 log half-extent (larger), 7 log half-extent (smaller),
  8-10 area-light emitting normal (unit; zero for point lights);
n_lights int; K float32 [4] = fx, fy, cx, cy.
"""
import glob, json, math, os, random, sys
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

K_MAX = 6
L_COLS = 11
ROOT = os.environ.get("SHADOWNET_DATA", "data/shadownet")
COLS = ["id", "unit", "rgb", "shadows", "meta"]
cv2.setNumThreads(1)


def _resolve(shard, root, split, source):
    """Shard path from a manifest; falls back to <root>/<split>/<source>/<name> if the dataset was moved."""
    if os.path.isabs(shard) and os.path.exists(shard):
        return shard
    return os.path.join(root, split, source, os.path.basename(shard))


def committed_rows(split, source="procthor", root=None):
    """(shard path, set of complete units) from the manifests, in shard order."""
    root = root or ROOT
    out = []
    for mf in sorted(glob.glob(f"{root}/manifests/*.jsonl")):
        for line in open(mf):
            m = json.loads(line)
            if f"/{split}/{source}/" in m["shard"]:
                out.append((_resolve(m["shard"], root, split, source), set(m["units"])))
    return out


def light_vec(lc, lw):
    v = np.zeros(L_COLS, np.float32)
    p = np.asarray(lc["position"], np.float64); d = np.linalg.norm(p)
    v[:3] = p / max(d, 1e-6); v[3] = d; v[4] = lw["power_rel"]
    if lw.get("type") == "area":
        v[5] = 1.0
        hw, hh = float(lw["half_width"]), float(lw["half_height"])
        v[6], v[7] = math.log(max(hw, hh)), math.log(min(hw, hh))
        n = np.asarray(lc.get("normal", [0, 0, 0]), np.float64)
        v[8:11] = n / max(np.linalg.norm(n), 1e-6)
    return v


def decode_row(r):
    rgb = cv2.imdecode(np.frombuffer(r["rgb"], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    S = np.zeros((K_MAX, *rgb.shape[:2]), np.uint8)
    for i, b in enumerate(r["shadows"][:K_MAX]):
        S[i] = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    m = json.loads(r["meta"])
    L = np.zeros((K_MAX, L_COLS), np.float32)
    for i, (lc, lw) in enumerate(zip(m["lights_cam"][:K_MAX], m["lights"][:K_MAX])):
        L[i] = light_vec(lc, lw)
    K = m["view"]["K"]
    return rgb, S, L, min(len(m["lights"]), K_MAX), np.array([K["fx"], K["fy"], K["cx"], K["cy"]], np.float32), r["id"]


def hflip(rgb, S, L, K):
    """Horizontal flip of image, maps and camera-frame light geometry (x -> -x)."""
    rgb = np.ascontiguousarray(rgb[:, ::-1]); S = np.ascontiguousarray(S[:, :, ::-1]); L = L.copy(); K = K.copy()
    L[:, 0] *= -1; L[:, 8] *= -1
    K[2] = rgb.shape[1] - K[2]
    return rgb, S, L, K


def to_item(rgb, S, L, n, K, idx):
    return dict(rgb=torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1),  # uint8 [3,H,W]
                shadows=torch.from_numpy(S), lights=torch.from_numpy(L), n_lights=int(n),
                K=torch.from_numpy(K), idx=idx)


def build(out, split, n, skip=0, stride=1, source="procthor", root=None):
    """Decode every `stride`-th complete row (after `skip`) of a split into one .npz, up to n samples."""
    import pyarrow.parquet as pq
    rgbs, Ss, Ls, ns, Ks, ids = [], [], [], [], [], []
    seen = 0
    for shard, units in committed_rows(split, source, root):
        t = pq.read_table(shard, columns=COLS)
        for r in t.to_pylist():
            if r["unit"] not in units:
                continue
            seen += 1
            if seen <= skip or (seen - skip - 1) % stride:
                continue
            a = decode_row(r)
            for lst, v in zip((rgbs, Ss, Ls, ns, Ks, ids), a):
                lst.append(v)
            if len(rgbs) >= n:
                break
        print(f"{shard}: {len(rgbs)}/{n}", flush=True)
        if len(rgbs) >= n:
            break
    np.savez(out, rgb=np.stack(rgbs), shadows=np.stack(Ss), lights=np.stack(Ls), n_lights=np.array(ns),
             K=np.stack(Ks), ids=np.array(ids))
    print("wrote", out, len(rgbs))


class CacheDataset(Dataset):
    def __init__(self, path, n=None):
        z = np.load(path)
        sl = slice(0, n)
        self.rgb, self.S, self.L = z["rgb"][sl], z["shadows"][sl], z["lights"][sl]
        self.n, self.K, self.ids = z["n_lights"][sl], z["K"][sl], z["ids"][sl]

    def __len__(self):
        return len(self.rgb)

    def __getitem__(self, i):
        return to_item(self.rgb[i], self.S[i], self.L[i], self.n[i], self.K[i], i)


class StreamDataset(IterableDataset):
    """Infinite stream over all committed rows of a split; disjoint row groups per (rank, worker)."""
    def __init__(self, split="train", rank=0, world=1, seed=0, buffer=1000, flip=True, source="procthor", root=None):
        import pyarrow.parquet as pq
        root = root or ROOT
        self.rank, self.world, self.seed, self.buffer, self.flip = rank, world, seed, buffer, flip
        self.shards = committed_rows(split, source, root)
        cache = f"{root}/manifests/.rowgroups_{split}_{source}.json"   # (shard, n_row_groups), built once
        meta = {}
        if os.path.exists(cache):
            meta = json.load(open(cache))
        missing = [s for s, _ in self.shards if s not in meta]
        for s in missing:
            meta[s] = pq.ParquetFile(s).metadata.num_row_groups
        if missing and rank == 0:
            try:
                json.dump(meta, open(cache + f".tmp{os.getpid()}", "w")); os.replace(cache + f".tmp{os.getpid()}", cache)
            except OSError:
                pass
        self.units = {s: u for s, u in self.shards}
        self.groups = [(s, g) for s, _ in self.shards for g in range(meta[s])]

    def __iter__(self):
        import pyarrow.parquet as pq
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        part, nparts = self.rank * nw + wid, self.world * nw
        epoch = 0
        while True:
            rng = random.Random(self.seed * 1000003 + epoch)
            order = list(self.groups); rng.shuffle(order)
            mine = order[part::nparts]
            wrng = random.Random(self.seed * 7919 + epoch * 104729 + part)
            buf = []
            for s, g in mine:
                try:
                    rows = pq.ParquetFile(s).read_row_group(g, columns=COLS).to_pylist()
                except Exception as e:   # transient read error: skip this row group
                    print(f"[data] skip {s}:{g}: {e}", flush=True); continue
                units = self.units[s]
                buf.extend(r for r in rows if r["unit"] in units)
                while len(buf) > self.buffer:
                    j = wrng.randrange(len(buf)); buf[j], buf[-1] = buf[-1], buf[j]
                    yield self._item(buf.pop(), wrng)
            wrng.shuffle(buf)
            for r in buf:
                yield self._item(r, wrng)
            epoch += 1

    def _item(self, r, rng):
        rgb, S, L, n, K, rid = decode_row(r)
        if self.flip and rng.random() < 0.5:
            rgb, S, L, K = hflip(rgb, S, L, K)
        return to_item(rgb, S, L, n, K, -1)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("out")
        ap.add_argument("--split", default="train"); ap.add_argument("--n", type=int, default=1000)
        ap.add_argument("--skip", type=int, default=0); ap.add_argument("--stride", type=int, default=1)
        ap.add_argument("--source", default="procthor", help="procthor (train/val/test) or ithor (test)")
        ap.add_argument("--root", default=None, help="dataset root (default: $SHADOWNET_DATA or data/shadownet)")
        a = ap.parse_args(); build(a.out, a.split, a.n, a.skip, a.stride, a.source, a.root)
