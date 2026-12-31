"""Build an HM3D v0.2 room scene in the format of docs/data_format.md (simulated protocol, like ReplicaCAD).

  python -m datagen.hm3d_to_scene rooms --scene 00878-XB4GS9ShBRE [--preview top.png]   # list candidate rooms
  python -m datagen.hm3d_to_scene build --scene 00878-XB4GS9ShBRE --room 0 --out data/hm3d_<name>

Source: HM3D v0.2 (glb + semantic annotations) under --hm3d-dir / $HM3D_DIR (default data/raw/hm3d/v0.2),
layout <split>/<scene>/<id>.glb, <id>.semantic.glb, <id>.semantic.txt for split in val / train / minival.

- Geometry and appearance: the HM3D textured scan (glb), already z-up (unlike ReplicaCAD, no rotation).
  The real capture lighting (and its shadows) is baked into the textures, so views are rendered *unlit*:
  RGB = texture colour (ambient 1, no added light). There is no controllable light, hence no GT shadow maps:
  shadows/ is not written; only the predicted-shadow twin (shadownet.predictor.infer) carries shadows.
- Room: from the HM3D semantic annotation (region boxes) when available; otherwise a seed point in free space
  whose box comes from horizontal ray casts to the walls, floor and ceiling from vertical rays (`rooms` lists
  candidates sorted by area).
- Cameras: the ReplicaCAD/iTHOR indoor rig (datagen/indoor.py) at 1.0-1.6 m above the floor, 150 train /
  50 test / 30 test_near. Views whose rays escape through holes of the scan (< 98 % mesh hits on a 24x24 ray
  grid) are rejected before rendering.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import shutil
import sys

import numpy as np
import trimesh

if __package__ in (None, ""):  # also allow `python datagen/<script>.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen import cameras, indoor, raycast, thor  # noqa: E402
from datagen.generate import render_all  # noqa: E402

HM3D = os.environ.get("HM3D_DIR", "data/raw/hm3d/v0.2")


def glb_path(scene):
    for split in ("val", "train", "minival"):
        g = glob.glob(f"{HM3D}/{split}/{scene}/*.glb")
        g = [p for p in g if not p.endswith(".semantic.glb")]
        if g:
            return g[0]
    raise FileNotFoundError(scene)


def load(scene, max_tex=2048):
    thor.MAX_TEX = max_tex
    parts, cache = [], {}
    thor._load_glb(glb_path(scene), np.eye(4), parts, cache, "stage")  # HM3D v0.2 glbs are already z-up
    return thor._merge(parts)


def _hdirs(n=72):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)


def room_at(rq, p, max_half=4.0):
    """Room box around seed p: floor/ceiling by vertical rays, walls by horizontal rays (per-axis median)."""
    down = rq.ray_dist(p, np.array([0, 0, -1.0]))[0]
    up = rq.ray_dist(p, np.array([0, 0, 1.0]))[0]
    if not (np.isfinite(down) and np.isfinite(up)):
        return None
    floor, ceil = p[2] - down, p[2] + up
    q = np.array([p[0], p[1], floor + 1.3])
    D = _hdirs()
    d = rq.ray_dist(np.repeat(q[None], len(D), 0), D)
    if np.isfinite(d).mean() < 0.95:
        return None
    ang = np.arctan2(D[:, 1], D[:, 0])
    ext = []
    for a0 in (0.0, np.pi / 2, np.pi, -np.pi / 2):
        sel = np.abs(np.angle(np.exp(1j * (ang - a0)))) < np.deg2rad(25)
        ext.append(min(np.median(d[sel]), max_half))
    lo = np.array([q[0] - ext[2], q[1] - ext[3], floor - 0.05])
    hi = np.array([q[0] + ext[0], q[1] + ext[1], ceil + 0.05])
    return dict(lo=lo, hi=hi, floor=float(floor), ceil=float(ceil), seed=q)


def find_rooms(sc, n_seeds=400, seed=0):
    mesh = sc["mesh"]
    isect = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    rq_all = indoor.RoomQuery(isect, mesh.bounds)
    rng = np.random.default_rng(seed)
    lo, hi = mesh.bounds
    rooms = []
    for _ in range(n_seeds):
        p = rng.uniform(lo, hi)
        if not rq_all.free(p, clearance=0.5):
            continue
        r = room_at(rq_all, p)
        if r is None:
            continue
        h = r["ceil"] - r["floor"]
        area = np.prod((r["hi"] - r["lo"])[:2])
        if not (2.1 < h < 3.8 and 9.0 < area < 45.0):
            continue
        c = (r["lo"] + r["hi"]) / 2
        # merge with an existing room whose centre lies inside this box (same room)
        if any(np.all(np.abs(c - (o["lo"] + o["hi"]) / 2)[:2] < 0.5 * (o["hi"] - o["lo"])[:2]) for o in rooms):
            continue
        r["area"] = float(area)
        rooms.append(r)
    rooms.sort(key=lambda r: -r["area"])
    return rooms, isect


ROOM_WORDS = {"bedroom": ["bed"], "kitchen": ["stove", "oven", "refrigerator", "fridge", "kitchen"],
              "bathroom": ["toilet", "shower", "bathtub", "bath"], "living": ["sofa", "couch", "tv", "fireplace"],
              "dining": ["dining"], "office": ["desk", "computer", "monitor"]}


def semantic_rooms(scene, sc, min_area=9.0, max_area=45.0):
    """Room boxes from the HM3D semantic annotation: semantic.glb paints each object a flat texture colour,
    semantic.txt maps colour -> (object name, region id). A region's box = 2-98 % percentiles of its vertices
    (z-up), floor/ceiling from its floor/ceiling objects or the box. Returns rooms sorted by area."""
    from PIL import Image
    g = glb_path(scene)
    txt = g.replace(".glb", ".semantic.txt")
    sg = g.replace(".glb", ".semantic.glb")
    if not (os.path.exists(txt) and os.path.exists(sg)):
        return None
    col2obj = {}
    for line in open(txt).read().splitlines()[1:]:
        parts = line.split(",")
        if len(parts) < 4:
            continue
        col2obj[parts[1].strip().upper()] = (",".join(parts[2:-1]).strip().strip('"').lower(), int(parts[-1]))
    M = np.eye(4)  # HM3D v0.2 glbs are already z-up (dataset config up=[0,0,1])
    S = trimesh.load(sg, force="scene", process=False)
    reg_pts, reg_names = {}, {}
    for node in S.graph.nodes_geometry:
        T, gname = S.graph[node]
        geo = S.geometry[gname]
        vis = geo.visual
        if not isinstance(vis, trimesh.visual.TextureVisuals) or vis.uv is None:
            continue
        tex = np.asarray(vis.material.baseColorTexture.convert("RGB"))
        h, w = tex.shape[:2]
        uvc = vis.uv[geo.faces].mean(1)
        px = np.clip((uvc[:, 0] % 1.0) * w, 0, w - 1).astype(int)
        py = np.clip((1.0 - uvc[:, 1] % 1.0) * h, 0, h - 1).astype(int)  # trimesh flips v on load
        cols = tex[py, px]
        V = trimesh.transform_points(geo.vertices, M @ T)
        hexes = np.array([f"{r:02X}{g_:02X}{b:02X}" for r, g_, b in cols])
        for hx in np.unique(hexes):
            if hx not in col2obj:
                continue
            name, reg = col2obj[hx]
            fv = V[geo.faces[hexes == hx]].reshape(-1, 3)
            reg_pts.setdefault(reg, []).append(fv)
            reg_names.setdefault(reg, []).append((name, (hexes == hx).sum()))
    rooms = []
    for reg, pts in reg_pts.items():
        P = np.concatenate(pts)
        lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
        area = float(np.prod((hi - lo)[:2]))
        names = [n for n, _ in reg_names[reg]]
        kind = next((k for k, ws in ROOM_WORDS.items() if any(any(wd in n for wd in ws) for n in names)), "other")
        floor = float(np.percentile(P[:, 2], 1)); ceil = float(np.percentile(P[:, 2], 99))
        h = ceil - floor
        if not (min_area <= area <= max_area and 2.1 < h < 3.8):
            continue
        n_obj = len({n for n in names if n not in ("wall", "floor", "ceiling", "door", "window", "unknown")})
        rooms.append(dict(lo=np.array([lo[0], lo[1], floor - 0.05]), hi=np.array([hi[0], hi[1], ceil + 0.05]),
                          floor=floor, ceil=ceil, area=area, region=int(reg), kind=kind, n_obj=n_obj))
    rooms.sort(key=lambda r: -r["area"])
    return rooms


def hole_free(isect, c2w, K, n=24, min_hit=0.98):
    u, v = np.meshgrid((np.arange(n) + 0.5) / n * K["w"], (np.arange(n) + 0.5) / n * K["h"])
    d = np.stack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones_like(u)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d @ c2w[:3, :3].T
    o = np.repeat(c2w[:3, 3][None], len(d), 0)
    _, iray, _ = isect.intersects_location(o, d, multiple_hits=False)
    return len(np.unique(iray)) / len(d) >= min_hit


def topdown(sc, rooms, path, res=0.03):
    """Unlit orthographic top-down render below each room's ceiling, rooms outlined (preview only)."""
    import imageio
    mesh = sc["mesh"]
    lo, hi = mesh.bounds
    isect = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    shader = raycast.TexturedShader(mesh.faces, sc["uv"], sc["face_mat"], sc["materials"])
    zc = min(r["ceil"] for r in rooms) - 0.1 if rooms else hi[2]
    xs = np.arange(lo[0], hi[0], res); ys = np.arange(lo[1], hi[1], res)
    X, Y = np.meshgrid(xs, ys[::-1])
    o = np.stack([X.ravel(), Y.ravel(), np.full(X.size, zc)], 1)
    d = np.tile([0, 0, -1.0], (len(o), 1))
    locs, iray, itri = isect.intersects_location(o, d, multiple_hits=False)
    img = np.zeros((len(o), 3))
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[itri], locs)
    img[iray] = shader.albedo(locs, itri, bary)
    img = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8).reshape(X.shape + (3,))
    for k, r in enumerate(rooms):
        c0 = ((r["lo"][:2] - lo[:2]) / res).astype(int); c1 = ((r["hi"][:2] - lo[:2]) / res).astype(int)
        H = img.shape[0]
        col = np.array([255, 40, 40]) if k % 2 == 0 else np.array([40, 120, 255])
        x0, x1 = np.clip([c0[0], c1[0]], 0, img.shape[1] - 1); y0, y1 = np.clip([H - 1 - c1[1], H - 1 - c0[1]], 0, H - 1)
        img[y0:y1, [x0, x1]] = col; img[[y0, y1], x0:x1] = col
    imageio.imwrite(path, img)


def main():
    global HM3D
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rooms", "build"])
    ap.add_argument("--scene", required=True, help="HM3D scene dir name, e.g. 00878-XB4GS9ShBRE")
    ap.add_argument("--hm3d-dir", default=None, help=f"HM3D v0.2 root (default {HM3D})")
    ap.add_argument("--room", type=int, default=0, help="index into the `rooms` list")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preview", default=None, help="rooms: top-down preview png")
    ap.add_argument("--ss", type=int, default=3)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--fov", type=float, default=60.0)
    ap.add_argument("--n_train", type=int, default=150)
    ap.add_argument("--n_test", type=int, default=50)
    ap.add_argument("--n_near", type=int, default=30)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_area", type=float, default=9.0)
    a = ap.parse_args()
    HM3D = a.hm3d_dir or HM3D

    sc = None if (a.cmd == "rooms" and not a.preview) else load(a.scene)
    rooms = semantic_rooms(a.scene, sc, min_area=a.min_area)
    if rooms is None:
        sc = sc or load(a.scene)
        rooms, isect = find_rooms(sc, seed=a.seed)
    elif sc is not None:
        isect = trimesh.ray.ray_pyembree.RayMeshIntersector(sc["mesh"])
    if a.cmd == "rooms":
        for k, r in enumerate(rooms):
            print(f"room {k}: {r.get('kind', '?'):8s} region {r.get('region', '-')} objects {r.get('n_obj', '-')} "
                  f"area {r['area']:.1f} m2  h {r['ceil'] - r['floor']:.2f} m  "
                  f"lo {np.round(r['lo'], 2).tolist()} hi {np.round(r['hi'], 2).tolist()}")
        if a.preview:
            topdown(sc, rooms, a.preview)
        return

    r = rooms[a.room]
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    mesh = sc["mesh"]
    bbox = np.stack([r["lo"], r["hi"]])
    center = (r["lo"] + r["hi"]) / 2
    half_xy = (r["hi"] - r["lo"])[:2] / 2
    rq = indoor.RoomQuery(isect, bbox)
    heights = (r["floor"] + 1.0, r["floor"] + 1.6)
    K = cameras.intrinsics(a.res, a.res, a.fov)
    # over-generate, reject views through scan holes, keep the requested counts in rig order
    rig = indoor.make_indoor_rig(rq, center, half_xy, int(a.n_train * 1.5), int(a.n_test * 1.5), int(a.n_near * 1.5),
                                 seed=a.seed, heights=heights)
    keep = {"train": a.n_train, "test": a.n_test, "test_near": a.n_near}
    sel, rejected = [], 0
    for split, c2w in rig:
        if sum(s == split for s, _ in sel) >= keep[split]:
            continue
        if hole_free(isect, c2w, K):
            sel.append((split, c2w))
        else:
            rejected += 1
    # even spacing along the loop: the over-generated train loop is subsampled uniformly
    tr = [c for s, c in rig if s == "train" and hole_free(isect, c, K)]
    if len(tr) >= a.n_train:
        idx = np.round(np.linspace(0, len(tr) - 1, a.n_train)).astype(int)
        sel = [("train", tr[i]) for i in idx] + [x for x in sel if x[0] != "train"]
    frames = [{"id": f"{i:03d}", "split": s, "c2w": c.tolist(), **K} for i, (s, c) in enumerate(sel)]
    counts = {s: sum(f["split"] == s for f in frames) for s in ("train", "test", "test_near")}

    trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(os.path.join(out, "mesh.ply"))
    # placeholder light (renderer API needs one; with intensity 0 it does not affect RGB)
    light = {"type": "point", "direction": None, "position": [float(center[0]), float(center[1]), r["ceil"] - 0.3]}
    meta = {
        "bbox": bbox.tolist(),
        "light": light,
        "light_note": "placeholder (unused without a shadow term); the _pred twin triangulates the light",
        "frames": frames,
        "scene": f"HM3D-v0.2/{a.scene}/room{a.room}",
        "renderer": "raycast-embree, unlit (real capture lighting baked into the HM3D textures)",
        "real": False,
        "mesh_bounds": mesh.bounds.tolist(),
        "floor_z": r["floor"], "ceiling_z": r["ceil"],
        "ambient": 1.0, "gamma": 2.2,
        "rejected_views_holes": rejected,
        "hm3d_region": r.get("region"), "room_kind": r.get("kind"),
    }
    with open(os.path.join(out, "scene.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[{a.scene} room{a.room}] faces={len(mesh.faces)} room={np.round(bbox, 2).tolist()} frames={counts} "
          f"rejected(holes)={rejected}", flush=True)
    shader = raycast.TexturedShader(mesh.faces, sc["uv"], sc["face_mat"], sc["materials"])
    opts = dict(ss=a.ss, ambient=1.0, intensity=0.0, sky=(0.0, 0.0, 0.0))
    render_all(out, mesh, shader, sc["cnormals"], frames, light, opts, a.workers, tag=os.path.basename(out))
    shutil.rmtree(os.path.join(out, "shadows"), ignore_errors=True)  # placeholder-light maps are meaningless


if __name__ == "__main__":
    main()
