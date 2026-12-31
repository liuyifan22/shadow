"""Training data for the shadow/light predictor: SAPIEN ray-traced RGB + exact per-light shadow labels, as parquet.

One unit = one AI2-THOR house (ProcTHOR) or room (iTHOR). Per unit: segment rooms, pick rooms (type-balanced),
and for each room sample cameras (inside the room, 1.0-1.7 m; inward / outward / tangent / near-object) and
`--lightings` random light setups of 1-6 point / area lights. Every (view, lighting) is one row with:
  rgb (8-bit sRGB PNG of linear HdrColor, auto-exposed; exposure stored), optional linear HDR per light
  (--hdr per_light: relight with any brightness / exposure later), albedo, depth (uint16 mm), normal (camera
  frame), instance ids, mask, one grey shadow map per light (exact ray casting, shadownet/labels.py), and a
  JSON `meta` with cameras, lights (world + camera frame), room, render settings and seeds.
Splits: ProcTHOR-Train/Val/Test houses -> train/val/test; iTHOR and ArchitecTHOR -> test.

    python -m shadownet.gen --units shadownet/units/all.txt --dest data/shadownet --worker 0 --n-workers 1

Several workers (processes / machines sharing a file system) can split one list with --worker/--n-workers, and
also share it dynamically: each unit is claimed with an atomic per-unit file under --claims before it is
rendered. Re-running skips units already committed in a manifest. Needs a Vulkan-capable GPU for SAPIEN.
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
import traceback

import cv2
import numpy as np
import trimesh

if __package__ in (None, ""):  # also allow `python shadownet/gen.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen import thor  # noqa: E402
from shadownet.fix_glbs import fixed_path  # noqa: E402

# labels must match what SAPIEN renders: SAPIEN draws fully transparent (alpha 0) materials as opaque, and
# loads the repaired GLB copies (shadownet/fix_glbs.py), so the label mesh uses them too
thor.SAPIEN_OPAQUE_FULLY_TRANSPARENT = True
thor.GLB_PATH_HOOK = fixed_path

import sapien  # noqa: E402
from datagen.indoor import RoomQuery, _pick_view  # noqa: E402
from datagen.raycast import TexturedShader  # noqa: E402
from shadownet.labels import Tracer  # noqa: E402
from shadownet.lights import add_to_sapien, sample_lights, to_camera  # noqa: E402
from shadownet.rooms import in_room, segment_rooms  # noqa: E402
from shadownet.sapien_scene import add_glbs, glb_list, set_camera_pose  # noqa: E402
from shadownet.shards import ShardWriter, done_units  # noqa: E402

VERSION = "shadownet-gen-0.4.1"  # stored in every row's meta
# weight of each room type when drawing distinct types per house (see choose_rooms)
TYPE_WEIGHT = {"bedroom": 1.0, "bathroom": 1.0, "kitchen": 1.0, "living": 1.0, "other": 0.5}


def seed_of(*parts):
    return int(hashlib.md5("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def split_of(dataset, name):
    if dataset in ("iTHOR", "ArchitecTHOR"):
        return "test"
    n = name.lower()
    return "val" if "-val-" in n else ("test" if "-test-" in n else "train")


def choose_rooms(rooms, k, rng):
    """Type-balanced: draw k distinct room types (uniform; 'other' at half weight), then one room
    of each type. ProcTHOR houses often have 3-4 bedrooms but one kitchen, so per-room weights
    alone still give mostly bedrooms. Extra slots (k > #types) are filled from the remaining rooms."""
    cand = [r for r in rooms if r["area"] >= 4.0] or rooms
    if len(cand) <= k:
        return cand
    by_type = {}
    for r in cand:
        by_type.setdefault(r["type"], []).append(r)
    types = sorted(by_type)
    w = np.array([TYPE_WEIGHT[t] for t in types])
    pick_t = rng.choice(len(types), size=min(k, len(types)), replace=False, p=w / w.sum())
    out = [by_type[types[i]][rng.integers(len(by_type[types[i]]))] for i in pick_t]
    rest = [r for r in cand if all(r is not o for o in out)]
    while len(out) < k and rest:
        out.append(rest.pop(rng.integers(len(rest))))
    return out


def sample_cameras(rq, room, grid, n, rng, fov_rng=(55.0, 80.0)):
    """Free positions inside the room mask; view modes mixed like our reconstruction rooms."""
    c = np.asarray(room["center"]); h = np.asarray(room["half"])
    out, tries = [], 0
    modes = ["in", "in", "tan", "out", "near"]
    while len(out) < n and tries < 40 * n:
        tries += 1
        p = np.array([*(c + rng.uniform(-0.85, 0.85, 2) * h), room["floor_z"] + rng.uniform(1.0, 1.7)])
        if not in_room(grid, room["id"], p) or not rq.free(p, clearance=0.35):
            continue
        mode = modes[len(out) % len(modes)]
        inward = np.arctan2(c[1] - p[1], c[0] - p[0])
        if mode == "near":
            c2w = _pick_view(rq, p, rng, rng.uniform(0, 2 * np.pi), np.pi, (-45.0, 0.0), (0.5, 1.2), tries=60, need_object=True)
        else:
            yaw0 = {"in": inward, "out": inward + np.pi, "tan": inward + np.pi / 2 * rng.choice([-1, 1])}[mode]
            c2w = _pick_view(rq, p, rng, yaw0, np.deg2rad(30), (-35.0, 5.0), (1.2 if mode == "in" else 1.6, 50.0))
        if c2w is None:
            continue
        fov = np.deg2rad(rng.uniform(*fov_rng))
        out.append((mode, c2w, float(fov)))
    return out


def png(arr):
    ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    assert ok
    return buf.tobytes()


HDR_STEP = 64  # codes per stop: rounding error <= 0.55% (about 8-bit sRGB precision, unlimited range)


def hdr_png(lin):
    """Linear HDR (float, >= 0) -> 16-bit PNG of log2 values. code 0 = exactly 0;
    code c >= 1 -> 2 ** ((c - 1) / HDR_STEP - 32). Decode with hdr_decode."""
    lin = np.maximum(lin, 0)
    code = np.where(lin > 0, np.round((np.log2(np.maximum(lin, 2.0 ** -32)) + 32) * HDR_STEP) + 1, 0)
    return png(np.clip(code, 0, 65535).astype(np.uint16)[..., ::-1])


def hdr_decode(buf):
    c = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64)
    return np.where(c > 0, 2.0 ** ((c - 1) / HDR_STEP - 32), 0.0).astype(np.float32)


def srgb_encode(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def process_unit(unit, args, writer, log):
    dataset, name = unit.split("/", 1)
    split = split_of(dataset, name)
    t0 = time.time()
    sc = thor.load_scene(dataset, name)
    mesh = sc["mesh"]
    items = glb_list(dataset, name)
    shader = TexturedShader(mesh.faces, sc["uv"], sc["face_mat"], sc["materials"])
    tr = Tracer(mesh, sc["face_tag"], shader, n_threads=args.threads)
    objs = [(tag, M[:3, 3]) for _, M, tag in items[1:]]
    rooms, grid = segment_rooms(sc, objs)
    rng = np.random.default_rng(seed_of(unit, "rooms"))
    k = args.rooms_per_house if split == "train" else 1
    if dataset == "iTHOR":  # single-room scenes; the small extra segments are alcoves
        chosen = [max(rooms, key=lambda r: r["area"])] if rooms else []
    else:
        chosen = choose_rooms(rooms, k, rng) if args.all_rooms is False else rooms
    isect = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    stage_id = sc["tags"].index("stage")
    obj_faces = sc["face_tag"] != stage_id

    for attempt in range(4):  # Vulkan instance creation fails sporadically on some machines
        try:
            scene = sapien.Scene()
            break
        except RuntimeError:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    add_glbs(scene, items)
    scene.set_ambient_light([0.0, 0.0, 0.0])
    cam = scene.add_camera("cam", args.res, args.res, 1.0, 0.02, 60.0)
    t_load = time.time() - t0
    n_rows = 0
    T = dict(cams=0.0, view=0.0, shadows=0.0, render=0.0, encode=0.0)
    for room in chosen:
        bb = np.array([[room["center"][0] - room["half"][0], room["center"][1] - room["half"][1], room["floor_z"] - 0.05],
                       [room["center"][0] + room["half"][0], room["center"][1] + room["half"][1], room["ceil_z"] + 0.05]])
        rq = RoomQuery(isect, bb, obj_faces)
        rrng = np.random.default_rng(seed_of(unit, room["id"], "cams"))
        tc = time.time()
        cams = sample_cameras(rq, room, grid, args.views, rrng)
        T["cams"] += time.time() - tc
        views = []
        for vi, (mode, c2w, fov) in enumerate(cams):
            f = args.res / 2 / np.tan(fov / 2)
            K = dict(fx=f, fy=f, cx=args.res / 2, cy=args.res / 2, w=args.res, h=args.res)
            tc = time.time()
            V = tr.view(c2w, K)
            T["view"] += time.time() - tc
            d = V["depth"][V["mask"]]
            if V["mask"].mean() < 0.85 or (d.size and np.median(d) < 0.5):
                continue
            views.append((vi, mode, c2w, K, fov, V))
        for li in range(args.lightings):
            lrng = np.random.default_rng(seed_of(unit, room["id"], "light", li))
            lights = sample_lights(rq, room, grid, lrng)
            if not lights:
                continue
            comps, sap_cols = add_to_sapien(scene, lights)
            for vi, mode, c2w, K, fov, V in views:
                tc = time.time()
                S, n_edge = tr.shadows(V, lights, seed=seed_of(unit, room["id"], vi, li))
                T["shadows"] += time.time() - tc
                edge_frac = n_edge / S[0].size
                if edge_frac < args.min_edge_frac:
                    continue
                tc = time.time()
                cam.set_perspective_parameters(0.02, 60.0, K["fx"], K["fy"], K["cx"], K["cy"], 0.0)
                set_camera_pose(cam, c2w)
                scene.update_render()
                cam.take_picture()
                hdr = cam.get_picture("HdrColor")[..., :3].astype(np.float32)
                hdr_l = []
                if args.hdr == "per_light" and len(comps) > 1:
                    for i, ci in enumerate(comps):
                        for j, cj in enumerate(comps):
                            cj.set_color(sap_cols[j] if j == i else [0.0, 0.0, 0.0])
                        scene.update_render()
                        cam.take_picture()
                        hdr_l.append(cam.get_picture("HdrColor")[..., :3].astype(np.float32))
                    for j, cj in enumerate(comps):
                        cj.set_color(sap_cols[j])
                elif args.hdr == "per_light":
                    hdr_l = [hdr]
                T["render"] += time.time() - tc; tc = time.time()
                Y = hdr @ np.array([0.2126, 0.7152, 0.0722], np.float32)
                p99 = float(np.percentile(Y, 99))
                expo = 0.85 / max(p99, 1e-6)
                rgb8 = (srgb_encode(hdr * expo) * 255 + 0.5).astype(np.uint8)
                alb8 = (srgb_encode(V["albedo"]) * 255 + 0.5).astype(np.uint8)
                dep16 = np.clip(np.round(V["depth"] * 1000), 0, 65535).astype(np.uint16)
                nrm8 = np.clip(np.round((V["normal"] + 1) * 127.5), 0, 255).astype(np.uint8)
                inst16 = (V["instance"] + 1).astype(np.uint16)
                meta = dict(
                    version=VERSION, unit=unit, dataset=dataset, scene=name, split=split, host=socket.gethostname(),
                    room=dict(id=room["id"], type=room["type"], area=room["area"], center=room["center"], half=room["half"],
                              floor_z=room["floor_z"], ceil_z=room["ceil_z"], votes=room["votes"]),
                    view=dict(index=vi, mode=mode, fov_rad=fov, c2w=np.asarray(c2w).tolist(), K=K),
                    lights=lights, lights_cam=to_camera(lights, c2w), sapien_light_rgb=sap_cols,
                    exposure=expo, hdr_p99=p99, rgb_encoding="srgb8(clip(hdr*exposure))",
                    render=dict(shader="rt", spp=args.spp, path_depth=args.path_depth, denoiser=args.denoiser, ambient=0.0),
                    depth_encoding="uint16 mm, 0 = no hit", normal_encoding="uint8 (n_cam+1)*127.5, OpenCV camera frame",
                    instance_encoding="uint16 tag index+1, 0 = no hit", instance_names=sc["tags"],
                    shadow_encoding="uint8 S*255 per light, geometric (white material, geometric normal), order = lights",
                    hdr_encoding=None if args.hdr == "none" else f"uint16 PNG log2: 0 -> 0, c -> 2**((c-1)/{HDR_STEP}-32); linear SAPIEN HdrColor radiance (denoised), before exposure; hdr = all lights (only with --hdr combined); hdr_lights = each light alone at its sampled power, sum = all lights to <0.3%",
                    edge_frac=edge_frac, mask_frac=float(V["mask"].mean()),
                    seeds=dict(rooms=seed_of(unit, "rooms"), cams=seed_of(unit, room["id"], "cams"),
                               light=seed_of(unit, room["id"], "light", li)))
                row = dict(id=f"{unit}#r{room['id']}#v{vi}#l{li}", source=dataset.lower(), split=split, scene=name,
                           room_type=room["type"], unit=unit, view=vi, lighting=li,
                           rgb=png(rgb8[..., ::-1]), albedo=png(alb8[..., ::-1]), depth=png(dep16), normal=png(nrm8[..., ::-1]),
                           instance=png(inst16), mask=png(V["mask"].astype(np.uint8) * 255),
                           shadows=[png((s * 255 + 0.5).astype(np.uint8)) for s in S],
                           n_lights=len(lights), meta=json.dumps(meta))
                if args.hdr == "combined":
                    row["hdr"] = hdr_png(hdr)
                if hdr_l:
                    row["hdr_lights"] = [hdr_png(h) for h in hdr_l]
                T["encode"] += time.time() - tc
                writer.add(row)
                n_rows += 1
            for c in comps:
                scene.remove_light(c)
    writer.end_unit(unit)
    del scene
    log(f"unit {unit} split {split} rooms {[(r['type'], round(r['area'])) for r in chosen]} rows {n_rows} "
        f"load {t_load:.1f}s total {time.time() - t0:.1f}s " + " ".join(f"{k} {v:.1f}s" for k, v in T.items()))
    return n_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True, help="text file, one unit per line (e.g. ProcTHOR/1/ProcTHOR-Train-293)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--dest", default="data/shadownet", help="dataset root: shards, manifests, logs")
    ap.add_argument("--stage", default=None, help="optional local staging dir; shards are copied to --dest when closed")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--lightings", type=int, default=3)
    ap.add_argument("--rooms-per-house", type=int, default=2)
    ap.add_argument("--all-rooms", action="store_true", help="small datasets: use every room")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--path-depth", type=int, default=8)
    ap.add_argument("--denoiser", default="oidn")
    ap.add_argument("--min-edge-frac", type=float, default=0.002)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--claims", default=None, help="dir of per-unit claim files shared by all workers (default: <dest>/claims)")
    ap.add_argument("--ignore-claims", action="store_true", help="clean-up pass: redo any unit not in a manifest")
    ap.add_argument("--ignore-done", action="store_true", help="redo listed units even if a manifest has them (e.g. 0-row units)")
    ap.add_argument("--reverse", action="store_true", help="walk the list from the end (helper workers)")
    ap.add_argument("--hdr", default="per_light", choices=["none", "combined", "per_light"])
    args = ap.parse_args()

    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_samples_per_pixel(args.spp)
    sapien.render.set_ray_tracing_path_depth(args.path_depth)
    sapien.render.set_ray_tracing_denoiser(args.denoiser)

    units = [u.strip() for u in open(args.units) if u.strip()]
    mine = units[args.worker::args.n_workers]
    if args.reverse:
        mine = mine[::-1]
    done = done_units(args.dest)
    claim_dir = args.claims or os.path.join(args.dest, "claims")
    os.makedirs(claim_dir, exist_ok=True)

    def claim(u):
        """Atomic per-unit claim (O_EXCL) so several workers can share one list."""
        if args.ignore_claims:
            return True
        try:
            fd = os.open(os.path.join(claim_dir, u.replace("/", "__")), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, f"{socket.gethostname()} {os.getpid()} {tag} {time.time():.0f}\n".encode()); os.close(fd)
        return True

    def unclaim(u):
        try:
            os.remove(os.path.join(claim_dir, u.replace("/", "__")))
        except OSError:
            pass
    tag = args.tag or f"{os.path.basename(args.units).split('.')[0]}-w{args.worker:03d}"
    writer = ShardWriter(tag, args.dest, args.stage)
    os.makedirs(os.path.join(args.dest, "logs"), exist_ok=True)
    logf = open(os.path.join(args.dest, "logs", f"{tag}.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {socket.gethostname()} {tag} {msg}"
        print(line, flush=True)
        if logf:
            logf.write(line + "\n"); logf.flush()

    # keep one scene (and so the Vulkan context) alive for the whole process: re-creating the
    # context for every house failed with vk::ErrorIncompatibleDriver after a few houses
    keep_alive = sapien.Scene()  # noqa: F841
    log(f"{len(mine)} units ({len(done & set(mine))} already done), dest {writer.dest}"
        + (f", staging {writer.stage}" if writer.stage else ""))
    fails = 0
    for k, u in enumerate(mine):
        if k % 20 == 0:
            done = done_units(args.dest)
        if (u in done and not args.ignore_done) or not claim(u):
            continue
        try:
            process_unit(u, args, writer, log)
            fails = 0
        except Exception:
            log(f"FAILED {u}\n{traceback.format_exc()}")
            writer.abort_unit(u)
            unclaim(u)
            fails += 1
            if fails >= 3:  # broken GPU / driver: stop so the worker can be restarted elsewhere
                writer.close_shard()
                log("worker EXIT after 3 consecutive failures")
                sys.exit(3)
    writer.close_shard()
    log("worker done")


if __name__ == "__main__":
    main()
