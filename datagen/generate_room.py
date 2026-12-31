"""Generate an indoor AI2-THOR or ReplicaCAD room (ManiSkill scene assets) in the scene format of docs/data_format.md.

  python -m datagen.generate_room --dataset iTHOR --name FloorPlan1_physics --out data/ithor_kitchen1
  python -m datagen.generate_room --dataset ReplicaCAD --name apt_0 --room_center -1.0 -1.75 --room_half 1.75 2.5 --out data/replica_kitchen
  python -m datagen.generate_room --dataset ProcTHOR --name 1/ProcTHOR-Train-293 --room_center 1.2 3.4 --room_half 2 2 --out data/procthor_293

- Geometry and textures: ManiSkill's AI2-THOR / ReplicaCAD scene (stage + objects), world-posed, z up.
- Light: a point lamp ~0.3 m below the ceiling, offset from the room centre.
- Cameras: inside the room at 1.0-1.6 m; a walk-through loop looking inward/outward/tangent
  (train, test) and close-up views 0.5-1.2 m from surfaces (test_near).
- Renderer: exact ray casting (raycast.py) against the same mesh written to mesh.ply.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys

import numpy as np
import trimesh

if __package__ in (None, ""):  # also allow `python datagen/<script>.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen import cameras, indoor, raycast, thor  # noqa: E402
from datagen.generate import render_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="iTHOR", choices=["iTHOR", "ProcTHOR", "ArchitecTHOR", "RoboTHOR", "ReplicaCAD"])
    ap.add_argument("--name", required=True, help="e.g. FloorPlan1_physics, 1/ProcTHOR-Train-293")
    ap.add_argument("--out", required=True)
    ap.add_argument("--room_center", type=float, nargs=2, default=None, help="xy of the room (multi-room houses)")
    ap.add_argument("--room_half", type=float, nargs=2, default=None, help="xy half-size of the room")
    ap.add_argument("--below_ceiling", type=float, default=0.3)
    ap.add_argument("--lamp_offset", type=float, default=0.25, help="lamp offset from centre (fraction of half-size)")
    ap.add_argument("--ambient", type=float, default=0.25)
    ap.add_argument("--ss", type=int, default=3)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--fov", type=float, default=60.0)
    ap.add_argument("--n_train", type=int, default=150)
    ap.add_argument("--n_test", type=int, default=50)
    ap.add_argument("--n_near", type=int, default=30)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    sc = thor.load_scene(a.dataset, a.name)
    mesh = sc["mesh"]
    lo, hi = thor.room_extent(sc)
    if a.room_center is not None:
        c, h = np.asarray(a.room_center), np.asarray(a.room_half)
        lo = np.array([c[0] - h[0], c[1] - h[1], lo[2]]); hi = np.array([c[0] + h[0], c[1] + h[1], hi[2]])
    center = (lo + hi) / 2
    half_xy = (hi - lo)[:2] / 2

    isect = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    rq = indoor.RoomQuery(isect, np.stack([lo, hi]), object_faces=sc["face_tag"] != sc["tags"].index("stage"))
    lamp, ceil_z = indoor.place_ceiling_lamp(rq, center, half_xy, a.below_ceiling, a.lamp_offset, seed=a.seed)
    light = {"type": "point", "direction": None, "position": lamp.tolist()}
    # bbox = room interior, floor to ceiling (contract: region of interest)
    bbox = np.stack([lo, hi])
    bbox[1, 2] = min(hi[2], ceil_z + 0.05)

    rig = indoor.make_indoor_rig(rq, center, half_xy, a.n_train, a.n_test, a.n_near, seed=a.seed)
    K = cameras.intrinsics(a.res, a.res, a.fov)
    frames = [{"id": f"{i:03d}", "split": s, "c2w": c2w.tolist(), **K} for i, (s, c2w) in enumerate(rig)]
    counts = {s: sum(f["split"] == s for f in frames) for s in ("train", "test", "test_near")}

    fc = np.array([m["factor"] for m in sc["materials"]])[sc["face_mat"]] ** (1 / 2.2)
    gt = trimesh.Trimesh(mesh.vertices, mesh.faces, face_colors=(np.clip(fc, 0, 1) * 255).astype(np.uint8), process=False)
    gt.export(os.path.join(out, "mesh.ply"))

    meta = {
        "bbox": bbox.tolist(),
        "light": light,
        "frames": frames,
        "scene": f"{a.dataset}/{a.name}",
        "renderer": "raycast-embree",
        "mesh_bounds": mesh.bounds.tolist(),
        "ceiling_z": float(ceil_z),
        "ambient": a.ambient,
        "gamma": 2.2,
        "point_falloff": "inverse-square normalised at 2.5 m, capped at 2x (RGB only; S unaffected)",
    }
    with open(os.path.join(out, "scene.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[{a.name}] faces={len(mesh.faces)} materials={len(sc['materials'])} room={np.round(bbox, 2).tolist()} "
          f"lamp={np.round(lamp, 2).tolist()} frames={counts}", flush=True)

    shader = raycast.TexturedShader(mesh.faces, sc["uv"], sc["face_mat"], sc["materials"])
    opts = dict(ss=a.ss, ambient=a.ambient, sky=(0.0, 0.0, 0.0))
    render_all(out, mesh, shader, sc["cnormals"], frames, light, opts, a.workers, tag=os.path.basename(out))


if __name__ == "__main__":
    main()
