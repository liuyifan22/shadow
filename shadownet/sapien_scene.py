"""Build a SAPIEN scene that mirrors datagen/thor.py exactly (same glbs, same world poses), so
SAPIEN-rendered images and the trimesh used for exact shadow labels share geometry by construction."""
import os

import numpy as np
import sapien
import transforms3d

from datagen import thor
from shadownet.fix_glbs import fixed_path  # repaired copies of GLBs SAPIEN cannot load


def glb_list(dataset, name):
    """[(path, 4x4 world matrix, tag)] in the same order and with the same poses as thor.load_scene."""
    cfg = thor.scene_config(dataset, name)
    out = []
    q_bg = thor._q([1, 0, 0], 90)
    if dataset == "ProcTHOR":
        q_bg = transforms3d.quaternions.qmult(q_bg, thor._q([0, -1, 0], 90))
    stage = cfg["stage_instance"]["template_name"]
    out.append((os.path.join(thor.AI2, "ai2thor-hab/assets", f"{stage}.glb"), thor._pose(q_bg), "stage"))
    for obj in cfg["object_instances"]:
        q = transforms3d.quaternions.qmult(thor._q([1, 0, 0], 90), np.asarray(obj["rotation"], float))
        t = obj["translation"]
        p = [t[0], -t[2], t[1]]
        sc = obj.get("non_uniform_scale", [1, 1, 1])
        path = os.path.join(thor.AI2, "ai2thorhab-uncompressed/assets", f"{obj['template_name']}.glb")
        out.append((path, thor._pose(q, p, sc), os.path.basename(obj["template_name"])))
    return out


def _decompose(M):
    """4x4 = T * R * S (positive scale; a mirror is folded into the scale's sign)."""
    A = M[:3, :3]
    s = np.linalg.norm(A, axis=0)
    R = A / s
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
        s[0] *= -1
    return M[:3, 3], transforms3d.quaternions.mat2quat(R), s


def add_glbs(scene: "sapien.Scene", items):
    for path, M, tag in items:
        p, q, s = _decompose(M)
        shape = sapien.render.RenderShapeTriangleMesh(fixed_path(path), scale=s.tolist())
        body = sapien.render.RenderBodyComponent()
        body.attach(shape)
        ent = sapien.Entity()
        ent.add_component(body)
        ent.set_pose(sapien.Pose(p, q))
        ent.name = tag
        scene.add_entity(ent)


def set_camera_pose(cam, c2w):
    c2w = np.asarray(c2w, float)
    # columns = SAPIEN camera axes (x forward, y left, z up) in OpenCV camera coords (x right, y down, z fwd)
    R = c2w[:3, :3] @ np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
    cam.entity.set_pose(sapien.Pose(c2w[:3, 3], transforms3d.quaternions.mat2quat(R)))
