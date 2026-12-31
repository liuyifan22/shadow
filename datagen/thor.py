"""Load ManiSkill AI2-THOR scenes (iTHOR / ProcTHOR / ArchitecTHOR / RoboTHOR) as one
world-posed, textured trimesh, following mani_skill/utils/scene_builder/ai2thor/scene_builder.py:

- habitat assets are y-up; world is z-up: q = Rx(+90deg) * q_obj, p = (tx, -tz, ty)
- ProcTHOR stages get an extra Ry(-90deg): q_stage = Rx(90) * Ry(-90)
- stage glb from ai2thor-hab/assets, object glbs from ai2thorhab-uncompressed/assets

Also loads ReplicaCAD apartments (load_replicacad). Assets: ManiSkill's scene datasets under
$MS_ASSET_DIR (default data/assets/maniskill), i.e. scene_datasets/ai2thor and
scene_datasets/replica_cad_dataset (python -m mani_skill.utils.download_asset AI2THOR / ReplicaCAD).

Transparent materials (alpha < 0.6, e.g. window glass) are dropped from both rendering
and mesh.ply so the GT mesh is exactly the rendered geometry.
"""
import json
import os

import numpy as np
import transforms3d
import transforms3d.euler
import trimesh
from PIL import Image

ROOT = os.environ.get("MS_ASSET_DIR", "data/assets/maniskill")
AI2 = os.path.join(ROOT, "scene_datasets/ai2thor")
RCAD = os.path.join(ROOT, "scene_datasets/replica_cad_dataset")
MAX_TEX = 1024
# SAPIEN renders a material whose alpha is exactly 0 ("fully transparent", a modelling error)
# as opaque. shadownet/gen.py sets True so its labels match SAPIEN renders; the benchmark scenes use False.
SAPIEN_OPAQUE_FULLY_TRANSPARENT = False
# Optional path -> path mapping applied to every GLB before loading. shadownet/gen.py sets it to
# shadownet.fix_glbs.fixed_path (the repaired copies SAPIEN renders); the benchmark scenes use the originals.
GLB_PATH_HOOK = None


def _q(axis, deg):
    return transforms3d.quaternions.axangle2quat(np.asarray(axis, float), np.deg2rad(deg))


def _pose(q, p=(0, 0, 0), scale=(1, 1, 1)):
    M = np.eye(4)
    M[:3, :3] = transforms3d.quaternions.quat2mat(q) @ np.diag(scale)
    M[:3, 3] = p
    return M


def scene_config(dataset, name):
    """dataset in {iTHOR, ProcTHOR, ArchitecTHOR, RoboTHOR}; name e.g. FloorPlan1_physics or 1/ProcTHOR-Train-293."""
    path = os.path.join(AI2, "ai2thor-hab/configs/scenes", dataset, f"{name}.scene_instance.json")
    with open(path) as f:
        return json.load(f)


def _material_of(geom, cache):
    """Return (key, material dict) or None if transparent."""
    vis = geom.visual
    factor = np.ones(3)
    img = None
    alpha = 1.0
    if isinstance(vis, trimesh.visual.TextureVisuals) and vis.material is not None:
        mat = vis.material
        if isinstance(mat, trimesh.visual.material.SimpleMaterial):
            mat = mat.to_pbr()
        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None:
            bcf = np.asarray(bcf, float)
            bcf = bcf / 255.0 if bcf.max() > 1.0 else bcf
            factor = bcf[:3]
            alpha = bcf[3] if len(bcf) > 3 else 1.0
        tex = getattr(mat, "baseColorTexture", None)
        if tex is not None and vis.uv is not None:
            key = id(tex)
            if key not in cache:
                im = tex.convert("RGBA")
                a = np.asarray(im)[..., 3]
                if im.width > MAX_TEX or im.height > MAX_TEX:
                    s = MAX_TEX / max(im.width, im.height)
                    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BILINEAR)
                # keep `tex` referenced so its id() is never reused by another image
                cache[key] = (np.ascontiguousarray(np.asarray(im)[..., :3]), float(a.mean()) / 255.0, tex)
            img, tex_alpha, _ = cache[key]
            if getattr(mat, "alphaMode", None) == "BLEND":
                alpha *= tex_alpha
        if getattr(mat, "alphaMode", None) == "BLEND" and alpha < 0.6:
            if not (SAPIEN_OPAQUE_FULLY_TRANSPARENT and alpha < 1e-3):
                return None
    elif isinstance(vis, trimesh.visual.ColorVisuals):
        fc = np.asarray(vis.face_colors, float) / 255.0
        factor = np.median(fc[:, :3], 0)
        if np.median(fc[:, 3]) < 0.6:
            return None
    # linearise the sRGB factor; textures are linearised after sampling
    return {"image": img, "factor": np.clip(factor, 0, 1) ** 2.2}


def _load_glb(path, M_world, parts, cache, tag):
    if GLB_PATH_HOOK is not None:
        path = GLB_PATH_HOOK(path)
    sc = trimesh.load(path, force="scene", process=False)
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname]
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        mat = _material_of(g, cache)
        if mat is None:
            continue
        A = M_world @ T
        v = trimesh.transform_points(g.vertices, A)
        R = A[:3, :3]
        nrm = None
        if "vertex_normals" in g._cache.cache or g.vertex_normals is not None:
            nrm = g.vertex_normals @ np.linalg.inv(R)  # row-vector form of inv(R)^T n
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        faces = g.faces
        if np.linalg.det(R) < 0:  # mirrored transform: keep outward winding
            faces = faces[:, ::-1]
        uv = None
        if isinstance(g.visual, trimesh.visual.TextureVisuals) and g.visual.uv is not None:
            uv = np.asarray(g.visual.uv, float)
            uv = np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1)  # trimesh flips v on load; back to image rows
        parts.append(dict(v=v, f=faces, n=nrm, uv=uv, mat=mat, tag=tag))


def _urdf_parts(urdf, M_root, parts, cache, tag):
    """Visual meshes of a URDF at joint position 0 (closed doors / drawers), posed by M_root (incl. scale)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(urdf).getroot()
    d = os.path.dirname(urdf)

    def org(el):
        o = el.find("origin")
        xyz = np.array(o.get("xyz", "0 0 0").split(), float) if o is not None else np.zeros(3)
        rpy = np.array(o.get("rpy", "0 0 0").split(), float) if o is not None else np.zeros(3)
        M = np.eye(4)
        M[:3, :3] = transforms3d.euler.euler2mat(*rpy, "sxyz"); M[:3, 3] = xyz
        return M
    joints = [(j.find("parent").get("link"), j.find("child").get("link"), org(j)) for j in root.findall("joint")]
    children = {c for _, c, _ in joints}
    T = {l.get("name"): None for l in root.findall("link")}
    for l in T:
        if l not in children:
            T[l] = np.eye(4)
    for _ in range(len(joints) + 1):
        for pa, ch, M in joints:
            if T.get(pa) is not None and T.get(ch) is None:
                T[ch] = T[pa] @ M
    for l in root.findall("link"):
        for v in l.findall("visual"):
            m = v.find("geometry/mesh")
            if m is None:
                continue
            sc = np.array(m.get("scale", "1 1 1").split(), float)
            M = M_root @ T[l.get("name")] @ org(v) @ np.diag([*sc, 1.0])
            _load_glb(os.path.join(d, m.get("filename")), M, parts, cache, tag)


def load_replicacad(name):
    """ReplicaCAD apartment (habitat y-up -> z-up like mani_skill/utils/scene_builder/replicacad): pose = Rx(90) * (t, q);
    articulated furniture (counters, fridge, cabinets, doors) from its URDF at the closed configuration."""
    with open(os.path.join(RCAD, "configs/scenes", f"{name}.scene_instance.json")) as f:
        cfg = json.load(f)
    parts, cache = [], {}
    qx = _q([1, 0, 0], 90)
    Rx = _pose(qx)
    stage = os.path.basename(cfg["stage_instance"]["template_name"])
    _load_glb(os.path.join(RCAD, "stages", f"{stage}.glb"), Rx, parts, cache, "stage")
    for obj in cfg["object_instances"]:
        oc = os.path.join(RCAD, "configs/objects", os.path.basename(obj["template_name"]) + ".object_config.json")
        with open(oc) as f:
            ra = json.load(f)["render_asset"]
        M = Rx @ _pose(np.asarray(obj["rotation"], float), obj["translation"])
        _load_glb(os.path.normpath(os.path.join(os.path.dirname(oc), ra)), M, parts, cache, os.path.basename(obj["template_name"]))
    for art in cfg.get("articulated_object_instances", []):
        t = art["template_name"]
        s = art.get("uniform_scale", 1.0)
        M = Rx @ _pose(np.asarray(art["rotation"], float), art["translation"]) @ np.diag([s, s, s, 1.0])
        _urdf_parts(os.path.join(RCAD, "urdf", t, f"{t}.urdf"), M, parts, cache, t)
    # the ReplicaCAD stage has no ceiling: close the apartment with a flat white one at the wall top
    V = np.concatenate([q["v"] for q in parts if q["tag"] == "stage"])
    lo, hi = V.min(0), V.max(0)
    z = hi[2]
    v = np.array([[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]])
    f = np.array([[0, 2, 1], [0, 3, 2]])                    # normal -z (faces the room)
    parts.append(dict(v=v, f=f, n=np.tile([0.0, 0.0, -1.0], (4, 1)), uv=None,
                      mat={"image": None, "factor": np.full(3, 0.85 ** 2.2)}, tag="stage"))
    return parts


def load_scene(dataset, name):
    """Returns dict(mesh, uv, face_mat, materials, cnormals, face_tag, tags, stage_faces)."""
    parts, cache = [], {}
    if dataset == "ReplicaCAD":
        parts = load_replicacad(name)
        return _merge(parts)
    cfg = scene_config(dataset, name)
    q_bg = _q([1, 0, 0], 90)
    if dataset == "ProcTHOR":
        q_bg = transforms3d.quaternions.qmult(q_bg, _q([0, -1, 0], 90))
    stage = cfg["stage_instance"]["template_name"]
    _load_glb(os.path.join(AI2, "ai2thor-hab/assets", f"{stage}.glb"), _pose(q_bg), parts, cache, "stage")
    for obj in cfg["object_instances"]:
        q = transforms3d.quaternions.qmult(_q([1, 0, 0], 90), np.asarray(obj["rotation"], float))
        t = obj["translation"]
        p = [t[0], -t[2], t[1]]
        sc = obj.get("non_uniform_scale", [1, 1, 1])
        path = os.path.join(AI2, "ai2thorhab-uncompressed/assets", f"{obj['template_name']}.glb")
        _load_glb(path, _pose(q, p, sc), parts, cache, os.path.basename(obj["template_name"]))
    return _merge(parts)


def _merge(parts):
    mats, mat_index = [], {}
    V, F, UV, N, FM, FT = [], [], [], [], [], []
    tags = sorted({p["tag"] for p in parts})
    tag_id = {t: i for i, t in enumerate(tags)}
    off = 0
    for p in parts:
        key = (id(p["mat"]["image"]) if p["mat"]["image"] is not None else None, tuple(np.round(p["mat"]["factor"], 4)))
        if key not in mat_index:
            mat_index[key] = len(mats); mats.append(p["mat"])
        nv = len(p["v"])
        V.append(p["v"]); F.append(p["f"] + off)
        UV.append(p["uv"] if p["uv"] is not None else np.zeros((nv, 2)))
        N.append(p["n"] if p["n"] is not None else np.zeros((nv, 3)))
        FM.append(np.full(len(p["f"]), mat_index[key])); FT.append(np.full(len(p["f"]), tag_id[p["tag"]]))
        off += nv
    V = np.concatenate(V); F = np.concatenate(F)
    mesh = trimesh.Trimesh(V, F, process=False)
    vn = np.concatenate(N)
    cn = vn[F]                                             # [F,3,3] per-corner shading normals
    bad = np.linalg.norm(cn, axis=-1) < 0.5                # no normals in file -> face normal
    fn = mesh.face_normals
    cn[bad] = np.repeat(fn[:, None], 3, 1)[bad]
    # glb normals that disagree strongly with the geometry (flipped data) -> face normal
    agree = np.einsum("fcj,fj->fc", cn, fn) > -0.2
    cn[~agree] = np.repeat(fn[:, None], 3, 1)[~agree]
    return dict(mesh=mesh, uv=np.concatenate(UV), face_mat=np.concatenate(FM), materials=mats,
                cnormals=cn, face_tag=np.concatenate(FT), tags=tags)


def room_extent(scene):
    """Interior bbox of the stage (floor to ceiling), from stage geometry."""
    mesh, tag = scene["mesh"], scene["face_tag"]
    st = scene["tags"].index("stage")
    sf = tag == st
    tri = mesh.triangles[sf]
    return tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
