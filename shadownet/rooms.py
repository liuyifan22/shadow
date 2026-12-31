"""Split an AI2-THOR house into rooms from its geometry and type each room from its objects.

ManiSkill's habitat configs carry no room annotations, so:
  1. floor cells: a 5 cm grid; a cell is floor if a downward ray from 1 m hits a stage face
     with an upward normal near the floor level;
  2. walls: stage faces sliced by a horizontal plane above door height (doorways are open
     below ~2.1 m but the wall above them is closed), rasterised into the grid;
  3. rooms = 4-connected components of floor cells minus wall cells (area >= 2 m^2);
  4. type = vote of the objects standing in the room (bed -> bedroom, toilet -> bathroom, ...).
"""
import numpy as np
import trimesh
from scipy import ndimage

CELL = 0.05
TYPE_KEYS = {
    "bathroom": ["toilet", "shower", "bathtub", "towelholder", "toiletpaper"],  # no "sink": kitchens have sinks
    "kitchen": ["fridge", "stoveburner", "stoveknob", "microwave", "coffeemachine", "toaster", "countertop", "dishsponge", "pan_", "pot_"],
    "bedroom": ["bed_", "bed", "alarmclock", "pillow", "dresser"],
    "living": ["sofa", "armchair", "tvstand", "television", "coffeetable", "ottoman", "fireplace"],
}


def _object_type_votes(tag):
    t = tag.lower()
    out = []
    for rtype, keys in TYPE_KEYS.items():
        if any(k in t for k in keys):
            out.append(rtype)
    return out


def segment_rooms(scene, object_positions, min_area=2.0):
    """scene: thor.load_scene() dict. object_positions: [(tag, xyz)].
    Returns (rooms, grid) with rooms = [dict(id, type, mask_idx, center, half, area, floor_z, ceil_z, votes)]
    and grid = dict(x0, y0, cell, label) (label[i, j] = room id or -1)."""
    mesh, tag = scene["mesh"], scene["face_tag"]
    st = scene["tags"].index("stage")
    sf = np.nonzero(tag == st)[0]
    stage = trimesh.Trimesh(mesh.vertices, mesh.faces[sf], process=False)
    fn = stage.face_normals
    lo, hi = stage.bounds
    up = fn[:, 2] > 0.9
    if up.any():  # area-weighted 5th percentile: many small counter-top faces must not lift the floor level
        zc, w = stage.triangles_center[up][:, 2], stage.area_faces[up]
        o = np.argsort(zc); cw = np.cumsum(w[o]) / w.sum()
        floor_z = float(zc[o][np.searchsorted(cw, 0.05)])
    else:
        floor_z = float(lo[2])
    ceil_z = float(hi[2])

    nx = int(np.ceil((hi[0] - lo[0]) / CELL)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / CELL)) + 1
    xs = lo[0] + (np.arange(nx) + 0.5) * CELL
    ys = lo[1] + (np.arange(ny) + 0.5) * CELL
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    org = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, floor_z + 1.0)], 1)
    isect = trimesh.ray.ray_pyembree.RayMeshIntersector(stage)
    loc, iray, itri = isect.intersects_location(org, np.tile([0, 0, -1.0], (len(org), 1)), multiple_hits=False)
    floor = np.zeros(len(org), bool)
    ok = (np.abs(fn[itri, 2]) > 0.9) & (np.abs(loc[:, 2] - floor_z) < 0.15)  # floors can be double-sided
    floor[iray[ok]] = True
    floor = floor.reshape(nx, ny)

    # wall slice above door height
    z_slice = floor_z + min(2.25, 0.85 * (ceil_z - floor_z))
    walls = np.zeros((nx, ny), bool)
    vert = np.nonzero(np.abs(fn[:, 2]) < 0.2)[0]
    if len(vert):
        wmesh = trimesh.Trimesh(stage.vertices, stage.faces[vert], process=False)
        segs = trimesh.intersections.mesh_plane(wmesh, [0, 0, 1.0], [0, 0, z_slice])
        for a, b in segs:
            n = int(np.ceil(np.linalg.norm(b[:2] - a[:2]) / (CELL * 0.5))) + 1
            pts = a[None, :2] + np.linspace(0, 1, n)[:, None] * (b[:2] - a[:2])[None]
            ii = np.clip(((pts[:, 0] - lo[0]) / CELL).astype(int), 0, nx - 1)
            jj = np.clip(((pts[:, 1] - lo[1]) / CELL).astype(int), 0, ny - 1)
            walls[ii, jj] = True
    walls = ndimage.binary_dilation(walls, iterations=1)

    lab, n = ndimage.label(floor & ~walls)
    rooms = []
    label = -np.ones((nx, ny), int)
    for k in range(1, n + 1):
        m = lab == k
        area = m.sum() * CELL * CELL
        if area < min_area:
            continue
        rid = len(rooms)
        label[m] = rid
        ii, jj = np.nonzero(m)
        x0, x1 = xs[ii].min() - CELL / 2, xs[ii].max() + CELL / 2
        y0, y1 = ys[jj].min() - CELL / 2, ys[jj].max() + CELL / 2
        rooms.append(dict(id=rid, area=float(area), center=[(x0 + x1) / 2, (y0 + y1) / 2],
                          half=[(x1 - x0) / 2, (y1 - y0) / 2], floor_z=floor_z, ceil_z=ceil_z, votes={}))
    # type by object votes
    for tg, p in object_positions:
        i, j = int((p[0] - lo[0]) / CELL), int((p[1] - lo[1]) / CELL)
        if 0 <= i < nx and 0 <= j < ny and label[i, j] >= 0:
            v = rooms[label[i, j]]["votes"]
            for t in _object_type_votes(tg):
                v[t] = v.get(t, 0) + 1
    for r in rooms:
        v = r["votes"]
        if v.get("bathroom", 0) >= 1:
            r["type"] = "bathroom"
        elif v:
            r["type"] = max(v, key=v.get)
        else:
            r["type"] = "other"
    grid = dict(x0=float(lo[0]), y0=float(lo[1]), cell=CELL, label=label)
    return rooms, grid


def in_room(grid, rid, p):
    i, j = int((p[0] - grid["x0"]) / grid["cell"]), int((p[1] - grid["y0"]) / grid["cell"])
    L = grid["label"]
    return 0 <= i < L.shape[0] and 0 <= j < L.shape[1] and L[i, j] == rid
