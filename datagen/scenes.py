"""Scene definitions: geometry (trimesh, world frame, z up, metres) + procedural albedo.

Every scene is a list of `Obj`s. Geometry is shared by all renderers, so the
GT mesh written to mesh.ply is exactly what was rendered.
"""
from dataclasses import dataclass, field

import numpy as np
import trimesh


@dataclass
class Obj:
    name: str
    mesh: trimesh.Trimesh          # world coordinates
    color: tuple                   # base albedo (linear RGB, 0..1)
    pattern: str = "noise"         # "noise" | "checker" | "stripes"
    scale: float = 0.1             # pattern scale (metres)
    smooth: bool = False           # interpolate vertex normals for shading
    is_ground: bool = False


@dataclass
class SceneSpec:
    name: str
    objects: list
    target: tuple                  # camera look-at point
    radius: float                  # train camera distance
    elev_range: tuple = (25.0, 65.0)
    azim_range: tuple = (-180.0, 180.0)
    light_azim: float = 30.0       # degrees, from +x toward +y
    light_elev: float = 50.0
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- primitives
def _place(m, center=(0, 0, 0), yaw=0.0, rot=None):
    m = m.copy()
    if rot is not None:
        m.apply_transform(rot)
    if yaw:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(yaw), [0, 0, 1]))
    m.apply_translation(center)
    return m


def box(extents, center, yaw=0.0):
    return _place(trimesh.creation.box(extents=extents), center, yaw)


def box_on_ground(extents, xy, z0=0.0, yaw=0.0):
    ex = np.asarray(extents, float)
    return box(ex, (xy[0], xy[1], z0 + ex[2] / 2), yaw)


def cylinder(radius, height, xy, z0=0.0):
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=96)
    return _place(m, (xy[0], xy[1], z0 + height / 2))


def sphere(radius, center):
    return _place(trimesh.creation.icosphere(subdivisions=5, radius=radius), center)


def torus_upright(major, minor, center, yaw=0.0):
    m = trimesh.creation.torus(major_radius=major, minor_radius=minor,
                               major_sections=96, minor_sections=48)
    rx = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    return _place(m, center, yaw, rot=rx)


def cone(radius, height, xy, z0=0.0):
    m = trimesh.creation.cone(radius=radius, height=height, sections=96)
    return _place(m, (xy[0], xy[1], z0))


GROUND_HALF = 25.0


def ground(color=(0.55, 0.52, 0.47), scale=0.25):
    m = box((2 * GROUND_HALF, 2 * GROUND_HALF, 0.1), (0, 0, -0.05))
    return Obj("ground", m, color, "checker", scale, is_ground=True)


# ---------------------------------------------------------------- scenes
def tabletop():
    objs = [
        ground(),
        Obj("box", box_on_ground((0.5, 0.4, 0.4), (-0.6, 0.45), yaw=20), (0.75, 0.25, 0.2), "noise", 0.06),
        Obj("sphere", sphere(0.25, (0.55, 0.5, 0.25)), (0.2, 0.35, 0.75), "stripes", 0.05, smooth=True),
        Obj("cylinder", cylinder(0.18, 0.6, (0.6, -0.5)), (0.25, 0.65, 0.3), "stripes", 0.04, smooth=True),
        Obj("torus", torus_upright(0.25, 0.07, (-0.45, -0.5, 0.32), yaw=30), (0.85, 0.7, 0.2), "noise", 0.04, smooth=True),
        Obj("base", box_on_ground((0.3, 0.3, 0.3), (0.0, 0.0), yaw=-15), (0.6, 0.4, 0.65), "checker", 0.05),
        Obj("ball", sphere(0.12, (0.0, 0.0, 0.42)), (0.8, 0.5, 0.3), "noise", 0.03, smooth=True),
        Obj("cone", cone(0.15, 0.45, (-0.1, 0.95)), (0.3, 0.6, 0.7), "stripes", 0.04, smooth=True),
    ]
    return SceneSpec("tabletop", objs, target=(0, 0, 0.2), radius=3.2,
                     light_azim=30.0, light_elev=50.0)


def overhang():
    """Geometry whose undersides are rarely seen but whose shadows are."""
    objs = [ground(color=(0.5, 0.53, 0.5))]
    # arch: two pillars + lintel
    for i, x in enumerate((-0.45, 0.45)):
        objs.append(Obj(f"pillar{i}", box_on_ground((0.15, 0.15, 0.7), (x, 0.0)), (0.7, 0.65, 0.55), "noise", 0.05))
    objs.append(Obj("lintel", box((1.2, 0.22, 0.12), (0.0, 0.0, 0.76)), (0.65, 0.3, 0.25), "checker", 0.06))
    # mushroom table: thin disc on a thin leg
    objs.append(Obj("leg", cylinder(0.035, 0.5, (0.3, 0.95)), (0.4, 0.4, 0.45), "stripes", 0.03, smooth=True))
    objs.append(Obj("disc", cylinder(0.38, 0.05, (0.3, 0.95), z0=0.5), (0.25, 0.45, 0.7), "noise", 0.05, smooth=True))
    # cantilever: vertical slab + horizontal shelf sticking out at the top
    objs.append(Obj("slab", box_on_ground((0.1, 0.6, 0.65), (-1.0, -0.55)), (0.6, 0.6, 0.3), "noise", 0.05))
    objs.append(Obj("shelf", box((0.6, 0.6, 0.06), (-0.75, -0.55, 0.62)), (0.3, 0.6, 0.4), "checker", 0.06))
    # a T on a stick with a ball on top (thin structure)
    objs.append(Obj("pole", cylinder(0.025, 0.9, (0.9, -0.6)), (0.8, 0.8, 0.8), "stripes", 0.03, smooth=True))
    objs.append(Obj("pole_ball", sphere(0.1, (0.9, -0.6, 0.97)), (0.8, 0.3, 0.5), "noise", 0.03, smooth=True))
    return SceneSpec("overhang", objs, target=(0, 0, 0.3), radius=3.6,
                     light_azim=-60.0, light_elev=50.0)


def room():
    """Small open room: floor + two walls + furniture-like boxes.

    Walls are on the +y (back) and -x (left) sides, so the open quadrant is
    x>0, y<0. Cameras and light come from the open side.
    """
    objs = [ground(color=(0.5, 0.5, 0.5), scale=0.5)]
    objs.append(Obj("floor", box((4.0, 4.0, 0.02), (0, 0, 0.01)), (0.6, 0.45, 0.3), "stripes", 0.12))
    objs.append(Obj("wall_back", box((4.2, 0.1, 2.0), (-0.05, 2.05, 1.0)), (0.8, 0.78, 0.7), "noise", 0.15))
    objs.append(Obj("wall_left", box((0.1, 4.0, 2.0), (-2.05, 0.0, 1.0)), (0.72, 0.78, 0.8), "noise", 0.15))
    # table: top + 4 legs
    tx, ty = 0.4, 0.5
    objs.append(Obj("table_top", box((1.0, 0.6, 0.05), (tx, ty, 0.745)), (0.55, 0.35, 0.2), "stripes", 0.05))
    for i, (dx, dy) in enumerate([(-0.45, -0.25), (0.45, -0.25), (-0.45, 0.25), (0.45, 0.25)]):
        objs.append(Obj(f"table_leg{i}", box_on_ground((0.05, 0.05, 0.72), (tx + dx, ty + dy), z0=0.0),
                        (0.4, 0.25, 0.15), "noise", 0.03))
    objs.append(Obj("lamp", sphere(0.1, (tx + 0.2, ty, 0.87)), (0.9, 0.85, 0.5), "noise", 0.03, smooth=True))
    # cabinet against the back wall
    objs.append(Obj("cabinet", box_on_ground((0.6, 0.4, 1.2), (-1.2, 1.75)), (0.35, 0.45, 0.6), "checker", 0.1))
    # sofa along the left wall: seat + backrest
    objs.append(Obj("sofa_seat", box_on_ground((0.8, 1.5, 0.4), (-1.55, -0.4)), (0.7, 0.3, 0.3), "noise", 0.06))
    objs.append(Obj("sofa_back", box_on_ground((0.2, 1.5, 0.45), (-1.9, -0.4), z0=0.4), (0.6, 0.25, 0.25), "noise", 0.06))
    # wall shelf (overhang casting onto the back wall)
    objs.append(Obj("wall_shelf", box((0.9, 0.25, 0.04), (0.5, 1.875, 1.4)), (0.3, 0.55, 0.35), "stripes", 0.04))
    # stool
    objs.append(Obj("stool", cylinder(0.18, 0.45, (1.2, -0.6)), (0.25, 0.6, 0.65), "stripes", 0.04, smooth=True))
    return SceneSpec("room", objs, target=(-0.2, 0.3, 0.7), radius=5.0,
                     elev_range=(25.0, 60.0), azim_range=(-115.0, 25.0),
                     light_azim=-45.0, light_elev=50.0)


SCENES = {"tabletop": tabletop, "overhang": overhang, "room": room}


# ---------------------------------------------------------------- albedo
def _noise(x, seed, scale):
    """Smooth multi-scale procedural noise in [0,1] (sum of random sinusoids)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(len(x))
    tot = 0.0
    for octave in range(3):
        f = (2.0 ** octave) / scale
        for _ in range(4):
            w = rng.normal(size=3)
            w = w / np.linalg.norm(w) * f * 2 * np.pi
            amp = 0.5 ** octave
            acc += amp * np.sin(x @ w + rng.uniform(0, 2 * np.pi))
            tot += amp
    return 0.5 + 0.5 * np.tanh(1.5 * acc / np.sqrt(tot))


def albedo(points, obj_index, objects):
    """Linear-RGB albedo at world points. obj_index: per-point object id."""
    out = np.zeros((len(points), 3))
    for k, o in enumerate(objects):
        sel = obj_index == k
        if not sel.any():
            continue
        x = points[sel]
        n = _noise(x, seed=1000 + k, scale=o.scale * 2)
        if o.pattern == "checker":
            c = (np.floor(x / o.scale).sum(1) % 2).astype(float)
            p = 0.65 * c + 0.35 * n
        elif o.pattern == "stripes":
            s = 0.5 + 0.5 * np.sin(2 * np.pi * (x[:, 0] + 0.7 * x[:, 1] + 0.4 * x[:, 2]) / o.scale)
            p = 0.6 * (s > 0.5) + 0.4 * n
        else:
            p = n
        if o.is_ground:  # fade texture far away (less aliasing, fewer wasted Gaussians)
            r = np.linalg.norm(x[:, :2], axis=1)
            p = 0.5 + (p - 0.5) * np.exp(-np.maximum(0.0, r - 5.0) / 3.0)
        lo = 0.45
        out[sel] = np.asarray(o.color)[None] * (lo + (1 - lo) * p[:, None])
    return np.clip(out, 0.0, 0.95)


def merge(objects):
    """Concatenate meshes; return (mesh, face_obj_index)."""
    meshes = [o.mesh for o in objects]
    face_obj = np.concatenate([np.full(len(m.faces), k) for k, m in enumerate(meshes)])
    mesh = trimesh.util.concatenate(meshes)
    return mesh, face_obj
