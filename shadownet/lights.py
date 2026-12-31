"""Random multi-light configurations for a room (1-6 lights) and their SAPIEN counterparts.

Every light is stored with all parameters needed to recompute its shadow / irradiance later
(world frame; camera frame is derived per view from c2w and stored too).
"""
import numpy as np
import sapien
import transforms3d

from shadownet.rooms import in_room

MAX_LIGHTS = 6


def kelvin_to_rgb(T):
    """Approximate linear RGB (max channel 1) of a black body at T Kelvin (Tanner Helland fit)."""
    t = T / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * np.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307)
    c = np.clip(np.array([r, g, b]) / 255.0, 0, 1) ** 2.2
    return c / c.max()


def _frame(normal):
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    a = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(a, n); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v, n


def sample_lights(rq, room, grid, rng, n_lights=None):
    """rq: datagen.indoor.RoomQuery for the room bbox. Returns list of light dicts (world frame)."""
    n = int(rng.integers(1, MAX_LIGHTS + 1)) if n_lights is None else n_lights
    c, h = np.asarray(room["center"]), np.asarray(room["half"])
    shared_T = rng.uniform(2700, 6500)
    same_T = rng.random() < 0.6
    lights = []
    tries = 0
    while len(lights) < n and tries < 400:
        tries += 1
        typ = "point" if rng.random() < 0.5 else "area"
        ceiling = rng.random() < 0.6
        xy = c + rng.uniform(-0.9, 0.9, 2) * h
        if ceiling:
            z = room["ceil_z"] - rng.uniform(0.03, 0.4) - (0.05 if typ == "area" else 0.0)
        else:
            z = room["floor_z"] + rng.uniform(0.6, 2.0)
        p = np.array([xy[0], xy[1], z])
        if not in_room(grid, room["id"], p):
            continue
        clear = 0.12 if typ == "point" else 0.25
        if not rq.free(p, clearance=clear, min_hit_frac=0.9):
            continue
        T = shared_T if same_T else rng.uniform(2700, 6500)
        L = dict(type=typ, position=p.tolist(), temperature_K=float(T), color_rgb=kelvin_to_rgb(T).tolist(),
                 placement="ceiling" if ceiling else "mid")
        if typ == "area":
            if ceiling:
                tilt = np.deg2rad(rng.uniform(0, 15)); az = rng.uniform(0, 2 * np.pi)
                nrm = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
            else:  # facing the room centre, pitched down
                d = np.r_[c - xy, 0.0]; d /= max(np.linalg.norm(d), 1e-6)
                pitch = np.deg2rad(rng.uniform(0, 35))
                nrm = np.cos(pitch) * d + np.array([0, 0, -np.sin(pitch)])
            u, v, nrm = _frame(nrm)
            hw, hh = rng.uniform(0.08, 0.5), rng.uniform(0.08, 0.5)
            L.update(normal=nrm.tolist(), axis_u=(u * hw).tolist(), axis_v=(v * hh).tolist(),
                     half_width=float(hw), half_height=float(hh))
        lights.append(L)
    if not lights:  # no free position found (tiny/cluttered room): caller skips this lighting
        return []
    # relative power: one dominant light, the rest log-uniform in [0.05, 1] of it
    rel = np.exp(rng.uniform(np.log(0.05), 0.0, len(lights)))
    rel[rng.integers(len(lights))] = 1.0 if len(lights) else 1.0
    for L, r in zip(lights, rel):
        L["power_rel"] = float(r)
    return lights


def light_power_watts(L, base=40.0):
    """Radiant power used for SAPIEN (point: intensity = P/4pi; area: radiance = P/(pi*A))."""
    return base * L["power_rel"]


def add_to_sapien(scene, lights, base=40.0):
    """Create SAPIEN lights; returns the components (to remove later) and the colours used."""
    comps, used = [], []
    for L in lights:
        P = light_power_watts(L, base)
        col = np.asarray(L["color_rgb"])
        if L["type"] == "point":
            rgb = col * P / (4 * np.pi)
            comp = scene.add_point_light(L["position"], rgb.tolist(), shadow=True)
        else:
            A = 4 * L["half_width"] * L["half_height"]
            rgb = col * P / (np.pi * A)
            # SAPIEN parallelogram light: emits along its local +x; the rectangle spans local y/z
            u = np.asarray(L["axis_u"]) / L["half_width"]; v = np.asarray(L["axis_v"]) / L["half_height"]
            n = np.asarray(L["normal"])
            Rm = np.stack([n, u, v], 1)
            if np.linalg.det(Rm) < 0:
                Rm[:, 2] *= -1
            pose = sapien.Pose(L["position"], transforms3d.quaternions.mat2quat(Rm))
            comp = scene.add_area_light_for_ray_tracing(pose, rgb.tolist(), L["half_width"], L["half_height"])
        comps.append(comp)
        used.append(rgb.tolist())
    return comps, used


def to_camera(lights, c2w):
    """Light parameters in the OpenCV camera frame of c2w."""
    w2c = np.linalg.inv(np.asarray(c2w, float))
    R, t = w2c[:3, :3], w2c[:3, 3]
    out = []
    for L in lights:
        d = {"type": L["type"], "position": (R @ np.asarray(L["position"]) + t).tolist()}
        for k in ("normal", "axis_u", "axis_v"):
            if k in L:
                d[k] = (R @ np.asarray(L[k])).tolist()
        out.append(d)
    return out
