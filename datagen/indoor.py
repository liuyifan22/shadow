"""Indoor camera rigs and ceiling-lamp placement, using ray queries on the scene mesh."""
import numpy as np

from datagen.cameras import look_at


def _sphere_dirs(n=64, seed=0):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


class RoomQuery:
    def __init__(self, isect, room_bbox, object_faces=None):
        self.isect = isect
        self.object_faces = object_faces  # bool [F]: True for non-stage (object) faces
        self.bb = np.asarray(room_bbox, float)
        self.dirs = _sphere_dirs(64)

    def ray_dist(self, origins, dirs):
        origins = np.atleast_2d(origins); dirs = np.atleast_2d(dirs)
        out = np.full(len(origins), np.inf)
        loc, iray, _ = self.isect.intersects_location(origins, dirs, multiple_hits=False)
        out[iray] = np.linalg.norm(loc - origins[iray], axis=1)
        return out

    def hits_object(self, p, d):
        if self.object_faces is None:
            return True
        _, iray, itri = self.isect.intersects_location(np.atleast_2d(p), np.atleast_2d(d), multiple_hits=False)
        return len(itri) > 0 and bool(self.object_faces[itri[0]])

    def free(self, p, clearance=0.4, min_hit_frac=0.95):
        """Point is in open space inside an enclosed room."""
        p = np.asarray(p, float)
        if np.any(p < self.bb[0]) or np.any(p > self.bb[1]):
            return False
        d = self.ray_dist(np.repeat(p[None], len(self.dirs), 0), self.dirs)
        hit = np.isfinite(d)
        return hit.mean() >= min_hit_frac and d[hit].min() > clearance

    def nearest_free(self, p, rng, clearance=0.4, radius=0.6, tries=40):
        if self.free(p, clearance):
            return np.asarray(p, float)
        for _ in range(tries):
            q = np.asarray(p, float) + rng.uniform(-radius, radius, 3) * np.array([1, 1, 0.3])
            if self.free(q, clearance):
                return q
        return None


def _dir(yaw, pitch):
    return np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])


def _pick_view(rq, p, rng, yaw0, yaw_jit, pitch_rng, dist_rng, tries=30, need_object=False):
    """Choose a viewing direction near yaw0 whose centre ray hits at a distance in dist_rng."""
    for k in range(tries):
        jit = yaw_jit * (1 + k / 10)
        yaw = yaw0 + rng.uniform(-jit, jit)
        pitch = np.deg2rad(rng.uniform(*pitch_rng))
        d = _dir(yaw, pitch)
        t = rq.ray_dist(p, d)[0]
        if dist_rng[0] <= t <= dist_rng[1] and (not need_object or rq.hits_object(p, d)):
            return look_at(p, p + d)
    return None


def make_indoor_rig(rq, center, half_xy, n_train=150, n_test=50, n_near=30, seed=0,
                    heights=(1.0, 1.6), loop_frac=0.45, pitch_rng=(-35.0, 5.0), min_out=1.6):
    """Walk-through loop around the room centre plus close-up test views.

    train: points along an ellipse (loop_frac x room half-size) with height oscillating in
    `heights`; viewing direction cycles inward / outward / tangent (+ jitter). test: the
    same loop at phases between train frames with random direction mode. test_near:
    random free points looking at surfaces 0.5-1.2 m away.
    """
    rng = np.random.default_rng(seed)
    cx, cy = center[:2]
    ax, ay = loop_frac * half_xy[0], loop_frac * half_xy[1]

    def loop_frames(n, phase0, modes):
        out = []
        for i in range(n):
            ph = 2 * np.pi * (i + phase0) / n
            h = heights[0] + (heights[1] - heights[0]) * (0.5 + 0.5 * np.sin(3 * ph + 0.7))
            p = np.array([cx + ax * np.cos(ph), cy + ay * np.sin(ph), h])
            p = rq.nearest_free(p, rng)
            if p is None:
                continue
            inward = np.arctan2(cy - p[1], cx - p[0])
            mode = modes(i)
            yaw0 = {"in": inward, "out": inward + np.pi, "tan": inward + np.pi / 2 * rng.choice([-1, 1])}[mode]
            # outward / tangent views need room in front of them, else they stare at a bare wall
            c2w = _pick_view(rq, p, rng, yaw0, np.deg2rad(25), pitch_rng, (1.2 if mode == "in" else min_out, 50.0))
            if c2w is None and mode != "in":
                c2w = _pick_view(rq, p, rng, inward, np.deg2rad(25), pitch_rng, (1.2, 50.0))
            if c2w is not None:
                out.append(c2w)
        return out

    cycle = ["in", "in", "tan", "out"]
    train = loop_frames(int(n_train * 1.15), 0.0, lambda i: cycle[i % 4])[:n_train]
    test = loop_frames(int(n_test * 1.3), 0.5, lambda i: rng.choice(cycle))[:n_test]
    near = []
    bb = rq.bb
    while len(near) < n_near:
        p = np.array([rng.uniform(bb[0, 0] + 0.3, bb[1, 0] - 0.3), rng.uniform(bb[0, 1] + 0.3, bb[1, 1] - 0.3),
                      rng.uniform(*heights)])
        if not rq.free(p, clearance=0.3):
            continue
        c2w = _pick_view(rq, p, rng, rng.uniform(0, 2 * np.pi), np.pi, (-45.0, 0.0), (0.5, 1.2), tries=60, need_object=True)
        if c2w is not None:
            near.append(c2w)
    return [("train", c) for c in train] + [("test", c) for c in test] + [("test_near", c) for c in near]


def place_ceiling_lamp(rq, center, half_xy, below_ceiling=0.3, offset_frac=0.25, seed=0):
    """Point light ~below_ceiling under the ceiling, offset from the room centre, in free space."""
    rng = np.random.default_rng(seed)
    for k in range(200):
        frac = offset_frac if k < 100 else rng.uniform(0, 0.5)
        ang = rng.uniform(0, 2 * np.pi)
        xy = np.asarray(center[:2]) + frac * np.asarray(half_xy) * np.array([np.cos(ang), np.sin(ang)])
        p0 = np.array([xy[0], xy[1], 1.3])
        up = rq.ray_dist(p0, np.array([0, 0, 1.0]))[0]
        if not np.isfinite(up):
            continue
        p = p0 + np.array([0, 0, up - below_ceiling])
        if rq.free(p, clearance=0.15, min_hit_frac=0.9):
            return p, p0[2] + up
    raise RuntimeError("could not place the lamp")
