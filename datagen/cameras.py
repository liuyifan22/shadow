"""Camera rigs. OpenCV convention: x right, y down, z forward; c2w is camera-to-world."""
import numpy as np

GOLDEN = np.pi * (3.0 - np.sqrt(5.0))


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, float)
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = r, d, f, eye
    return c2w


def sph(azim_deg, elev_deg, radius, target):
    a, e = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    return np.asarray(target) + radius * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def ring_band(n, elev_range, azim_range, offset=0.0):
    """Quasi-uniform (Fibonacci) directions on a band of the upper hemisphere."""
    s0, s1 = np.sin(np.deg2rad(elev_range[0])), np.sin(np.deg2rad(elev_range[1]))
    full = (azim_range[1] - azim_range[0]) >= 359.9
    out = []
    for i in range(n):
        s = s0 + (s1 - s0) * (i + 0.5) / n
        elev = np.rad2deg(np.arcsin(s))
        if full:
            az = np.rad2deg((i * GOLDEN + offset) % (2 * np.pi)) - 180.0
        else:
            frac = ((i * GOLDEN + offset) / (2 * np.pi)) % 1.0
            az = azim_range[0] + frac * (azim_range[1] - azim_range[0])
        out.append((az, elev))
    return out


def make_rig(spec, n_train=100, n_test=50, n_near=30, near_frac=0.55, seed=0):
    """Return list of (split, c2w)."""
    rng = np.random.default_rng(seed)
    frames = []
    for az, el in ring_band(n_train, spec.elev_range, spec.azim_range):
        r = spec.radius * rng.uniform(0.95, 1.05)
        frames.append(("train", look_at(sph(az, el, r, spec.target), spec.target)))
    # test: same band, different (shifted) lattice so they sit between train views
    for az, el in ring_band(n_test, spec.elev_range, spec.azim_range, offset=1.234):
        r = spec.radius * rng.uniform(0.95, 1.05)
        frames.append(("test", look_at(sph(az, el, r, spec.target), spec.target)))
    # test_near: closer to the scene, random positions inside the band
    for _ in range(n_near):
        az = rng.uniform(*spec.azim_range)
        el = rng.uniform(*spec.elev_range)
        r = spec.radius * near_frac * rng.uniform(0.9, 1.1)
        tgt = np.asarray(spec.target) + rng.normal(scale=0.1, size=3) * np.array([1, 1, 0.5])
        frames.append(("test_near", look_at(sph(az, el, r, tgt), tgt)))
    return frames


def intrinsics(w=512, h=512, fov_deg=40.0):
    fx = 0.5 * w / np.tan(0.5 * np.deg2rad(fov_deg))
    return dict(fx=float(fx), fy=float(fx), cx=w / 2.0, cy=h / 2.0, w=int(w), h=int(h))


def light_direction(azim_deg, elev_deg):
    """Unit vector from the scene toward the light."""
    a, e = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
