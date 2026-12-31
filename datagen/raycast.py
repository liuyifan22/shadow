"""Exact ray-casting renderer (trimesh + embree).

Per pixel, with ss x ss supersampling:
  linear RGB = albedo * (ambient + E(x) * max(0, n.l) * V)  (+ background colour on misses)
  I_on  = max(0, n_geo.l) * V    (direct light only, shadows on; white material, geometric normal)
  I_off = max(0, n_geo.l)        (direct light only, shadows off; white material)
  S = 1 - sum_rgb(I_on) / sum_rgb(I_off), S = 1 where I_off ~ 0 (attached shadow)
V is an exact shadow-ray test against the same mesh. E(x) is constant for a directional
light and r^-2 (normalised) for a point light; it cancels in S. A non-zero sun radius gives
soft shadows for directional lights. Depth and mask come from the centre sub-sample (ss
must be odd), so depth is never blended across silhouettes.

The surface appearance is supplied by a *shader* object with
  albedo(locs, itri, bary) -> [N,3] linear RGB
and per-face-corner shading normals `cnormals` [F,3,3].
"""
import numpy as np
import trimesh

_STATE = {}


# ---------------------------------------------------------------- shaders
class ProceduralShader:
    """Procedural 3D textures of datagen/scenes.py objects."""

    def __init__(self, face_obj, objects):
        self.face_obj, self.objects = face_obj, objects

    def albedo(self, locs, itri, bary):
        from datagen.scenes import albedo
        return albedo(locs, self.face_obj[itri], self.objects)


class TexturedShader:
    """UV-textured meshes (e.g. glb assets).

    uv: [V,2] per-vertex UVs (zeros where a mesh has none)
    face_mat: [F] material index per face
    materials: list of dicts {"image": uint8 [h,w,3] sRGB or None, "factor": [3] linear}
    """

    def __init__(self, faces, uv, face_mat, materials):
        self.faces, self.uv, self.face_mat, self.materials = faces, uv, face_mat, materials

    def albedo(self, locs, itri, bary):
        out = np.zeros((len(itri), 3))
        mats = self.face_mat[itri]
        for m in np.unique(mats):
            sel = mats == m
            mat = self.materials[m]
            col = np.repeat(np.asarray(mat["factor"], float)[None], sel.sum(), 0)
            img = mat["image"]
            if img is not None:
                uv = np.einsum("nk,nkj->nj", bary[sel], self.uv[self.faces[itri[sel]]])
                col = col * (_bilinear(img, uv) / 255.0) ** 2.2  # sRGB uint8 texture -> linear
            out[sel] = col
        return np.clip(out, 0.0, 0.95)


def _bilinear(img, uv):
    """Sample img [h,w,3] at uv (repeat wrap, glTF convention: v down from top)."""
    h, w = img.shape[:2]
    x = (uv[:, 0] % 1.0) * w - 0.5
    y = (uv[:, 1] % 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0m, x1m, y0m, y1m = x0 % w, (x0 + 1) % w, y0 % h, (y0 + 1) % h
    return ((1 - fx) * (1 - fy) * img[y0m, x0m] + fx * (1 - fy) * img[y0m, x1m]
            + (1 - fx) * fy * img[y1m, x0m] + fx * fy * img[y1m, x1m])


# ---------------------------------------------------------------- normals
def crease_normals(mesh, smooth_faces, crease_deg=30.0):
    """Per-face-corner shading normals [F,3,3].

    Faces in `smooth_faces` (bool [F]) average the area-weighted normals of incident
    faces within `crease_deg` (cylinder rims / cone apex stay sharp); others use the
    face normal.
    """
    fn = mesh.face_normals
    out = np.repeat(fn[:, None, :], 3, 1).copy()
    fids = np.nonzero(smooth_faces)[0]
    if len(fids) == 0:
        return out
    area = mesh.area_faces
    cos_t = np.cos(np.deg2rad(crease_deg))
    vf = mesh.vertex_faces  # [V, maxdeg], -1 padded
    for chunk in np.array_split(fids, max(1, len(fids) // 20000)):
        G = vf[mesh.faces[chunk]]                                  # [f,3,deg]
        valid = G >= 0
        Gc = np.where(valid, G, 0)
        ng = fn[Gc]                                                # [f,3,deg,3]
        w = valid & (np.einsum("fcdj,fj->fcd", ng, fn[chunk]) > cos_t)
        acc = np.einsum("fcd,fcdj->fcj", w * area[Gc], ng)
        out[chunk] = acc / np.maximum(np.linalg.norm(acc, axis=-1, keepdims=True), 1e-12)
    return out


def procedural_setup(mesh, face_obj, objects):
    smooth = np.array([objects[k].smooth for k in face_obj])
    return ProceduralShader(face_obj, objects), crease_normals(mesh, smooth)


# ---------------------------------------------------------------- worker state
def init_worker(mesh, shader, cnormals):
    _STATE.update(mesh=mesh, shader=shader, cnormals=cnormals, isect=None)


def _isect():
    if _STATE["isect"] is None:
        _STATE["isect"] = trimesh.ray.ray_pyembree.RayMeshIntersector(_STATE["mesh"])
    return _STATE["isect"]


def _cap_dirs(l, radius_rad, n, rng):
    """n unit vectors uniformly on the spherical cap of angular radius around l."""
    if radius_rad <= 0:
        return np.repeat(l[None], n, 0)
    cos_max = np.cos(radius_rad)
    k = int(np.ceil(np.sqrt(n)))
    g = (np.stack(np.meshgrid(np.arange(k), np.arange(k)), -1).reshape(-1, 2) + rng.uniform(size=(k * k, 2))) / k
    g = g[rng.permutation(k * k)[:n]]
    cos_t = 1 - g[:, 0] * (1 - cos_max)
    sin_t = np.sqrt(1 - cos_t ** 2)
    phi = 2 * np.pi * g[:, 1]
    a = np.array([1.0, 0, 0]) if abs(l[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(l, a); t1 /= np.linalg.norm(t1)
    t2 = np.cross(l, t1)
    return (cos_t[:, None] * l + sin_t[:, None] * (np.cos(phi)[:, None] * t1 + np.sin(phi)[:, None] * t2))


def light_visibility(isect, locs, ng, light, sun_radius_deg=0.0, rng=None, eps=1e-3):
    """Exact visibility of the light from surface points.

    Returns (ldirs [N,3] unit toward light, ldist [N] or None, V [N] in {0,1}, geo_ok [N]).
    geo_ok: the geometric normal (camera-facing) faces the light.
    """
    if light["type"] == "directional":
        l0 = np.asarray(light["direction"], float)
        ldirs = _cap_dirs(l0, np.deg2rad(sun_radius_deg), len(locs), rng or np.random.default_rng(0))
        ldist = None
    else:
        lv = np.asarray(light["position"], float)[None] - locs
        ldist = np.linalg.norm(lv, axis=1)
        ldirs = lv / np.maximum(ldist, 1e-9)[:, None]
    geo_ok = np.sum(ng * ldirs, 1) > 0
    V = np.zeros(len(locs))
    idx = np.nonzero(geo_ok)[0]
    if len(idx):
        org = locs[idx] + eps * ng[idx]
        if ldist is None:
            blocked = isect.intersects_any(org, ldirs[idx])
        else:
            bl, bray, _ = isect.intersects_location(org, ldirs[idx], multiple_hits=False)
            blocked = np.zeros(len(idx), bool)
            dist_hit = np.linalg.norm(bl - org[bray], axis=1)
            blocked[bray] = dist_hit < ldist[idx][bray] - eps
        V[idx] = (~blocked).astype(float)
    return ldirs, ldist, V, geo_ok


def render_view(c2w, K, light, ss=3, ambient=0.3, intensity=1.0, sky=(0.0, 0.0, 0.0),
                sun_radius_deg=0.0, point_ref_dist=2.5, seed=0):
    assert ss % 2 == 1
    mesh, shader, cn = _STATE["mesh"], _STATE["shader"], _STATE["cnormals"]
    isect = _isect()
    rng = np.random.default_rng(seed)
    W, H = K["w"], K["h"]
    offs = (np.arange(ss) + 0.5) / ss
    py, px, oy, ox = np.meshgrid(np.arange(H), np.arange(W), offs, offs, indexing="ij")  # [H,W,ss,ss]
    x = (px + ox - K["cx"]) / K["fx"]
    y = (py + oy - K["cy"]) / K["fy"]
    d_cam = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
    d_norm = np.linalg.norm(d_cam, axis=1)
    R, o = c2w[:3, :3], c2w[:3, 3]
    dirs = (d_cam / d_norm[:, None]) @ R.T
    N = len(dirs)
    origins = np.repeat(o[None], N, 0)

    locs, iray, itri = isect.intersects_location(origins, dirs, multiple_hits=False)
    hit = np.zeros(N, bool); hit[iray] = True
    t = np.zeros(N); t[iray] = np.linalg.norm(locs - o[None], axis=1)

    # geometric normal facing the camera; shading normal interpolated, same side
    ng = mesh.face_normals[itri].copy()
    flip = np.sum(ng * dirs[iray], 1) > 0
    ng[flip] *= -1
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[itri], locs)
    ns = np.einsum("mk,mkj->mj", bary, cn[itri])
    ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-12)
    ns *= np.sign(np.sum(ns * ng, 1) + 1e-12)[:, None]

    alb = shader.albedo(locs, itri, bary)

    ldirs, ldist, V, _ = light_visibility(isect, locs, ng, light, sun_radius_deg, rng)
    if light["type"] == "directional" and sun_radius_deg > 0:
        pass  # per-subsample jitter already applied
    # S uses the *geometric* normal: the trainer only sees geometry, so "faces away from the
    # light" (attached shadow) must be a geometric property. Asset shading normals can tilt far
    # from the surface (smooth-shaded boxes); RGB uses them only where they are within ~45 deg.
    cos_g = np.clip(np.sum(ng * ldirs, 1), 0.0, None)
    good_ns = np.sum(ns * ng, 1) > 0.7
    cos_rgb = np.where(good_ns, np.clip(np.sum(ns * ldirs, 1), 0.0, None), cos_g)
    # point light: inverse-square falloff normalised at point_ref_dist, capped (avoids a blown-out
    # ceiling next to the lamp). Only affects RGB; S is a ratio and does not depend on E.
    E = intensity if ldist is None else np.minimum(intensity * point_ref_dist ** 2 / np.maximum(ldist, 0.1) ** 2, 2.0)

    rgb = np.repeat(np.asarray(sky, float)[None], N, 0)
    rgb[iray] = alb * (ambient + E * cos_rgb * V)[:, None]
    i_on = np.zeros(N); i_off = np.zeros(N)
    i_on[iray] = cos_g * V          # white material: S is geometric, defined on black surfaces too
    i_off[iray] = cos_g

    S4 = lambda a: a.reshape(H, W, ss * ss, *a.shape[1:])
    rgb_px = S4(rgb).mean(2)
    i_on_px, i_off_px = S4(i_on).mean(2), S4(i_off).mean(2)
    c = (ss * ss) // 2  # centre sub-sample
    mask = S4(hit)[:, :, c]
    z = (S4(t) / S4(d_norm))[:, :, c]
    depth = np.where(mask, z, 0.0).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(i_off_px > 1e-6, 1.0 - i_on_px / i_off_px, 1.0)
    S = np.clip(S, 0.0, 1.0)
    S[~mask] = 0.0

    srgb = np.clip(rgb_px, 0, 1) ** (1 / 2.2)
    return dict(rgb=(srgb * 255 + 0.5).astype(np.uint8), shadow=S, depth=depth, mask=mask)
