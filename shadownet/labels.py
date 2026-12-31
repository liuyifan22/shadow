"""Exact per-pixel labels by ray casting (embree) on the same mesh SAPIEN renders.

Per view: depth (z), camera-frame geometric normal, mask, instance id, albedo, and for every
light a grey *geometric* shadow map

    S_k(u) = 1 - sum_s w_s V_s / sum_s w_s,   w_s = max(0, n_g . l_s) * emit_s / r_s^2

  point light:  one sample at the light centre (emit = 1); hard shadow
  area light:   stratified samples on the rectangle, emit = max(0, n_e . -l_s) (one-sided)
  directional:  samples in a cone of the sun's angular radius, r = 1

S = 1 where sum_s w_s ~ 0 (attached shadow / behind an area light). White material and the
geometric normal, as in datagen (S is purely geometric). Pixel centres at (u+0.5, v+0.5).
Pixels on depth/shadow discontinuities are re-traced with 3x3 sub-samples (grey edges).
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh

EPS = 1e-3


class Tracer:
    def __init__(self, mesh, face_tag=None, shader=None, n_threads=8):
        self.mesh = mesh
        self.pool = ThreadPoolExecutor(n_threads) if n_threads > 1 else None
        self.n_threads = n_threads
        self.V = np.asarray(mesh.vertices, np.float64)
        self.F = np.asarray(mesh.faces, np.int64)
        self.fn = np.asarray(mesh.face_normals, np.float64)
        self.face_tag = face_tag
        self.shader = shader
        self.sc = rtcs.EmbreeScene()
        TriangleMesh(self.sc, self.V.astype(np.float32), self.F.astype(np.int32))

    # ---------------------------------------------------------------- rays
    def _chunks(self, n):
        k = self.n_threads * 4 if (self.pool is not None and n > 100_000) else 1
        return np.array_split(np.arange(n), k)

    def intersect(self, org, d):
        org = org.astype(np.float32); d = d.astype(np.float32)

        def run(ix):
            r = self.sc.run(org[ix], d[ix], output=1)
            return r["primID"], r["tfar"], r["u"], r["v"]
        ch = self._chunks(len(org))
        res = list(self.pool.map(run, ch)) if len(ch) > 1 else [run(ch[0])]
        cat = lambda i, t: np.concatenate([r[i] for r in res]).astype(t)
        return cat(0, np.int64), cat(1, np.float64), cat(2, np.float64), cat(3, np.float64)

    def occluded(self, org, d, tfar=None):
        if len(org) == 0:
            return np.zeros(0, bool)
        org = org.astype(np.float32); d = d.astype(np.float32)
        dists = None if tfar is None else np.maximum(tfar, 0).astype(np.float32)

        def run(ix):
            return self.sc.run(org[ix], d[ix], dists=None if dists is None else dists[ix], query="OCCLUDED") >= 0
        ch = self._chunks(len(org))
        return np.concatenate(list(self.pool.map(run, ch))) if len(ch) > 1 else run(ch[0])

    # ------------------------------------------------------------- primary
    def primary(self, c2w, K, offsets=None, pix=None):
        """Rays through pixel (u+ox, v+oy). Returns dict for the hit rays."""
        W, H = K["w"], K["h"]
        if pix is None:
            vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            pix = np.stack([uu.ravel(), vv.ravel()], 1)
        if offsets is None:
            offsets = np.array([[0.5, 0.5]])
        u = (pix[:, None, 0] + offsets[None, :, 0]).reshape(-1)
        v = (pix[:, None, 1] + offsets[None, :, 1]).reshape(-1)
        dc = np.stack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones_like(u)], 1)
        dn = np.linalg.norm(dc, axis=1)
        R, o = np.asarray(c2w)[:3, :3], np.asarray(c2w)[:3, 3]
        d = (dc / dn[:, None]) @ R.T
        org = np.repeat(o[None], len(d), 0)
        prim, t, bu, bv = self.intersect(org, d)
        hit = prim >= 0
        x = org + t[:, None] * d
        ng = np.zeros_like(d)
        ng[hit] = self.fn[prim[hit]]
        flip = np.sum(ng * d, 1) > 0
        ng[flip] *= -1  # camera-facing geometric normal
        return dict(hit=hit, prim=prim, t=t, z=t / dn, x=x, ng=ng, d=d, bary=(bu, bv), R=R)

    # -------------------------------------------------------------- lights
    def light_terms(self, x, ng, light, rng, n_area=16):
        """Return (i_on, i_off) per point for one light (white material)."""
        N = len(x)
        if light["type"] == "point":
            lv = np.asarray(light["position"])[None] - x
            r = np.linalg.norm(lv, axis=1)
            l = lv / np.maximum(r, 1e-9)[:, None]
            cos = np.clip(np.sum(ng * l, 1), 0, None)
            idx = np.nonzero(cos > 0)[0]
            vis = np.zeros(N)
            if len(idx):
                vis[idx] = ~self.occluded(x[idx] + EPS * ng[idx], l[idx], r[idx] - 2 * EPS)
            w = cos / np.maximum(r, 1e-3) ** 2
            return w * vis, w
        if light["type"] == "area":
            c = np.asarray(light["position"]); a = np.asarray(light["axis_u"]); b = np.asarray(light["axis_v"])
            ne = np.asarray(light["normal"])
            k = int(np.ceil(np.sqrt(n_area)))
            g = (np.stack(np.meshgrid(np.arange(k), np.arange(k)), -1).reshape(-1, 2) + 0.5) / k  # stratified grid
            on, off = np.zeros(N), np.zeros(N)
            shift = rng.uniform(size=(N, 2))  # per-pixel Cranley-Patterson rotation: no banding
            for s in range(k * k):
                gs = (g[s][None] + shift) % 1.0
                p = c[None] + (2 * gs[:, :1] - 1) * a[None] + (2 * gs[:, 1:] - 1) * b[None]
                lv = p - x
                r = np.linalg.norm(lv, axis=1)
                l = lv / np.maximum(r, 1e-9)[:, None]
                w = np.clip(np.sum(ng * l, 1), 0, None) * np.clip(-(l @ ne), 0, None) / np.maximum(r, 1e-3) ** 2
                idx = np.nonzero(w > 0)[0]
                vis = np.zeros(N)
                if len(idx):
                    vis[idx] = ~self.occluded(x[idx] + EPS * ng[idx], l[idx], r[idx] - 2 * EPS)
                on += w * vis; off += w
            return on, off
        if light["type"] == "directional":
            l0 = np.asarray(light["direction"], float); l0 /= np.linalg.norm(l0)
            rad = np.deg2rad(light.get("angular_radius_deg", 0.0))
            ns = 1 if rad <= 0 else n_area
            on, off = np.zeros(N), np.zeros(N)
            for s in range(ns):
                l = np.repeat(l0[None], N, 0) if ns == 1 else _cone(l0, rad, N, rng)
                w = np.clip(np.sum(ng * l, 1), 0, None)
                idx = np.nonzero(w > 0)[0]
                vis = np.zeros(N)
                if len(idx):
                    vis[idx] = ~self.occluded(x[idx] + EPS * ng[idx], l[idx])
                on += w * vis; off += w
            return on, off
        raise ValueError(light["type"])

    # ---------------------------------------------------------------- view
    def view(self, c2w, K):
        """Light-independent per-pixel labels for one camera (cached across lighting setups)."""
        W, H = K["w"], K["h"]
        P = self.primary(c2w, K)
        hit = P["hit"]
        depth = np.where(hit, P["z"], 0.0).reshape(H, W)
        normal_cam = (P["ng"] @ P["R"]).reshape(H, W, 3)  # world -> camera: n_c = R^T n_w
        normal_cam[~hit.reshape(H, W)] = 0
        inst = np.full(H * W, -1, np.int64)
        if self.face_tag is not None:
            inst[hit] = self.face_tag[P["prim"][hit]]
        alb = np.zeros((H * W, 3))
        if self.shader is not None and hit.any():
            pr = P["prim"][hit]
            bu, bv = P["bary"][0][hit], P["bary"][1][hit]
            alb[hit] = self.shader.albedo(P["x"][hit], pr, np.stack([1 - bu - bv, bu, bv], 1))
        return dict(P=P, c2w=np.asarray(c2w, float), K=K, depth=depth.astype(np.float32), mask=hit.reshape(H, W),
                    normal=normal_cam.astype(np.float32), instance=inst.reshape(H, W),
                    albedo=alb.reshape(H, W, 3).astype(np.float32))

    def shadows(self, V, lights, seed=0, edge_ss=3):
        """Grey geometric shadow map per light [n, H, W] with 3x3 re-tracing of edge pixels."""
        rng = np.random.default_rng(seed)
        P, K = V["P"], V["K"]
        W, H = K["w"], K["h"]
        hit = P["hit"]
        nl = len(lights)
        S = np.zeros((nl, H * W))
        hard = np.array([L["type"] == "point" or (L["type"] == "directional" and not L.get("angular_radius_deg")) for L in lights])
        hidx = np.nonzero(hit)[0]
        for li, L in enumerate(lights):
            on, off = np.zeros(H * W), np.zeros(H * W)
            if len(hidx):
                soft = not hard[li]
                a, b = self.light_terms(P["x"][hidx], P["ng"][hidx], L, rng, n_area=4 if soft else 16)
                on[hidx], off[hidx] = a, b
                if soft:  # adaptive: 16 samples where 4 gave a partial result (+2 px margin)
                    s4 = _ratio(on, off).reshape(H, W)
                    unc = (s4 > 0.01) & (s4 < 0.99)
                    unc = ndimage.binary_dilation(unc, iterations=2) & V["mask"]
                    ui = np.nonzero(unc.ravel())[0]
                    if len(ui):
                        a, b = self.light_terms(P["x"][ui], P["ng"][ui], L, rng, n_area=16)
                        on[ui], off[ui] = a, b
            S[li] = _ratio(on, off)
        S[:, ~hit] = 0.0
        edge = _edges(V["depth"], S.reshape(nl, H, W)[hard], V["mask"])
        n_edge = int(edge.sum())
        if edge_ss > 1 and n_edge:
            pix = np.stack(np.nonzero(edge)[::-1], 1)  # (u, v)
            o = (np.arange(edge_ss) + 0.5) / edge_ss
            offs = np.stack(np.meshgrid(o, o), -1).reshape(-1, 2)
            Q = self.primary(V["c2w"], K, offsets=offs, pix=pix)
            m = len(offs)
            qh = Q["hit"]
            flat = pix[:, 1] * W + pix[:, 0]
            for li, L in enumerate(lights):
                on, off = np.zeros(len(qh)), np.zeros(len(qh))
                if qh.any():
                    a, b = self.light_terms(Q["x"][qh], Q["ng"][qh], L, rng, n_area=4)
                    on[qh], off[qh] = a, b
                s_sub = _ratio(on, off).reshape(-1, m)
                hm = qh.reshape(-1, m)
                cnt = hm.sum(1)
                val = np.where(cnt > 0, (s_sub * hm).sum(1) / np.maximum(cnt, 1), 0.0)
                S[li, flat] = np.where(hit[flat], val, 0.0)
        return np.clip(S, 0, 1).reshape(nl, H, W).astype(np.float32), n_edge


def _ratio(on, off):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(off > 1e-12, 1.0 - on / off, 1.0)


def _edges(depth, S, hit):
    """Pixels whose 4-neighbourhood has a depth jump (>3% or hit/miss change) or any shadow change."""
    e = np.zeros_like(hit)
    for ax in (0, 1):
        for sh in (1, -1):
            dn = np.roll(depth, sh, ax); hn = np.roll(hit, sh, ax)
            jump = (hn != hit) | (np.abs(dn - depth) > 0.03 * np.maximum(depth, 1e-3))
            sj = (np.abs(np.roll(S, sh, ax + 1) - S) > 0.25).any(0) if len(S) else False
            e |= jump | sj
    e[0, :] = e[-1, :] = e[:, 0] = e[:, -1] = False
    return e


def _cone(l0, rad, n, rng):
    cos_max = np.cos(rad)
    cos_t = 1 - rng.uniform(size=n) * (1 - cos_max)
    sin_t = np.sqrt(1 - cos_t ** 2)
    phi = 2 * np.pi * rng.uniform(size=n)
    a = np.array([1.0, 0, 0]) if abs(l0[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(l0, a); t1 /= np.linalg.norm(t1)
    t2 = np.cross(l0, t1)
    return cos_t[:, None] * l0 + sin_t[:, None] * (np.cos(phi)[:, None] * t1 + np.sin(phi)[:, None] * t2)
