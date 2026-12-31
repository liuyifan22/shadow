"""Shadow transmittance through existing Gaussian opacities ("opacity shadow maps").

T(x) = prod_k (1 - alpha_k G_k(x)) over Gaussians between surface point x and the light.

Render K+1 accumulated-alpha maps from the light, slice k containing only the Gaussians whose *slice distance*
is < d_k, then interpolate T at (face, u', d(x) - bias) from the stack. `render_occupancy_stack` does this with
stock gsplat (one render per slice); shadowgs/occ_fused.py computes the same stack in one CUDA pass.

- Directional light: one orthographic face; slice distance = depth along the light direction.
- Point light (inside or outside the scene): cube map with 6 perspective 90-degree faces;
  slice distance = radial distance to the light. Radial slicing makes one opacity mask valid
  for all faces, so each slice is a single batched render over the faces needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.utils.checkpoint
import torch.nn.functional as F
from gsplat import rasterization

# Tile size for light-view renders. Binning only (result is identical); the light sees nearby
# Gaussians (ceiling, lamp surroundings) as huge, and 16-px tiles make their intersection lists
# dominate memory.
LIGHT_TILE = 16

CUBE_DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def look_at_w2c(eye: torch.Tensor, forward: torch.Tensor) -> torch.Tensor:
    """OpenCV-convention world-to-camera matrix (x right, y down, z = forward)."""
    z = F.normalize(forward, dim=-1)
    up = torch.tensor([0.0, 0.0, 1.0], device=eye.device, dtype=eye.dtype)
    if torch.abs(torch.dot(z.detach(), up)) > 0.99:
        up = torch.tensor([0.0, 1.0, 0.0], device=eye.device, dtype=eye.dtype)
    x = F.normalize(torch.cross(z, up, dim=-1), dim=-1)
    y = torch.cross(z, x, dim=-1)
    R = torch.stack([x, y, z], dim=0)  # rows = camera axes in world
    w2c = torch.eye(4, device=eye.device, dtype=eye.dtype)
    w2c = torch.cat([torch.cat([R, (-R @ eye)[:, None]], 1), w2c[3:]], 0)
    return w2c


@dataclass
class LightCamera:
    viewmats: torch.Tensor  # [F,4,4] w2c per face
    Ks: torch.Tensor  # [F,3,3]
    camera_model: str  # "ortho" | "pinhole"
    res: int
    slices: torch.Tensor  # [K+1] increasing slice distances
    mode: str  # "z" (directional) | "radial" (point)
    pos: torch.Tensor | None  # light position for radial mode
    near: float = 0.0  # radial mode: Gaussians closer than this to the light cast no shadow (lamp fixture)

    @property
    def n_faces(self) -> int:
        return self.viewmats.shape[0]

    def slice_dist(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "z":
            return x @ self.viewmats[0, 2, :3] + self.viewmats[0, 2, 3]
        return torch.linalg.norm(x - self.pos, dim=-1)

    def face_of(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_faces == 1:
            return torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        d = x - self.pos
        ax = d.abs().argmax(-1)
        neg = torch.gather(d, 1, ax[:, None])[:, 0] < 0
        return ax * 2 + neg.long()

    def project(self, x: torch.Tensor, face: int):
        """World points -> pixel (u, v) in the given face."""
        vm, K = self.viewmats[face], self.Ks[face]
        p = x @ vm[:3, :3].T + vm[:3, 3]
        if self.camera_model == "ortho":
            return K[0, 0] * p[:, 0] + K[0, 2], K[1, 1] * p[:, 1] + K[1, 2]
        z = p[:, 2].clamp(min=1e-6)
        return K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2]


def make_light_camera(
    light: dict,
    scene_bbox: torch.Tensor,  # [2,3] region whose surface points we query
    extra_points: torch.Tensor | None,  # [P,3] e.g. camera centres; extends the range toward the light
    res: int = 512,
    n_slices: int = 32,
    margin: float = 0.05,
    near: float = 0.0,
) -> LightCamera:
    device = scene_bbox.device
    lo, hi = scene_bbox[0], scene_bbox[1]
    center = 0.5 * (lo + hi)
    corners = torch.stack(
        [torch.stack([a, b, c]) for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
    )
    allp = corners if extra_points is None else torch.cat([corners, extra_points], 0)
    diag = float(torch.linalg.norm(allp - center, dim=-1).max()) * 2

    if light["type"] == "directional":
        d = F.normalize(torch.as_tensor(light["direction"], dtype=torch.float32, device=device), dim=0)
        eye = center + d * (diag * 2.0 + 1.0)
        w2c = look_at_w2c(eye, -d)
        pc = corners @ w2c[:3, :3].T.detach() + w2c[:3, 3].detach()
        xmin, xmax = pc[:, 0].min(), pc[:, 0].max()
        ymin, ymax = pc[:, 1].min(), pc[:, 1].max()
        ext = torch.maximum(xmax - xmin, ymax - ymin) * (1 + 2 * margin)
        f = res / ext
        cx = res / 2 - f * 0.5 * (xmin + xmax)
        cy = res / 2 - f * 0.5 * (ymin + ymax)
        K = torch.stack([torch.stack([f, f * 0, cx]), torch.stack([f * 0, f, cy]),
                         torch.tensor([0.0, 0.0, 1.0], device=device)])
        # Slices span only the region of interest: Gaussians nearer the light (e.g. near-camera
        # floaters) have d < d_near and are therefore included in every slice.
        pd = corners @ w2c[2, :3].detach() + w2c[2, 3].detach()
        span = float(pd.max() - pd.min())
        d_near = float(pd.min()) - margin * span
        d_far = float(pd.max()) + margin * span
        slices = torch.linspace(d_near, d_far, n_slices + 1, device=device)
        return LightCamera(w2c[None], K[None], "ortho", res, slices, "z", None)

    if light["type"] == "point":
        pos = torch.as_tensor(light["position"], dtype=torch.float32, device=device)
        vms = torch.stack([look_at_w2c(pos, torch.tensor(dv, dtype=torch.float32, device=device)) for dv in CUBE_DIRS])
        f = res / 2 / (1 + margin)  # slightly wider than 90 degrees so faces overlap at seams
        K = torch.tensor([[f, 0, res / 2], [0, f, res / 2], [0, 0, 1]], dtype=torch.float32, device=device)
        r_far = float(torch.linalg.norm(corners - pos.detach(), dim=-1).max()) * (1 + margin)
        p = pos.detach()
        inside = bool(((p >= lo) & (p <= hi)).all())
        r_near = 0.0 if inside else float(torch.linalg.norm(torch.maximum(torch.minimum(p, hi), lo) - p)) * (1 - margin)
        slices = torch.linspace(r_near, r_far, n_slices + 1, device=device)
        return LightCamera(vms, K[None].expand(6, 3, 3).contiguous(), "pinhole", res, slices, "radial", pos, near)

    raise ValueError(light["type"])


def render_occupancy_stack(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,  # [N] in (0,1)
    lc: LightCamera,
    faces: list[int] | None = None,
    checkpoint_above: int = 1_200_000,
    reentrant: bool = True,
) -> torch.Tensor:
    """O[f,k,h,w] = 1 - T(slice distance d_k) per rendered face, shape [len(faces), K+1, res, res].

    Above `checkpoint_above` Gaussians each slice render is checkpointed (identical result,
    ~35% less peak memory, ~1.9x slower shadow step; below it, the original masked render).
    reentrant=True (default) frees each slice's recomputed rasterizer buffers right after its backward; the
    non-reentrant variant keeps them in reference cycles until Python's cycle collector runs. Same values and
    gradients."""
    faces = list(range(lc.n_faces)) if faces is None else faces
    dist = lc.slice_dist(means).detach()
    if lc.near > 0:  # excluded Gaussians are placed beyond every slice, i.e. never drawn
        dist = torch.where(dist < lc.near, torch.full_like(dist, float("inf")), dist)
    vms, Ks = lc.viewmats[faces], lc.Ks[faces]
    occ = []
    for dk in lc.slices:
        dk = float(dk)
        if not bool((dist < dk).any()):
            occ.append(torch.zeros(len(faces), lc.res, lc.res, device=means.device))
            continue
        # Checkpointed so that only the [F,res,res] alpha image is kept per slice; the
        # rasterizer's per-Gaussian buffers are recomputed in backward. Only Gaussians inside
        # the slice are drawn (the rest have zero opacity in it), which is exact.
        a = (means, quats, scales, opacities, dist, dk, vms, Ks, lc.res, lc.camera_model)
        if means.shape[0] > checkpoint_above:
            occ.append(torch.utils.checkpoint.checkpoint(_slice_alpha, *a, use_reentrant=reentrant))
        else:
            occ.append(_slice_alpha_masked(*a))
    return torch.stack(occ, 1)


def _slice_alpha_masked(means, quats, scales, opacities, dist, dk, vms, Ks, res, camera_model):
    # all Gaussians, opacity zeroed outside the slice
    _, alphas, _ = rasterization(
        means=means, quats=quats, scales=scales, opacities=opacities * (dist < dk).float(),
        colors=torch.zeros(means.shape[0], 1, device=means.device), viewmats=vms, Ks=Ks,
        width=res, height=res, near_plane=1e-3, far_plane=1e10, camera_model=camera_model,
        render_mode="RGB", packed=False, tile_size=LIGHT_TILE,
    )
    return alphas[..., 0]


def _slice_alpha(means, quats, scales, opacities, dist, dk, vms, Ks, res, camera_model):
    idx = torch.nonzero(dist < dk, as_tuple=True)[0]
    _, alphas, _ = rasterization(
        means=means[idx],
        quats=quats[idx],
        scales=scales[idx],
        opacities=opacities[idx],
        colors=torch.zeros(idx.shape[0], 1, device=means.device),
        viewmats=vms,
        Ks=Ks,
        width=res,
        height=res,
        near_plane=1e-3,
        far_plane=1e10,
        camera_model=camera_model,
        render_mode="RGB",
        packed=False,
        tile_size=LIGHT_TILE,
    )
    return alphas[..., 0]


def faces_needed(lc: LightCamera, x: torch.Tensor) -> list[int]:
    return torch.unique(lc.face_of(x)).tolist()


def query_shadow(
    occ: torch.Tensor,  # [len(faces),K+1,H,W]
    lc: LightCamera,
    x: torch.Tensor,  # [M,3] world surface points (detached by caller)
    bias: float,
    faces: list[int] | None = None,
    depth_interp: str = "floor",
) -> torch.Tensor:
    """Predicted shadow S_hat(x) = 1 - T(x) in [0,1], shape [M].

    depth_interp="floor": use the last slice at or before d(x) - bias. Every Gaussian with centre
    distance < that slice counts, nothing behind it does, so the bias only has to cover the
    surface's own thickness (occluders within one slice spacing of the query are missed).
    depth_interp="linear": interpolate between slices; needs bias > slice spacing.
    """
    faces = list(range(lc.n_faces)) if faces is None else faces
    H, W = occ.shape[-2:]
    d0, d1 = lc.slices[0], lc.slices[-1]
    fx = lc.face_of(x)
    dq = lc.slice_dist(x) - bias
    out = torch.zeros(x.shape[0], device=x.device)
    for i, f in enumerate(faces):
        sel = fx == f
        if not sel.any():
            continue
        u, v = lc.project(x[sel], f)
        gx = (u - 0.5) / (W - 1) * 2 - 1
        gy = (v - 0.5) / (H - 1) * 2 - 1
        t = ((dq[sel] - d0) / (d1 - d0)).clamp(0, 1)
        if depth_interp == "floor":
            nk = occ.shape[1] - 1
            t = torch.floor(t * nk + 1e-4) / nk
        gz = t * 2 - 1
        grid = torch.stack([gx, gy, gz], -1).view(1, 1, 1, -1, 3)
        s = F.grid_sample(occ[i][None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        out = out.index_put((torch.nonzero(sel)[:, 0],), s.view(-1))
    return out.clamp(0, 1)


def shadow_losses(s_hat: torch.Tensor, s_gt: torch.Tensor):
    """One-sided (penalise only extra shadow -> kills ghosts) and two-sided (ablation)."""
    one = torch.relu(s_hat - s_gt).mean()
    two = (s_hat - s_gt).abs().mean()
    return one, two


def slice_spacing(lc: LightCamera) -> float:
    return float(lc.slices[1] - lc.slices[0])
