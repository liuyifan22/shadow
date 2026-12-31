"""Floater metrics (opacity x volume), coverage, image and depth metrics."""
from __future__ import annotations

import math

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from shadowgs.data import View, backproject


def gaussian_volume(scales: torch.Tensor) -> torch.Tensor:
    """1-sigma ellipsoid volume (4/3) pi a b c; scales are activated std devs [N,3]."""
    return (4.0 / 3.0) * math.pi * scales.prod(-1)


def clip_mesh(mesh: trimesh.Trimesh, lo: np.ndarray, hi: np.ndarray, keep_inside: bool = True) -> trimesh.Trimesh:
    for ax in range(3):
        e = np.eye(3)[ax]
        mesh = mesh.slice_plane(lo, e)
        mesh = mesh.slice_plane(hi, -e)
    return mesh


class MeshDistance:
    """Distance to the GT mesh. The ROI (bbox, padded) is sampled densely; the rest of the mesh
    (e.g. a 50 m ground slab) coarsely, so near-object distances are accurate to ~mm."""

    def __init__(self, mesh_path: str, bbox: np.ndarray | None = None, n_roi: int = 3_000_000, n_rest: int = 500_000):
        if mesh_path.endswith(".npy"):  # surface points of a reference reconstruction (real scenes)
            self.tree = cKDTree(np.load(mesh_path).astype(np.float64))
            return
        mesh = trimesh.load(mesh_path, force="mesh")
        if bbox is None:
            pts, _ = trimesh.sample.sample_surface(mesh, n_roi, seed=0)
        else:
            lo, hi = np.asarray(bbox[0]), np.asarray(bbox[1])
            pad = 0.1 * (hi - lo)
            roi = clip_mesh(mesh, lo - pad, hi + pad)
            p1, _ = trimesh.sample.sample_surface(roi, n_roi, seed=0)
            p2, _ = trimesh.sample.sample_surface(mesh, n_rest, seed=1)
            pts = np.concatenate([p1, p2], 0)
        self.tree = cKDTree(np.asarray(pts))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        d, _ = self.tree.query(x.detach().cpu().numpy(), k=1, workers=-1)
        return torch.from_numpy(d).float().to(x.device)


@torch.no_grad()
def free_space_mask(means: torch.Tensor, views: list[View], eps: float, roi: torch.Tensor | None = None,
                    window: int = 5) -> torch.Tensor:
    """True for Gaussians lying in observed free space: in front of the GT surface by > eps in
    at least one view, counting only pixels whose GT surface is in the ROI (or any hit pixel if
    roi is None). Interior Gaussians (behind surfaces in every view) are not counted."""
    free = torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
    for v in views:
        w2c = torch.linalg.inv(v.c2w)
        p = means @ w2c[:3, :3].T + w2c[:3, 3]
        z = p[:, 2]
        u = v.K[0, 0] * p[:, 0] / z.clamp(min=1e-6) + v.K[0, 2]
        vv = v.K[1, 1] * p[:, 1] / z.clamp(min=1e-6) + v.K[1, 2]
        inside = (z > 1e-3) & (u >= 0) & (u < v.w) & (vv >= 0) & (vv < v.h)
        ui = u.clamp(0, v.w - 1).long()
        vi = vv.clamp(0, v.h - 1).long()
        dgt = _min_depth(v, window)[vi, ui]
        if roi is None:
            ok = v.mask[vi, ui]
        else:
            ok = roi_pixel_mask(v, roi)[vi, ui]
        free |= inside & ok & (z < dgt - eps)
    return free


_MIN_DEPTH_CACHE: dict = {}


@torch.no_grad()
def _min_depth(view: View, window: int) -> torch.Tensor:
    """GT depth min-pooled over a window (no-hit pixels = +inf). A Gaussian on a foreground edge
    may project onto a background pixel; comparing against the nearest surface in the window
    stops such edge Gaussians from counting as 'in front of' the background."""
    key = (id(view), window)
    if key not in _MIN_DEPTH_CACHE:
        d = torch.where(view.mask, view.depth, torch.full_like(view.depth, float("inf")))
        if window > 1:
            d = -torch.nn.functional.max_pool2d(-d[None, None], window, stride=1, padding=window // 2)[0, 0]
        _MIN_DEPTH_CACHE[key] = d
    return _MIN_DEPTH_CACHE[key]


_ROI_CACHE: dict = {}


@torch.no_grad()
def roi_pixel_mask(view: View, roi: torch.Tensor, pad: float = 0.05) -> torch.Tensor:
    """[H,W] bool: pixels whose GT surface point lies inside the region of interest (bbox padded
    by `pad` m). Excludes the distant ground slab, sky and windows, which otherwise dominate
    volume-weighted floater mass and metric-scale depth errors."""
    key = (id(view), float(roi.sum()))
    if key not in _ROI_CACHE:
        H, W = view.depth.shape
        ys, xs = torch.nonzero(view.mask, as_tuple=True)
        x = backproject(view, view.depth, torch.stack([xs, ys], 1))
        inside = ((x >= roi[0] - pad) & (x <= roi[1] + pad)).all(-1)
        m = torch.zeros(H, W, dtype=torch.bool, device=view.depth.device)
        m[ys[inside], xs[inside]] = True
        _ROI_CACHE[key] = m
    return _ROI_CACHE[key]


@torch.no_grad()
def floater_stats(means, scales_act, opac_act, mesh_dist: MeshDistance, views, eps_list=(0.01, 0.03, 0.1),
                  roi: torch.Tensor | None = None):
    """Floater statistics. `free` (primary): Gaussians farther than eps from the GT mesh AND lying in
    front of the nearest ROI surface (by > eps, 5 px window) in some view, i.e. ghosts occluding
    the region of interest; this includes near-camera ghosts outside the bbox.
    `mesh`: Gaussians inside the (padded) ROI farther than eps from the GT mesh."""
    mass = opac_act * gaussian_volume(scales_act)
    d = mesh_dist(means)
    if roi is not None:
        pad = 0.05 * (roi[1] - roi[0])
        in_roi = ((means >= roi[0] - pad) & (means <= roi[1] + pad)).all(-1)
    else:
        in_roi = torch.ones_like(d, dtype=torch.bool)
    total_roi = mass[in_roi].sum().item()
    out = {"n_gaussians": int(means.shape[0]), "mass_total": mass.sum().item(), "mass_in_roi": total_roi}
    for eps in eps_list:
        far = (d > eps) & in_roi
        fs = free_space_mask(means, views, eps, roi) & (d > eps)  # occludes an ROI surface AND off the mesh
        out[f"floater_mass_mesh@{eps}"] = mass[far].sum().item()
        out[f"floater_frac_mesh@{eps}"] = mass[far].sum().item() / max(total_roi, 1e-12)
        out[f"floater_count_mesh@{eps}"] = int(far.sum().item())
        out[f"floater_mass_free@{eps}"] = mass[fs].sum().item()
        out[f"floater_frac_free@{eps}"] = mass[fs].sum().item() / max(total_roi, 1e-12)
        out[f"floater_count_free@{eps}"] = int(fs.sum().item())
    return out, d


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = torch.mean((a - b) ** 2).clamp(min=1e-10)
    return (-10 * torch.log10(mse)).item()
