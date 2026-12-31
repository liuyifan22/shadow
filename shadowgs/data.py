"""Loader for the scene format in docs/data_format.md."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import imageio.v2 as imageio
import numpy as np
import torch


@dataclass
class View:
    id: str
    split: str
    c2w: torch.Tensor  # [4,4]
    K: torch.Tensor  # [3,3]
    w: int
    h: int
    image: torch.Tensor  # [H,W,3] float 0..1
    shadow: torch.Tensor  # [H,W] float 0..1
    depth: torch.Tensor  # [H,W] z-depth, 0 = no hit
    mask: torch.Tensor  # [H,W] bool
    conf: torch.Tensor | None = None  # [H,W] 0..1 predictor confidence (predicted-shadow scenes only)


class Scene:
    def __init__(self, root: str, device: str = "cuda", bbox_override: tuple[float, ...] | None = None):
        self.root = root
        with open(os.path.join(root, "scene.json")) as f:
            meta = json.load(f)
        bbox = meta["bbox"] if bbox_override is None else [list(bbox_override[:3]), list(bbox_override[3:])]
        self.bbox = torch.tensor(bbox, dtype=torch.float32, device=device)
        self.light = meta["light"]
        # GT mesh; real scenes instead carry surface_pts.npy from a dense reference reconstruction (scripts/build_reference.py)
        self.mesh_path = os.path.join(root, "mesh.ply")
        if not os.path.exists(self.mesh_path) and os.path.exists(os.path.join(root, "surface_pts.npy")):
            self.mesh_path = os.path.join(root, "surface_pts.npy")
        self.views: list[View] = []
        for fr in meta["frames"]:
            fid = fr["id"]
            img = imageio.imread(os.path.join(root, "images", f"{fid}.png"))[..., :3]
            spath, dpath = os.path.join(root, "shadows", f"{fid}.png"), os.path.join(root, "depth", f"{fid}.npy")
            # real scenes: no shadow maps (only the predicted twin has them) / no depth before the reference is built
            shd = imageio.imread(spath) if os.path.exists(spath) else np.zeros((fr["h"], fr["w"]), np.uint16)
            dep = np.load(dpath) if os.path.exists(dpath) else np.zeros((fr["h"], fr["w"]), np.float32)
            msk = imageio.imread(os.path.join(root, "mask", f"{fid}.png"))
            cpath = os.path.join(root, "conf", f"{fid}.png")
            conf = torch.from_numpy(imageio.imread(cpath).astype(np.float32) / 255.0).to(device) if os.path.exists(cpath) else None
            if msk.ndim == 3:
                msk = msk[..., 0]
            K = torch.tensor([[fr["fx"], 0, fr["cx"]], [0, fr["fy"], fr["cy"]], [0, 0, 1]], dtype=torch.float32)
            self.views.append(
                View(
                    id=fid,
                    split=fr["split"],
                    c2w=torch.tensor(fr["c2w"], dtype=torch.float32, device=device),
                    K=K.to(device),
                    w=fr["w"],
                    h=fr["h"],
                    image=torch.from_numpy(img.astype(np.float32) / 255.0).to(device),
                    shadow=torch.from_numpy(shd.astype(np.float32) / 65535.0).to(device),
                    depth=torch.from_numpy(dep.astype(np.float32)).to(device),
                    mask=torch.from_numpy(msk > 127).to(device),
                    conf=conf,
                )
            )

    def split(self, name: str) -> list[View]:
        return [v for v in self.views if v.split == name]

    def train_views(self, n: int | None = None) -> list[View]:
        """All train views, or n evenly spaced ones (sparse setting)."""
        tv = self.split("train")
        if n is None or n >= len(tv):
            return tv
        idx = np.linspace(0, len(tv) - 1, n).round().astype(int)
        return [tv[i] for i in idx]

    def camera_centers(self, views: list[View]) -> torch.Tensor:
        return torch.stack([v.c2w[:3, 3] for v in views])


def normals_from_depth(view: View, depth: torch.Tensor) -> torch.Tensor:
    """World-space unit normals [H,W,3] from finite differences of the back-projected depth map,
    oriented toward the camera. Unreliable at depth discontinuities (callers may ignore that)."""
    H, W = depth.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=depth.device), torch.arange(W, device=depth.device), indexing="ij")
    P = backproject(view, depth, torch.stack([xs.flatten(), ys.flatten()], 1)).view(H, W, 3)
    dx = torch.zeros_like(P)
    dy = torch.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    n = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    to_cam = view.c2w[:3, 3] - P
    flip = (n * to_cam).sum(-1, keepdim=True) < 0
    return torch.where(flip, -n, n)


def offset_toward_light(x: torch.Tensor, n: torch.Tensor, light: dict, offset: float) -> torch.Tensor:
    """Normal-offset shadow lookup: lift x off the surface along n by offset * sin(incidence) for
    surfaces facing the light, so grazing rays clear the surface's own Gaussians (no shadow acne)."""
    if offset <= 0:
        return x
    if light["type"] == "directional":
        l = torch.nn.functional.normalize(torch.as_tensor(light["direction"], dtype=x.dtype, device=x.device), dim=0)
        l = l.expand_as(x)
    else:
        l = torch.nn.functional.normalize(torch.as_tensor(light["position"], dtype=x.dtype, device=x.device) - x, dim=-1)
    cos = (n * l).sum(-1, keepdim=True)
    sin = torch.sqrt((1 - cos**2).clamp(min=0))
    return x + n * offset * sin * (cos > 0).to(x.dtype)


def backproject(view: View, depth: torch.Tensor, pix: torch.Tensor) -> torch.Tensor:
    """pix: [M,2] (x, y) integer pixel coords; depth: [H,W] z-depth. Returns world points [M,3]."""
    u = pix[:, 0].float() + 0.5
    v = pix[:, 1].float() + 0.5
    z = depth[pix[:, 1], pix[:, 0]]
    K = view.K
    xc = (u - K[0, 2]) / K[0, 0] * z
    yc = (v - K[1, 2]) / K[1, 1] * z
    pc = torch.stack([xc, yc, z], -1)
    return pc @ view.c2w[:3, :3].T + view.c2w[:3, 3]
