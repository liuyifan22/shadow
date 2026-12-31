"""3DGS training with the Patronus shadow-consistency term.

A pixel that the image shows as lit sees the light, so nothing opaque may stand between its surface point and the
light. The term renders a shadow map S_hat of the current Gaussians from the (fixed) scene light and penalises
max(0, S_hat - S) at the surface points seen by each training view, where S is the given shadow map (ground truth,
or predicted by shadownet). It only removes opacity, so shadowed pixels never ask for new geometry.

Examples (paper settings, 20 training views):
  # 3DGS baseline
  python -m shadowgs.train --data data/ithor_kitchen1 --out outputs/ithor_kitchen1_none --n-train 20 --init depth
  # 3DGS + shadow term with predicted shadows (scene twin from `python -m shadownet.predictor.infer scene ...`)
  python -m shadowgs.train --data data/ithor_kitchen1_pred --out outputs/ithor_kitchen1_ours --n-train 20 \
      --init depth --shadow one
  # plug-in on top of a floater remover: add --opacity-reg 0.001, --grad-scale, or --dn-splatter
Real scenes (DL3DV, ScanNet, 3RScan) use --init ply (COLMAP points in <data>/init.ply).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Literal, Optional

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from torchmetrics.functional import structural_similarity_index_measure as ssim_fn

from shadowgs.data import Scene, View, backproject, normals_from_depth, offset_toward_light
from shadowgs.metrics import MeshDistance, floater_stats, psnr, roi_pixel_mask
from shadowgs.shadow import faces_needed, make_light_camera, query_shadow, render_occupancy_stack, slice_spacing

C0 = 0.28209479177387814


@dataclass
class Config:
    data: str  # scene directory (format: docs/data_format.md)
    out: str  # output directory (config, checkpoints, metrics)
    bbox: Optional[tuple[float, float, float, float, float, float]] = None  # override scene.json bbox (xmin ymin zmin xmax ymax zmax)
    n_train: Optional[int] = None  # None = all train views; the paper uses 20 evenly spaced views
    iters: int = 30_000
    sh_degree: int = 3
    init: Literal["random", "depth", "ply"] = "random"  # depth: back-projected depth + noise + outliers (SfM-like, simulated scenes); ply: <data>/init.ply (real scenes)
    n_init: int = 100_000
    init_noise: float = 0.02  # std (m) of noise for depth init
    init_outlier_frac: float = 0.05  # depth init: fraction of points replaced by uniform outliers in the bbox
    ssim_lambda: float = 0.2
    # shadow term
    shadow: Literal["none", "one", "two"] = "none"  # one: max(0, S_hat - S) (ours); two: |S_hat - S| (ablation)
    lambda_s: float = 0.5
    shadow_warmup: int = 3_000  # steps of RGB-only training before the term starts
    shadow_every: int = 4  # apply the term every k steps
    shadow_pixels: int = 16_384  # surface points sampled per view
    light_res: int = 512  # resolution of each light-view (cube-map face) render
    light_near: float = 0.0  # point light: Gaussians within this radius of the light cast no shadow
    n_slices: int = 64  # depth slices of the opacity shadow map
    occ_kernel: Literal["slices", "fused"] = "fused"  # fused: one-pass CUDA kernel (shadowgs/occ_fused.py); slices: stock gsplat, one render per slice (same values, slower)
    shadow_dilate_px: int = 2  # compare against the given shadow map max-pooled by this radius
    bias_abs: float = 0.03  # metres; depth bias of the shadow lookup = bias_abs + bias_mult * slice spacing
    bias_mult: float = 0.0
    bias_std_mult: float = 2.0  # adaptive bias: + k * per-pixel std of the model's depth, so a still-fuzzy surface cannot shadow itself (0 = fixed bias)
    depth_interp: Literal["floor", "linear"] = "floor"
    normal_offset: float = 0.05  # metres; lift query points along depth normals by offset * sin(incidence)
    shadow_gt: Literal["gt", "zero", "one"] = "gt"  # control: zero = every pixel lit (no shadow information); one = every pixel shadowed (the one-sided term vanishes)
    shadow_conf: bool = False  # weight the term per surface point by the predictor's confidence |2p-1| (<data>/conf/, ablation)
    # shadow-map corruption (train views only), for the robustness study
    shadow_blur_px: float = 0.0  # Gaussian blur sigma (px)
    shadow_drop_frac: float = 0.0  # drop this fraction of connected shadow regions (-> labelled lit: missed shadows)
    shadow_add_frac: float = 0.0  # paint random shadow blobs over this fraction of lit pixels (false shadows)
    shadow_flip_frac: float = 0.0  # flip this fraction of shadow pixels to lit, pixel-wise
    # base methods the term is added to
    opacity_reg: float = 0.0  # Opacity L1: weight of the mean sigmoid opacity (paper: 0.001)
    grad_scale: bool = False  # Floaters No More (Philip & Deschaintre 2023): scale grads by min(1, (z / grad_scale_ref)^2)
    grad_scale_ref: float = 1.0  # metres
    dn_splatter: bool = False  # DN-Splatter depth + normal + scale regularisation from monocular priors (shadowgs/dn.py)
    dn_depth_lambda: float = 0.2  # official value; the depth term is weighted (1 + lambda) as in the official code
    dn_depth_tolerance: float = 0.1  # metres; prior depths below this are ignored (official default)
    # densification
    refine_stop_iter: int = 15_000
    # bookkeeping
    eval_every: int = 10_000
    seed: int = 0
    device: str = "cuda"


def rand_quats(n, device):
    u = torch.rand(n, 3, device=device)
    return torch.stack(
        [
            torch.sqrt(1 - u[:, 0]) * torch.sin(2 * math.pi * u[:, 1]),
            torch.sqrt(1 - u[:, 0]) * torch.cos(2 * math.pi * u[:, 1]),
            torch.sqrt(u[:, 0]) * torch.sin(2 * math.pi * u[:, 2]),
            torch.sqrt(u[:, 0]) * torch.cos(2 * math.pi * u[:, 2]),
        ],
        -1,
    )


def knn_scale(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    from scipy.spatial import cKDTree

    xn = x.cpu().numpy()
    d, _ = cKDTree(xn).query(xn, k=k + 1)
    return torch.from_numpy(np.sqrt((d[:, 1:] ** 2).mean(1))).float().to(x.device).clamp(min=1e-4)


def init_params(cfg: Config, scene: Scene, train_views: list[View]):
    dev = cfg.device
    if cfg.init == "random":
        lo, hi = scene.bbox[0], scene.bbox[1]
        means = lo + torch.rand(cfg.n_init, 3, device=dev) * (hi - lo)
        rgb = torch.rand(cfg.n_init, 3, device=dev)
    elif cfg.init == "ply":
        from plyfile import PlyData
        v = PlyData.read(os.path.join(cfg.data, "init.ply"))["vertex"]
        xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
        col = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.float32) / 255.0
        if len(xyz) > cfg.n_init:
            sel = np.random.default_rng(cfg.seed).choice(len(xyz), cfg.n_init, replace=False)
            xyz, col = xyz[sel], col[sel]
        means = torch.from_numpy(xyz).to(dev)
        rgb = torch.from_numpy(col).to(dev)
    else:
        per = cfg.n_init // len(train_views) + 1
        pts, cols = [], []
        for v in train_views:
            ys, xs = torch.nonzero(v.mask, as_tuple=True)
            sel = torch.randint(0, ys.shape[0], (per,), device=dev)
            pix = torch.stack([xs[sel], ys[sel]], 1)
            pts.append(backproject(v, v.depth, pix))
            cols.append(v.image[pix[:, 1], pix[:, 0]])
        means = torch.cat(pts)[: cfg.n_init]
        means = means + cfg.init_noise * torch.randn_like(means)
        rgb = torch.cat(cols)[: cfg.n_init]
        n_out = int(cfg.init_outlier_frac * means.shape[0])
        if n_out > 0:  # SfM-like outliers scattered through the region of interest
            lo, hi = scene.bbox[0], scene.bbox[1]
            means[:n_out] = lo + torch.rand(n_out, 3, device=dev) * (hi - lo)
            rgb[:n_out] = torch.rand(n_out, 3, device=dev)
    n = means.shape[0]
    scales = torch.log(knn_scale(means)).unsqueeze(-1).repeat(1, 3)
    K = (cfg.sh_degree + 1) ** 2
    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means),
            "scales": torch.nn.Parameter(scales),
            "quats": torch.nn.Parameter(rand_quats(n, dev)),
            "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.1, device=dev))),
            "sh0": torch.nn.Parameter(((rgb - 0.5) / C0).unsqueeze(1)),
            "shN": torch.nn.Parameter(torch.zeros(n, K - 1, 3, device=dev)),
        }
    )
    return params


class _GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s):
        ctx.save_for_backward(s)
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        (s,) = ctx.saved_tensors
        return g * s.view(-1, *([1] * (g.dim() - 1))), None


def render(params, view: View, sh_degree: int, grad_scale_ref: float | None = None):
    """Returns RGB [H,W,3], expected depth [H,W], alpha [H,W] and gsplat's info dict."""
    w2c = torch.linalg.inv(view.c2w)
    means, quats, scales, opac = params["means"], params["quats"], params["scales"], params["opacities"]
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    if grad_scale_ref is not None:
        with torch.no_grad():
            z = (means @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
            s = (z / grad_scale_ref).square().clamp(max=1.0)
        means, quats, scales, opac, colors = (_GradScale.apply(t, s) for t in (means, quats, scales, opac, colors))
    out, alphas, info = rasterization(
        means=means,
        quats=quats,
        scales=torch.exp(scales),
        opacities=torch.sigmoid(opac),
        colors=colors,
        viewmats=w2c[None],
        Ks=view.K[None],
        width=view.w,
        height=view.h,
        sh_degree=sh_degree,
        render_mode="RGB+ED",
        packed=False,
    )
    return out[0, ..., :3], out[0, ..., 3], alphas[0, ..., 0], info


class LightModel:
    """The fixed scene light (scene.json "light") and the light camera used for its shadow maps."""

    def __init__(self, cfg: Config, scene: Scene, train_views: list[View]):
        self.cfg = cfg
        self.bbox = scene.bbox
        self.extra = scene.camera_centers(train_views)
        if scene.light["type"] == "directional":
            d = np.asarray(scene.light["direction"], dtype=np.float64)
            d = torch.tensor(d / np.linalg.norm(d), dtype=torch.float32, device=cfg.device)
            self.light = {"type": "directional", "direction": F.normalize(d, dim=0)}
        else:
            self.light = {"type": "point",
                          "position": torch.tensor(scene.light["position"], dtype=torch.float32, device=cfg.device)}

    def light_dict(self):
        return self.light

    def camera(self):
        return make_light_camera(self.light, self.bbox, self.extra, res=self.cfg.light_res,
                                 n_slices=self.cfg.n_slices, near=self.cfg.light_near)


def bias_of(cfg: Config, lc) -> float:
    return cfg.bias_abs + cfg.bias_mult * slice_spacing(lc)


def shadow_query(view: View, depth, alpha, light: LightModel, cfg: Config, n_pix: int | None, params):
    """Surface points seen by `view` (detached), their per-point bias, the target shadow and the optional weight."""
    valid = (alpha.detach() > 0.5) & view.mask & (depth.detach() > 0)
    ys, xs = torch.nonzero(valid, as_tuple=True)
    if ys.numel() == 0:
        return None
    if n_pix is not None and ys.numel() > n_pix:
        sel = torch.randperm(ys.numel(), device=ys.device)[:n_pix]
        ys, xs = ys[sel], xs[sel]
    pix = torch.stack([xs, ys], 1)
    x = backproject(view, depth.detach(), pix)  # detached: the shadow gradient acts only on occluders
    if cfg.normal_offset > 0:
        n = normals_from_depth(view, depth.detach())[ys, xs]
        x = offset_toward_light(x, n, light.light_dict(), cfg.normal_offset)
    bias = torch.full((x.shape[0],), bias_of(cfg, light.camera()), device=x.device)
    if cfg.bias_std_mult > 0:
        bias = bias + cfg.bias_std_mult * depth_std(params, view)[ys, xs]
    s_gt = dilated_shadow(view, cfg.shadow_dilate_px)[ys, xs]
    if cfg.shadow_gt == "zero":
        s_gt = torch.zeros_like(s_gt)
    elif cfg.shadow_gt == "one":
        s_gt = torch.ones_like(s_gt)
    w = None
    if cfg.shadow_conf:
        if view.conf is None:
            raise ValueError(f"--shadow-conf needs conf/ maps in the scene dir (view {view.id})")
        w = view.conf[ys, xs]
    return x, bias, s_gt, w


OCC_KERNEL = "fused"  # set from cfg.occ_kernel in main()


def _occ(params, lc, faces):
    if OCC_KERNEL == "fused":
        from shadowgs.occ_fused import render_occupancy_stack_fused
        return render_occupancy_stack_fused(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), lc, faces)
    return render_occupancy_stack(
        params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), lc, faces)


def shadow_term(params, view: View, depth, alpha, light: LightModel, cfg: Config, n_pix: int | None):
    """Rendered vs target shadow at surface points seen by `view`. Returns (s_hat, s_gt)."""
    q = shadow_query(view, depth, alpha, light, cfg, n_pix, params)
    if q is None:
        return None, None
    x, bias, s_gt, _ = q
    lc = light.camera()
    faces = faces_needed(lc, x)
    s_hat = query_shadow(_occ(params, lc, faces), lc, x, bias, faces, cfg.depth_interp)
    return s_hat, s_gt


def shadow_backward(params, view: View, depth, alpha, light: LightModel, cfg: Config, n_pix: int | None, weight: float):
    """Computes the shadow term and back-propagates it one light face at a time, so peak memory is a single face's
    slice stack. The term is a mean over points, so the per-face partial sums (divided by the total point count)
    give exactly the gradient of the full term. Returns the loss value (float) or None."""
    q = shadow_query(view, depth, alpha, light, cfg, n_pix, params)
    if q is None:
        return None
    x, bias, s_gt, w = q
    M = x.shape[0]
    lc = light.camera()
    fx = lc.face_of(x)
    total = 0.0
    for f in torch.unique(fx).tolist():
        sel = fx == f
        s_hat = query_shadow(_occ(params, lc, [f]), lc, x[sel], bias[sel], [f], cfg.depth_interp)
        d = s_hat - s_gt[sel]
        pt = torch.relu(d) if cfg.shadow == "one" else d.abs()
        if w is not None:
            pt = pt * w[sel]
        part = pt.sum() / M
        (weight * part).backward()
        total += part.item()
    return total


@torch.no_grad()
def corrupt_shadows(views: list[View], cfg: Config) -> dict:
    """Degrade the shadow maps of `views` in place (seeded). Returns the realised error rates measured against the
    clean maps at S > 0.5: lit_err = fraction of true-shadow pixels now labelled lit (the harmful error for the
    one-sided term), shadow_err = fraction of true-lit pixels now labelled shadow."""
    if not (cfg.shadow_blur_px or cfg.shadow_drop_frac or cfg.shadow_add_frac or cfg.shadow_flip_frac):
        return {}
    from scipy import ndimage

    rng = np.random.default_rng(1000 + cfg.seed)
    n_sh = n_lit = n_sh2lit = n_lit2sh = 0
    for v in views:
        S0 = v.shadow.clone()
        S = S0.cpu().numpy().astype(np.float32)
        valid = v.mask.cpu().numpy()
        if cfg.shadow_drop_frac > 0:
            lab, n = ndimage.label(S > 0.5, structure=np.ones((3, 3)))
            drop = np.nonzero(rng.random(n) < cfg.shadow_drop_frac)[0] + 1
            m = ndimage.binary_dilation(np.isin(lab, drop), iterations=2)  # also clear the grey rim
            S[m] = 0.0
        if cfg.shadow_flip_frac > 0:
            sh = S > 0.5
            S[sh & (rng.random(S.shape) < cfg.shadow_flip_frac)] = 0.0
        if cfg.shadow_add_frac > 0:
            lit = (S < 0.5) & valid
            target = cfg.shadow_add_frac * lit.sum()
            added = np.zeros_like(lit)
            H, W = S.shape
            yy, xx = np.mgrid[0:H, 0:W]
            for _ in range(500):
                if (added & lit).sum() >= target:
                    break
                cy, cx = rng.integers(0, H), rng.integers(0, W)
                ry, rx = rng.uniform(6, 40, size=2)
                th = rng.uniform(0, np.pi)
                r = int(np.ceil(max(rx, ry))) + 1  # the ellipse lies inside this box
                y0, y1, x0, x1 = max(0, cy - r), min(H, cy + r + 1), max(0, cx - r), min(W, cx + r + 1)
                dy, dx = yy[y0:y1, x0:x1] - cy, xx[y0:y1, x0:x1] - cx
                u = (dx * np.cos(th) + dy * np.sin(th)) / rx
                w = (-dx * np.sin(th) + dy * np.cos(th)) / ry
                added[y0:y1, x0:x1] |= (u * u + w * w) <= 1
            S[added & lit] = 1.0
        if cfg.shadow_blur_px > 0:
            S = ndimage.gaussian_filter(S, cfg.shadow_blur_px)
        S1 = torch.from_numpy(S).to(v.shadow.device).clamp(0, 1)
        vm = v.mask
        t_sh, t_lit = (S0 > 0.5) & vm, (S0 <= 0.5) & vm
        n_sh += int(t_sh.sum()); n_lit += int(t_lit.sum())
        n_sh2lit += int((t_sh & (S1 <= 0.5)).sum()); n_lit2sh += int((t_lit & (S1 > 0.5)).sum())
        v.shadow = S1
    return {"lit_err": n_sh2lit / max(n_sh, 1), "shadow_err": n_lit2sh / max(n_lit, 1),
            "true_shadow_frac": n_sh / max(n_sh + n_lit, 1)}


@torch.no_grad()
def depth_std(params, view: View) -> torch.Tensor:
    """[H,W] std of the camera-space z of the Gaussians composited at each pixel (alpha-normalised)."""
    w2c = torch.linalg.inv(view.c2w)
    z = (params["means"] @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
    o, a, _ = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=torch.stack([z, z * z], 1),
        viewmats=w2c[None], Ks=view.K[None], width=view.w, height=view.h, packed=False,
    )
    a = a[0, ..., 0].clamp(min=1e-6)
    ez, ez2 = o[0, ..., 0] / a, o[0, ..., 1] / a
    return (ez2 - ez * ez).clamp(min=0).sqrt()


def dilated_shadow(view: View, r: int) -> torch.Tensor:
    """Shadow map max-pooled by r px: forgives the blurred halo just outside true shadow edges (light-map
    resolution, Gaussian footprint) while still penalising shadows far from any real one."""
    if r <= 0:
        return view.shadow
    return F.max_pool2d(view.shadow[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]


@torch.no_grad()
def evaluate(params, scene: Scene, light: LightModel, cfg: Config, mesh_dist, out_dir, step):
    """Held-out image and depth metrics, and floater statistics against the reference geometry."""
    os.makedirs(out_dir, exist_ok=True)
    res = {"step": step}
    import lpips as lpips_lib

    if not hasattr(evaluate, "_lpips"):
        evaluate._lpips = lpips_lib.LPIPS(net="alex", verbose=False).to(cfg.device)
    lp = evaluate._lpips
    for split in ("test", "test_near"):
        views = scene.split(split)
        if not views:
            continue
        ps, ss, ls, dmae, smae, dmae_roi, dmed_roi, ps_roi = [], [], [], [], [], [], [], []
        for i, v in enumerate(views):
            rgb, depth, alpha, _ = render(params, v, cfg.sh_degree)
            rgb = rgb.clamp(0, 1)
            ps.append(psnr(rgb, v.image))
            a = rgb.permute(2, 0, 1)[None]
            b = v.image.permute(2, 0, 1)[None]
            ss.append(ssim_fn(a, b, data_range=1.0).item())
            ls.append(lp(a * 2 - 1, b * 2 - 1).item())
            m = v.mask & (alpha > 0.5)
            dmae.append((depth[m] - v.depth[m]).abs().mean().item() if m.any() else float("nan"))
            roi = roi_pixel_mask(v, scene.bbox)
            mr = roi & (alpha > 0.5)
            dmae_roi.append((depth[mr] - v.depth[mr]).abs().mean().item() if mr.any() else float("nan"))
            dmed_roi.append((depth[mr] - v.depth[mr]).abs().median().item() if mr.any() else float("nan"))
            if roi.any():
                ps_roi.append((-10 * torch.log10(((rgb[roi] - v.image[roi]) ** 2).mean().clamp(min=1e-10))).item())
            if cfg.shadow != "none":
                s_hat, s_gt = shadow_term(params, v, depth, alpha, light, cfg, n_pix=65_536)
                if s_hat is not None:
                    smae.append((s_hat - s_gt).abs().mean().item())
            if i < 4:
                vis = torch.cat([v.image, rgb], 1).cpu().numpy()
                imageio.imwrite(os.path.join(out_dir, f"{split}_{v.id}.png"), (vis * 255).astype(np.uint8))
        res[split] = {
            "psnr": float(np.mean(ps)),
            "ssim": float(np.mean(ss)),
            "lpips": float(np.mean(ls)),
            "depth_mae": float(np.nanmean(dmae)),
            "depth_mae_roi": float(np.nanmean(dmae_roi)),
            "depth_median_err_roi": float(np.nanmean(dmed_roi)),
            "psnr_roi": float(np.mean(ps_roi)) if ps_roi else float("nan"),
            "shadow_mae": float(np.mean(smae)) if smae else float("nan"),
        }
    if mesh_dist is None:  # real scene without reference geometry yet: image metrics only
        return res
    stats, _ = floater_stats(
        params["means"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), mesh_dist, scene.views,
        roi=scene.bbox,
    )
    res["floaters"] = stats
    return res


def main(cfg: Config):
    global OCC_KERNEL
    OCC_KERNEL = cfg.occ_kernel
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)
    with open(os.path.join(cfg.out, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    scene = Scene(cfg.data, cfg.device, cfg.bbox)
    train_views = scene.train_views(cfg.n_train)
    cstats = corrupt_shadows(train_views, cfg)
    if cstats:
        print("shadow corruption:", json.dumps(cstats))
        with open(os.path.join(cfg.out, "corruption.json"), "w") as f:
            json.dump(cstats, f, indent=2)
    centers = scene.camera_centers(train_views)
    scene_scale = float(torch.linalg.norm(centers - centers.mean(0), dim=1).max()) * 1.1
    print(f"{len(train_views)} train views, scene_scale {scene_scale:.3f}")

    params = init_params(cfg, scene, train_views)
    dn_priors = None
    if cfg.dn_splatter:
        from shadowgs import dn
        dn_priors, dn_path = dn.load_priors(cfg.data, cfg.n_train, train_views, cfg.device)
        dn_stats = dn.align_depths(dn_priors, train_views, params["means"].detach())
        dn.save_align(cfg.out, dn_path, dn_stats)
        rel = [x["rel_err_median"] for x in dn_stats.values() if x["rel_err_median"] is not None]
        print(f"DN-Splatter priors {dn_path}: mono-depth alignment median rel. err {np.median(rel):.3f}")
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / cfg.iters))

    strategy = DefaultStrategy(refine_stop_iter=cfg.refine_stop_iter, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    light = LightModel(cfg, scene, train_views)
    mesh_dist = MeshDistance(scene.mesh_path, scene.bbox.cpu().numpy()) if os.path.exists(scene.mesh_path) else None

    log = []
    t0 = time.time()
    for step in range(cfg.iters):
        v = train_views[np.random.randint(len(train_views))]
        sh_deg = min(step // 1000, cfg.sh_degree)
        rgb, depth, alpha, info = render(params, v, sh_deg, cfg.grad_scale_ref if cfg.grad_scale else None)
        strategy.step_pre_backward(params, optimizers, state, step, info)

        l1 = (rgb - v.image).abs().mean()
        ssim = ssim_fn(rgb.permute(2, 0, 1)[None], v.image.permute(2, 0, 1)[None], data_range=1.0)
        loss = (1 - cfg.ssim_lambda) * l1 + cfg.ssim_lambda * (1 - ssim)
        if cfg.opacity_reg > 0:
            loss = loss + cfg.opacity_reg * torch.sigmoid(params["opacities"]).mean()
        if dn_priors is not None:
            l_dn, _ = dn.dn_loss(params, v, depth, alpha, dn_priors, cfg)
            loss = loss + l_dn

        ls_val = float("nan")
        if cfg.shadow != "none" and step >= cfg.shadow_warmup and step % cfg.shadow_every == 0:
            # back-propagated here, one light face at a time (memory); the RGB loss follows below
            r = shadow_backward(params, v, depth, alpha, light, cfg, cfg.shadow_pixels, cfg.lambda_s)
            if r is not None:
                ls_val = r

        loss.backward()
        # Densification statistics read info["means2d"].grad, which only the camera render populates;
        # the light renders use their own means2d, so shadow gradients do not drive densification.
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        for o in optimizers.values():
            o.step()
            o.zero_grad(set_to_none=True)
        means_sched.step()

        if step % 500 == 0:
            rec = {"step": step, "loss": loss.item(), "l1": l1.item(), "shadow": ls_val,
                   "n": int(params["means"].shape[0]), "time": time.time() - t0}
            log.append(rec)
            print(json.dumps(rec))
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.iters:
            # save first, so that a failed evaluation (e.g. out of memory) does not lose the model
            ckpt = {k: p.detach().cpu() for k, p in params.items()}
            torch.save(ckpt, os.path.join(cfg.out, f"gaussians_{step+1}.pt"))
            if step + 1 == cfg.iters:
                torch.save(ckpt, os.path.join(cfg.out, "gaussians.pt"))
            torch.cuda.empty_cache()
            res = evaluate(params, scene, light, cfg, mesh_dist, os.path.join(cfg.out, f"eval_{step+1}"), step + 1)
            print(json.dumps(res, indent=1))
            with open(os.path.join(cfg.out, f"metrics_{step+1}.json"), "w") as f:
                json.dump(res, f, indent=2)

    with open(os.path.join(cfg.out, "log.json"), "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main(tyro.cli(Config))
