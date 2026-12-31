"""DN-Splatter regularisation (Turkulainen et al., "DN-Splatter: Depth and Normal Priors for Gaussian Splatting and
Meshing", WACV 2025), re-implemented in our trainer so that it shares the renderer, densification and evaluation with
the other baselines, and so the shadow term can be added on top. Follows the official code
(github.com/maturk/dn-splatter @ 4fa5410, dn_model.py get_outputs/get_loss_dict, regularization_strategy.DNRegularization,
README recipe `--use-depth-loss True --depth-lambda 0.2 --use-normal-loss True --use-normal-tv-loss True
--normal-supervision mono`), RGB-only variant (monocular depth + monocular normals; scripts/dn_priors.py):

  depth : EdgeAwareLogL1(rendered expected depth, aligned mono depth, rgb), valid where prior > 0.1 m; the official
          code adds depth_lambda * loss to the loss, i.e. weight (1 + depth_lambda) = 1.2 — kept as is;
  normal: L1 between rendered Gaussian normals and the mono normals (both (n+1)/2-encoded, camera frame) + TV of the
          rendered normal map (the official normal_lambda is unused by DNRegularization; weight 1 each);
  scale : mean over Gaussians of the smallest scale (always on in DNRegularization).
Rendered normals: per Gaussian the axis of its smallest scale, flipped toward the camera, rotated to the camera frame
and alpha-composited like a colour, then normalised.
Mono depth is aligned per view (closed-form scale + shift, two trimmed refits) to the init points that project into
the view, nearest point per pixel — the analogue of DN-Splatter's align_depth.py, which aligns to SfM points.
"""
import json, os

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization


def load_priors(data: str, n_train: int, views, device):
    """Returns {view id: (depth [H,W], normal [H,W,3])} for the train views, from <data>/dn_priors_n<N>.npz
    (or the base scene's file for a `_pred` twin)."""
    cands = [os.path.join(data, f"dn_priors_n{n_train}.npz")]
    if data.rstrip("/").endswith("_pred"):
        cands.append(os.path.join(data.rstrip("/")[:-5], f"dn_priors_n{n_train}.npz"))
    path = next((p for p in cands if os.path.exists(p)), None)
    if path is None:
        raise FileNotFoundError(f"DN-Splatter priors not found: {cands} (run scripts/dn_priors.py)")
    z = np.load(path)
    idx = {str(i): k for k, i in enumerate(z["ids"])}
    out = {}
    for v in views:
        k = idx[v.id]
        out[v.id] = (torch.from_numpy(z["depth"][k].astype(np.float32)).to(device),
                     torch.from_numpy(z["normal"][k].astype(np.float32) / 127.0).to(device))
    return out, path


@torch.no_grad()
def align_depths(priors, views, points: torch.Tensor):
    """Closed-form scale/shift of each mono depth to the z of the (nearest) init point per pixel. In place; returns stats."""
    stats = {}
    for v in views:
        d, n = priors[v.id]
        w2c = torch.linalg.inv(v.c2w)
        pc = points @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = z > 1e-3
        u = (v.K[0, 0] * pc[ok, 0] / z[ok] + v.K[0, 2]).floor().long()
        r = (v.K[1, 1] * pc[ok, 1] / z[ok] + v.K[1, 2]).floor().long()
        zz = z[ok]
        inb = (u >= 0) & (u < v.w) & (r >= 0) & (r < v.h)
        flat = r[inb] * v.w + u[inb]
        zb = torch.full((v.h * v.w,), float("inf"), device=points.device).scatter_reduce(0, flat, zz[inb], reduce="amin")
        has = torch.isfinite(zb) & (d.flatten() > 0.1)
        x, y = d.flatten()[has], zb[has]
        keep = torch.ones_like(x, dtype=torch.bool)
        s, t = 1.0, 0.0
        for _ in range(3):
            A = torch.stack([x[keep], torch.ones_like(x[keep])], 1)
            sol = torch.linalg.lstsq(A, y[keep][:, None]).solution.squeeze(1)
            s, t = float(sol[0]), float(sol[1])
            res = (s * x + t - y).abs()
            keep = res <= 3 * res[keep].median().clamp(min=1e-3)
        priors[v.id] = (s * d + t, n)
        rel = ((s * x + t - y).abs() / y)[keep]
        stats[v.id] = dict(n_pts=int(has.sum()), kept=float(keep.float().mean()), scale=s, shift=t,
                           rel_err_median=float(rel.median()) if rel.numel() else None)
    return stats


def gaussian_normals_cam(params, view):
    """Per-Gaussian unit normals in the camera (OpenCV) frame, oriented toward the camera."""
    q = F.normalize(params["quats"], dim=-1)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)
    axis = F.one_hot(torch.argmin(params["scales"], dim=-1), 3).float()
    n = F.normalize(torch.bmm(R, axis[:, :, None]).squeeze(-1), dim=-1)
    to_cam = view.c2w[:3, 3][None] - params["means"].detach()
    n = torch.where(((n * to_cam).sum(-1, keepdim=True) < 0), -n, n)
    w2c = torch.linalg.inv(view.c2w)
    return n @ w2c[:3, :3].T


def render_normals(params, view):
    n_cam = gaussian_normals_cam(params, view)
    out, _, _ = rasterization(means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
                              opacities=torch.sigmoid(params["opacities"]), colors=n_cam, viewmats=torch.linalg.inv(view.c2w)[None],
                              Ks=view.K[None], width=view.w, height=view.h, sh_degree=None, render_mode="RGB", packed=False)
    n = out[0]
    return (F.normalize(n, dim=-1) + 1) / 2


def edge_aware_log_l1(pred, gt, rgb, mask):
    """dn_splatter.losses.EdgeAwareLogL1 (scalar): pred/gt [H,W], rgb [H,W,3], mask [H,W] bool."""
    logl1 = torch.log(1 + (pred - gt).abs())[..., None]
    gx = (rgb[:, :-1] - rgb[:, 1:]).abs().mean(-1, keepdim=True)
    gy = (rgb[:-1] - rgb[1:]).abs().mean(-1, keepdim=True)
    lx = torch.exp(-gx) * logl1[:, :-1]
    ly = torch.exp(-gy) * logl1[:-1]
    m = mask[..., None]
    return lx[m[:, :-1]].mean() + ly[m[:-1]].mean()


def tv(x):
    """dn_splatter.losses.TVLoss on [H,W,3]."""
    return (x[:, :-1] - x[:, 1:]).abs().mean() + (x[:-1] - x[1:]).abs().mean()


def dn_loss(params, view, depth, alpha, priors, cfg):
    """Total DN-Splatter regulariser for one view (added to the RGB loss)."""
    d_prior, n_prior = priors[view.id]
    mask = view.mask.float()
    depth_im = torch.where(alpha > 0, depth, depth.detach().max())
    gt_img = view.image.clamp(min=10 / 255.0)
    pd, gd = depth_im * mask, d_prior * mask
    valid = gd > cfg.dn_depth_tolerance
    l_depth = edge_aware_log_l1(pd, gd, gt_img, valid) * (1 + cfg.dn_depth_lambda) if valid.any() else depth.sum() * 0
    pn = render_normals(params, view) * mask[..., None]
    gn = ((n_prior + 1) / 2) * mask[..., None]
    l_normal = (pn - gn).abs().mean() + tv(pn)
    l_scale = torch.exp(params["scales"]).min(dim=1).values.mean()
    return l_depth + l_normal + l_scale, dict(dn_depth=float(l_depth), dn_normal=float(l_normal), dn_scale=float(l_scale))


def save_align(out_dir, path, stats):
    with open(os.path.join(out_dir, "dn_align.json"), "w") as f:
        json.dump(dict(priors=path, views=stats), f, indent=1)
