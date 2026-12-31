"""Hungarian matching of predicted light slots to GT lights, and the training losses.

GT per sample: n <= 6 lights with (unit ray dir, distance, power_rel, light type, area extents, normal)
and one shadow map each.
Cost(slot k, light i) = w_dir (1 - cos) + w_dist |log d_k - log d_i| + w_b |b_k - p_i|
                        + w_sh [BCE + dice](S_k, S_i) at 64x64.
Losses: matched slots regress dir / log-distance / their shadow map (BCE + dice, at the model's output
resolution), the light type (BCE on is_area) and, for GT area lights, the log half-extents (L1, sorted
larger/smaller) and the emitting normal (1 - cos); every slot's brightness is pushed to p_i if matched,
else to 0; the brightness-weighted combined map is supervised with BCE against the GT combined map
sum_i p_i S_i / sum_i p_i. Decoder layers before the last get the same losses at weight `aux_w` (deep
supervision, matched independently). `metrics` reports light errors, slot-count accuracy, map IoU,
calibration (ECE) of the combined map and IoU on confident pixels (|2p-1| > 0.5).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

W = dict(dir=2.0, dist=1.0, b=1.0, sh_bce=2.0, sh_dice=1.0, comb=2.0, area=0.5, ext=1.0, normal=1.0)
COST = dict(dir=2.0, dist=1.0, b=1.0, sh=2.0)


def dice_loss(p, t, eps=1.0):
    num = 2 * (p * t).flatten(-2).sum(-1) + eps
    den = p.flatten(-2).sum(-1) + t.flatten(-2).sum(-1) + eps
    return 1 - num / den


def gt_maps(batch, size, dev=None):
    S = batch["shadows"].to(dev if dev is not None else batch["shadows"].device, non_blocking=True).float() / 255.0
    return F.adaptive_avg_pool2d(S, size)                       # [B,6,size,size]


@torch.no_grad()
def match(out, batch, S64):
    """Returns list of (slot_idx, gt_idx) LongTensors per sample."""
    B = out["dir"].shape[0]
    P64 = torch.sigmoid(F.adaptive_avg_pool2d(out["shadow_logit"].float(), 64))
    res = []
    for b in range(B):
        n = int(batch["n_lights"][b])
        if n == 0:
            res.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))); continue
        L = batch["lights"][b, :n].to(out["dir"].device).float()
        c_dir = 1 - out["dir"][b].float() @ L[:, :3].T                                  # [K,n]
        c_dist = (out["log_dist"][b].float()[:, None] - L[:, 3].clamp(min=0.05).log()[None]).abs()
        c_b = (torch.sigmoid(out["b_logit"][b].float())[:, None] - L[:, 4][None]).abs()
        p = P64[b][:, None].clamp(1e-4, 1 - 1e-4); t = S64[b, :n][None]
        c_bce = -(t * p.log() + (1 - t) * (1 - p).log()).flatten(-2).mean(-1)
        c_sh = c_bce + dice_loss(p, t)
        C = COST["dir"] * c_dir + COST["dist"] * c_dist + COST["b"] * c_b + COST["sh"] * c_sh
        r, c = linear_sum_assignment(C.cpu().numpy())
        res.append((torch.as_tensor(r, dtype=torch.long), torch.as_tensor(c, dtype=torch.long)))
    return res


def layer_loss(out, batch, S128, S64, Scomb128):   # S128 / Scomb128: GT at the output resolution
    dev = out["dir"].device
    idx = match(out, batch, S64)
    B, K = out["b_logit"].shape
    bi = torch.cat([torch.full_like(r, b) for b, (r, _) in enumerate(idx)]).to(dev)
    si = torch.cat([r for r, _ in idx]).to(dev)
    gi = torch.cat([c for _, c in idx]).to(dev)
    L = batch["lights"].to(dev).float()
    tgt_b = torch.zeros(B, K, device=dev)
    tgt_b[bi, si] = L[bi, gi, 4]
    logs = {}
    l_b = F.binary_cross_entropy_with_logits(out["b_logit"].float(), tgt_b)
    if len(bi):
        pd, gd = out["dir"][bi, si].float(), L[bi, gi, :3]
        l_dir = (1 - (pd * gd).sum(-1)).mean()
        l_dist = (out["log_dist"][bi, si].float() - L[bi, gi, 3].clamp(min=0.05).log()).abs().mean()
        pl = out["shadow_logit"][bi, si].float(); tl = S128[bi, gi]
        l_bce = F.binary_cross_entropy_with_logits(pl, tl)
        l_dice = dice_loss(torch.sigmoid(pl), tl).mean()
        ga = L[bi, gi, 5]
        l_area = F.binary_cross_entropy_with_logits(out["area_logit"][bi, si].float(), ga)
        am = ga > 0.5
        if am.any():
            pe = out["log_ext"][bi, si].float()[am].sort(-1, descending=True).values
            l_ext = (pe - L[bi, gi][am][:, 6:8]).abs().mean()
            l_norm = (1 - (out["normal"][bi, si].float()[am] * L[bi, gi][am][:, 8:11]).sum(-1)).mean()
        else:
            l_ext = l_norm = out["log_ext"].sum() * 0
    else:
        l_dir = l_dist = l_bce = l_dice = l_area = l_ext = l_norm = out["b_logit"].sum() * 0
    # combined map from the slot maps, weighted by predicted brightness
    b = torch.sigmoid(out["b_logit"].float())
    Sk = torch.sigmoid(out["shadow_logit"].float())
    comb = (b[..., None, None] * Sk).sum(1) / (b.sum(1)[:, None, None] + 1e-4)
    l_comb = F.binary_cross_entropy(comb.clamp(1e-4, 1 - 1e-4), Scomb128)
    total = (W["dir"] * l_dir + W["dist"] * l_dist + W["b"] * l_b + W["sh_bce"] * l_bce
             + W["sh_dice"] * l_dice + W["comb"] * l_comb
             + W["area"] * l_area + W["ext"] * l_ext + W["normal"] * l_norm)
    logs.update(dir=l_dir.item(), dist=l_dist.item(), b=l_b.item(), sh_bce=l_bce.item(), sh_dice=l_dice.item(),
                comb=l_comb.item(), area=l_area.item(), ext=l_ext.item(), normal=l_norm.item())
    return total, logs, (bi, si, gi), comb


def compute_loss(outs, batch, aux_w=0.5):
    dev = outs[-1]["dir"].device
    res = outs[-1]["shadow_logit"].shape[-1]
    S128 = gt_maps(batch, res, dev)
    S64 = F.adaptive_avg_pool2d(S128, 64)
    p = batch["lights"][..., 4].to(dev).float()                      # [B,6], zero-padded
    Scomb128 = (p[..., None, None] * S128).sum(1) / (p.sum(1)[:, None, None] + 1e-6)
    total, logs, m, comb = layer_loss(outs[-1], batch, S128, S64, Scomb128)
    for o in outs[:-1]:
        t, _, _, _ = layer_loss(o, batch, S128, S64, Scomb128)
        total = total + aux_w * t
    logs["total"] = total.item()
    return total, logs, m


@torch.no_grad()
def metrics(out, batch, m):
    """Last-layer metrics: matched light errors, slot-count accuracy, combined/per-light map quality."""
    dev = out["dir"].device
    bi, si, gi = m
    L = batch["lights"].to(dev).float()
    res = {}
    if len(bi):
        cos = (out["dir"][bi, si].float() * L[bi, gi, :3]).sum(-1).clamp(-1, 1)
        ang = torch.rad2deg(torch.acos(cos))
        res["dir_deg_median"] = ang.median().item()
        w = L[bi, gi, 4]
        res["dir_deg_dominant"] = ang[w >= 0.999].median().item() if (w >= 0.999).any() else float("nan")
        d = out["log_dist"][bi, si].float().exp(); dg = L[bi, gi, 3]
        res["dist_rel_err"] = ((d - dg).abs() / dg).median().item()
        res["b_mae_matched"] = (torch.sigmoid(out["b_logit"][bi, si].float()) - L[bi, gi, 4]).abs().mean().item()
    b = torch.sigmoid(out["b_logit"].float())
    n_pred = (b > 0.025).sum(1).cpu()      # GT powers are >= 0.05
    res["count_acc"] = (n_pred == torch.as_tensor(batch["n_lights"])).float().mean().item()
    S = batch["shadows"].to(dev).float() / 255
    p = batch["lights"][..., 4].to(dev).float()
    Sc = (p[..., None, None] * S).sum(1) / (p.sum(1)[:, None, None] + 1e-6)
    comb = out["combined"].float()
    res["comb_mae"] = (comb - Sc).abs().mean().item()
    inter = ((comb > 0.5) & (Sc > 0.5)).flatten(1).sum(1).float(); uni = ((comb > 0.5) | (Sc > 0.5)).flatten(1).sum(1).float()
    res["comb_iou"] = (inter / uni.clamp(min=1)).mean().item()
    if len(bi):
        ps = out["shadows"][bi, si] > 0.5; gs = S[bi, gi] > 0.5
        res["light_iou"] = ((ps & gs).flatten(1).sum(1).float() / (ps | gs).flatten(1).sum(1).clamp(min=1).float()).mean().item()
        if "area_logit" in out:
            ga = L[bi, gi, 5] > 0.5
            res["type_acc"] = ((out["area_logit"][bi, si].float() > 0) == ga).float().mean().item()
            if ga.any():
                pe = out["log_ext"][bi, si].float()[ga].sort(-1, descending=True).values
                res["ext_ratio_err"] = ((pe - L[bi, gi][ga][:, 6:8]).abs().exp() - 1).median().item()   # 0.2 = 20% off
                cn = (out["normal"][bi, si].float()[ga] * L[bi, gi][ga][:, 8:11]).sum(-1).clamp(-1, 1)
                res["normal_deg_median"] = torch.rad2deg(torch.acos(cn)).median().item()
    # calibration of the combined map against the binarised GT (10-bin ECE) and IoU on confident pixels
    gt = (Sc > 0.5).float()
    bins = (comb.clamp(0, 1 - 1e-6) * 10).long()
    ece = torch.zeros((), device=dev); N = comb.numel()
    for k in range(10):
        sel = bins == k
        c = sel.sum()
        if c > 0:
            ece += c / N * (comb[sel].mean() - gt[sel].mean()).abs()
    res["comb_ece"] = ece.item()
    conf = (2 * comb - 1).abs() > 0.5
    res["conf_coverage"] = conf.float().mean().item()
    pc, gc = (comb > 0.5) & conf, (Sc > 0.5) & conf
    res["comb_iou_conf"] = ((pc & gc).flatten(1).sum(1).float() / (pc | gc).flatten(1).sum(1).clamp(min=1).float()).mean().item()
    return res
