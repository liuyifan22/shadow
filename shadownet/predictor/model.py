"""Shadow + light predictor: DINOv3 ViT encoder -> (a) DPT-style pixel decoder, (b) DETR-style light decoder.

Input: one RGB image [B,3,H,W] (H, W multiples of 16; trained at 512x512). Outputs, for K=6 light slots:
  - light parameters per slot: unit ray direction in the OpenCV camera frame (for a light inside the image
    the ray passes through its pixel), distance along the ray (m), brightness b in [0,1] (relative power;
    b ~ 0 means "slot unused"), area-light outputs (is_area logit, log half-extents (larger, smaller),
    emitting normal);
  - one shadow map per slot S_k [B,K,H,W] (1 = shadowed from that light), from a mask embedding of the
    slot dotted with per-pixel features (Mask2Former-style), predicted at stride 4 or 2 (`out_stride`;
    the released model uses 2) and upsampled;
  - the combined shadow map S = sum_k b_k S_k / sum_k b_k (the single map used by the 3DGS shadow term)
    and a per-pixel confidence |2S - 1| (the BCE losses give calibrated probabilities).
"""
import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

K_SLOTS = 6


def pos2d(h, w, dim, device):
    """2D sine-cosine positional encoding [h*w, dim]."""
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    d = dim // 4
    om = 1.0 / (10000 ** (torch.arange(d, device=device) / d))
    out = [torch.sin(x.flatten()[:, None] * om), torch.cos(x.flatten()[:, None] * om),
           torch.sin(y.flatten()[:, None] * om), torch.cos(y.flatten()[:, None] * om)]
    return torch.cat(out, 1)


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.GELU())


class PixelDecoder(nn.Module):
    """Fuse 4 ViT layers (stride 16) top-down, upsample to stride 4 (or 2), add shallow RGB stems for edges."""
    def __init__(self, vit_dim, dim=256, emb=64, out_stride=4):
        super().__init__()
        self.out_stride = out_stride
        self.proj = nn.ModuleList([nn.Conv2d(vit_dim, dim, 1) for _ in range(4)])
        self.fuse = nn.ModuleList([ConvBlock(dim, dim) for _ in range(4)])
        self.up8 = nn.Sequential(nn.ConvTranspose2d(dim, 128, 2, 2), ConvBlock(128, 128))   # stride 8
        self.up4 = nn.Sequential(nn.ConvTranspose2d(128, 64, 2, 2), ConvBlock(64, 64))      # stride 4
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU())
        if out_stride == 4:
            self.out = nn.Sequential(ConvBlock(128, 64), nn.Conv2d(64, emb, 1))
        else:   # stride 2: fuse stride-4 features, upsample, fuse with a stride-2 RGB stem
            self.mid = ConvBlock(128, 64)
            self.up2 = nn.Sequential(nn.ConvTranspose2d(64, 32, 2, 2), ConvBlock(32, 32))
            self.stem2 = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 32, 3, 1, 1), nn.GELU())
            self.out = nn.Sequential(ConvBlock(64, 64), nn.Conv2d(64, emb, 1))

    def forward(self, feats, rgb):
        x = None
        for f, p, fu in zip(feats[::-1], list(self.proj)[::-1], list(self.fuse)[::-1]):  # deep -> shallow
            y = p(f)
            x = fu(y if x is None else x + y)
        x = torch.cat([self.up4(self.up8(x)), self.stem(rgb)], 1)
        if self.out_stride == 4:
            return self.out(x)  # [B,emb,H/4,W/4]
        x = self.up2(self.mid(x))
        return self.out(torch.cat([x, self.stem2(rgb)], 1))  # [B,emb,H/2,W/2]


class LightDecoder(nn.Module):
    def __init__(self, vit_dim, dim=256, layers=6, heads=8, emb=64):
        super().__init__()
        self.mem = nn.Linear(vit_dim, dim)
        self.queries = nn.Parameter(torch.randn(K_SLOTS, dim) * 0.02)
        self.layers = nn.ModuleList([nn.TransformerDecoderLayer(dim, heads, 4 * dim, 0.0, activation="gelu",
                                                                batch_first=True, norm_first=True)
                                     for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.light = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 11))
        # dir(3), log dist, b logit, area logit, log half-extent (larger, smaller), normal(3)
        self.mask = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, emb + 1))

    def heads(self, q):
        q = self.norm(q)
        o = self.light(q)
        return dict(dir=F.normalize(o[..., :3], dim=-1), log_dist=o[..., 3] + 0.9,   # init ~ 2.5 m
                    b_logit=o[..., 4], area_logit=o[..., 5],
                    log_ext=o[..., 6:8] - 1.4,                                    # init ~ 0.25 m half-extent
                    normal=F.normalize(o[..., 8:11] + 1e-6, dim=-1), mask_emb=self.mask(q))

    def forward(self, tokens, hw):
        B = tokens.shape[0]
        mem = self.mem(tokens) + pos2d(*hw, self.queries.shape[1], tokens.device)[None]
        q = self.queries[None].expand(B, -1, -1)
        outs = []
        for layer in self.layers:
            q = layer(q, mem)
            outs.append(self.heads(q))
        return outs  # per layer (deep supervision); last is the prediction


class ShadowLightNet(nn.Module):
    def __init__(self, backbone="vit_base_patch16_dinov3.lvd1689m", pretrained=True, out_layers=(2, 5, 8, 11),
                 out_stride=4):
        super().__init__()
        self.enc = timm.create_model(backbone, pretrained=pretrained, num_classes=0, dynamic_img_size=True)
        cfg = self.enc.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)
        self.out_layers = list(out_layers)
        for p in self.enc.norm.parameters():     # intermediate features are taken before the final norm (unused)
            p.requires_grad_(False)
        d = self.enc.embed_dim
        self.pix = PixelDecoder(d, out_stride=out_stride)
        self.dec = LightDecoder(d)

    def forward(self, rgb_u8):
        x = (rgb_u8.float() / 255.0 - self.mean) / self.std
        B, _, H, W = x.shape
        feats = self.enc.forward_intermediates(x, indices=self.out_layers, output_fmt="NCHW", intermediates_only=True)
        h, w = feats[-1].shape[-2:]
        tokens = feats[-1].flatten(2).transpose(1, 2)               # last layer patch tokens [B,hw,D]
        pix = self.pix(feats, x)                                     # [B,E,H/4,W/4]
        outs = self.dec(tokens, (h, w))
        for o in outs:
            e, bias = o["mask_emb"][..., :-1], o["mask_emb"][..., -1]
            o["shadow_logit"] = torch.einsum("bke,behw->bkhw", e, pix) + bias[..., None, None]   # stride 4 or 2
        last = outs[-1]
        b = torch.sigmoid(last["b_logit"])
        S = torch.sigmoid(F.interpolate(last["shadow_logit"], size=(H, W), mode="bilinear", align_corners=False))
        last["shadows"] = S
        last["brightness"] = b
        last["combined"] = (b[..., None, None] * S).sum(1) / (b.sum(1)[:, None, None] + 1e-4)
        last["confidence"] = (2 * last["combined"] - 1).abs()
        last["is_area"] = torch.sigmoid(last["area_logit"])
        return outs

    def param_groups(self, lr_dec, lr_enc, layer_decay=0.8, wd=0.05):
        """Decoder at lr_dec; encoder block i at lr_enc * layer_decay**(depth - i) (layer-wise LR decay);
        no weight decay on norms, biases, tokens and positional parameters."""
        depth = len(self.enc.blocks)
        groups = {}
        def add(name, p, lr, scale_key):
            nd = p.ndim == 1 or name.endswith(".bias") or "token" in name or "pos" in name or "queries" in name
            key = (scale_key, nd)
            g = groups.setdefault(key, dict(params=[], lr=lr, weight_decay=0.0 if nd else wd, name=f"{scale_key}{'_nd' if nd else ''}"))
            g["params"].append(p)
        for n, p in self.enc.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("blocks."):
                i = int(n.split(".")[1]) + 1
            elif n.startswith(("norm", "fc_norm", "head")):
                i = depth + 1
            else:
                i = 0   # patch embed, tokens, rope
            add(n, p, lr_enc * layer_decay ** (depth + 1 - i), f"enc{i}")
        for n, p in list(self.pix.named_parameters()) + list(self.dec.named_parameters()):
            add(n, p, lr_dec, "dec")
        for g in groups.values():
            g["base_lr"] = g["lr"]
        return list(groups.values())
