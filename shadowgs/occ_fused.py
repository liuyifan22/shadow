"""One-pass opacity shadow-map stack (CUDA), a drop-in for shadow.render_occupancy_stack.

shadow.render_occupancy_stack renders the K+1 cumulative slices separately (K+1 projections and rasterisations, each
checkpointed above 1.2M Gaussians). Transmittance is a product and so order-independent; this module
projects the Gaussians once with gsplat and, in a single pass over each tile's intersection list,
adds log(1 - alpha) to each Gaussian's slice bin, then prefix-sums the bins (see csrc/occ_fused.cu).
Same alpha rule, front-to-back order and per-slice early stop (T(1-alpha) <= 1e-4) as gsplat's classic
rasteriser, so values and gradients match render_occupancy_stack to float precision.
The extension is compiled on first use with torch.utils.cpp_extension (needs nvcc; set CUDA_HOME and, optionally,
TORCH_CUDA_ARCH_LIST to your GPU's compute capability to shorten the build).
"""
from __future__ import annotations

import math
import os
import sys

import torch
from gsplat.cuda._wrapper import fully_fused_projection, isect_offset_encode, isect_tiles

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        here = os.path.dirname(os.path.abspath(__file__))
        bindir = os.path.dirname(sys.executable)  # ninja lives in the env's bin/
        if bindir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
        build = os.path.join(here, "_ext_build")
        os.makedirs(build, exist_ok=True)
        _EXT = load(name="shadowgs_occ_fused", sources=[os.path.join(here, "csrc", "occ_fused.cu")],
                    extra_cuda_cflags=["-O3", "--use_fast_math"], build_directory=build, verbose=False)
    return _EXT


class _OccFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means2d, conics, opac, bins, K1, res, tile, offsets, flatten_ids):
        occ = _ext().occ_fwd(means2d, conics, opac, bins, K1, res, res, tile, offsets, flatten_ids)
        ctx.save_for_backward(means2d, conics, opac, bins, offsets, flatten_ids, occ)
        ctx.cfg = (K1, res, tile)
        return occ

    @staticmethod
    def backward(ctx, v_occ):
        means2d, conics, opac, bins, offsets, flatten_ids, occ = ctx.saved_tensors
        K1, res, tile = ctx.cfg
        v_m, v_c, v_o = _ext().occ_bwd(means2d, conics, opac, bins, K1, res, res, tile, offsets, flatten_ids, occ,
                                        v_occ.contiguous())
        return v_m, v_c, v_o, None, None, None, None, None, None


def render_occupancy_stack_fused(means, quats, scales, opacities, lc, faces=None, tile_size: int = 16):
    """O[f,k,h,w] = 1 - T(slice distance d_k), shape [len(faces), K+1, res, res] (as render_occupancy_stack)."""
    faces = list(range(lc.n_faces)) if faces is None else faces
    K1 = lc.slices.numel()
    I, res = len(faces), lc.res
    dist = lc.slice_dist(means).detach()
    if lc.near > 0:
        dist = torch.where(dist < lc.near, torch.full_like(dist, float("inf")), dist)
    # slice k holds Gaussians with dist < d_k  <=>  k >= bin, bin = #{k : d_k <= dist}
    bins = torch.searchsorted(lc.slices.detach().contiguous(), dist.contiguous(), right=True)
    idx = torch.nonzero(bins < K1, as_tuple=True)[0]
    if idx.numel() == 0:
        return torch.zeros(I, K1, res, res, device=means.device)
    op = opacities[idx]
    vms, Ks = lc.viewmats[faces], lc.Ks[faces]
    radii, means2d, depths, conics, _ = fully_fused_projection(
        means[idx], None, quats[idx], scales[idx], vms, Ks, res, res, eps2d=0.3, near_plane=1e-3, far_plane=1e10,
        radius_clip=0.0, packed=False, calc_compensations=False, camera_model=lc.camera_model, opacities=op)
    tw = th = math.ceil(res / tile_size)
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, tile_size, tw, th, packed=False, n_images=I)
    offsets = isect_offset_encode(isect_ids, I, tw, th).reshape(I, th, tw)
    opac = op[None].expand(I, -1).contiguous()
    return _OccFn.apply(means2d.contiguous(), conics.contiguous(), opac, bins[idx].int().contiguous(), K1, res,
                        tile_size, offsets.int().contiguous(), flatten_ids.int().contiguous())
