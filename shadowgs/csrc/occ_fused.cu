// One-pass opacity shadow maps ("deep opacity map" style) for shadowgs.
//
// shadow.render_occupancy_stack renders K+1 cumulative slices with stock gsplat: slice k draws every
// Gaussian whose slice distance is < d_k (bin_i = #{k : d_k <= dist_i} <= k) and stores 1 - T.
// This kernel produces all K+1 slices in ONE pass over each tile's intersection list, which gsplat
// sorts front to back by view depth exactly as in the per-slice renders (a slice's list is the
// full list restricted to its Gaussians, in the same order):
//   - per pixel, L[b] accumulates log(1 - alpha_i) of the Gaussians in bin b; slice k's log T is
//     the prefix sum S_k = sum_{b<=k} L[b];
//   - gsplat's early stop is reproduced exactly: slice k stops (excluding the Gaussian that would
//     take it there) once T_k (1 - alpha) <= 1e-4. Because S_k is non-increasing in k, stopped
//     slices always form a suffix [kstar, K]; only S_{kstar-1} must be tracked per Gaussian, and the
//     O(K) bookkeeping happens only at the (at most K+1) stop events of a pixel.
// Same per-pair alpha as gsplat's classic 3DGS rasteriser (alpha = min(0.999, o exp(-sigma)),
// skipped below 1/255 or for sigma < 0), and the same gradient chain (gsplat's backward has no
// gradient through the clamp, nor for Gaussians after a pixel's stop). The backward pass replays
// the forward bookkeeping in the same order to know, for each pair, which slices it entered.
//
// Layout (non-packed gsplat projection, I images = light faces):
//   means2d [I*N,2], conics [I*N,3], opacities [I*N], bins [N] (int32, 0..K1-1),
//   tile_offsets [I,th,tw], flatten_ids [n_isects] (indices into I*N), occ [I,K1,H,W].

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

#define ALPHA_THRESHOLD (1.f / 255.f)
#define LOG_T_MIN (-9.210340371976182f)  // log(1e-4): gsplat stops when T(1 - alpha) <= 1e-4

// One (pixel, Gaussian) step of the slice bookkeeping. Returns the first stopped slice after the
// step (the Gaussian entered slices [b, kstar_after)). FREEZE: write the slices that stop here.
template <int KMAX, bool FREEZE>
__device__ __forceinline__ int occ_step(float (&L)[KMAX], float &S_last, int &kstar, const int b, const float la,
                                        float *occ_pix, const size_t slice_stride) {
    if (b >= kstar) return kstar;  // the Gaussian only belongs to slices that already stopped
    if (S_last + la > LOG_T_MIN) {  // common case: no slice stops
        L[b] += la;
        S_last += la;
        return kstar;
    }
    // some slice in [b, kstar-1] stops: find the first one (S_j non-increasing in j)
    float S = 0.f;
    for (int q = 0; q < b; ++q) S += L[q];
    float S_prev = S;  // S_{newk-1}
    int newk = kstar;
    for (int j = b; j < kstar; ++j) {
        const float Sj = S_prev + L[j];
        if (Sj + la <= LOG_T_MIN) { newk = j; break; }
        S_prev = Sj;
    }
    if (FREEZE) {
        float Sf = S_prev;
        for (int j = newk; j < kstar; ++j) {
            Sf += L[j];
            occ_pix[j * slice_stride] = 1.f - __expf(Sf);
        }
    }
    if (newk > b) {
        L[b] += la;
        S_last = S_prev + la;
    } else {
        S_last = S_prev;
    }
    kstar = newk;
    return kstar;
}

template <int KMAX>
__global__ void occ_fwd_kernel(
    const int I, const int N, const int n_isects, const int K1,
    const float2 *__restrict__ means2d, const float *__restrict__ conics,
    const float *__restrict__ opacities, const int *__restrict__ bins,
    const int W, const int H, const int tile_size, const int tw, const int th,
    const int *__restrict__ tile_offsets, const int *__restrict__ flatten_ids,
    float *__restrict__ occ) {
    auto block = cg::this_thread_block();
    const int image_id = block.group_index().x;
    const int tile_id = block.group_index().y * tw + block.group_index().z;
    const int i = block.group_index().y * tile_size + block.thread_index().y;
    const int j = block.group_index().z * tile_size + block.thread_index().x;
    const float px = (float)j + 0.5f, py = (float)i + 0.5f;
    const bool inside = (i < H && j < W);
    const size_t slice_stride = (size_t)H * W;
    float *occ_pix = occ + (size_t)image_id * K1 * slice_stride + (inside ? i * W + j : 0);

    const int *offs = tile_offsets + image_id * th * tw;
    const int range_start = offs[tile_id];
    const int range_end = (image_id == I - 1 && tile_id == tw * th - 1) ? n_isects : offs[tile_id + 1];
    const int block_size = block.size();
    const int num_batches = (range_end - range_start + block_size - 1) / block_size;

    extern __shared__ int smem[];
    int *bin_batch = smem;
    float3 *xy_opac_batch = reinterpret_cast<float3 *>(&bin_batch[block_size]);
    float3 *conic_batch = &xy_opac_batch[block_size];

    float L[KMAX];
#pragma unroll
    for (int k = 0; k < KMAX; ++k) L[k] = 0.f;
    float S_last = 0.f;              // log T of slice kstar-1
    int kstar = inside ? K1 : 0;     // slices >= kstar have stopped

    const int tr = block.thread_rank();
    for (int b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(kstar == 0) >= block_size) break;  // whole tile stopped
        const int batch_start = range_start + block_size * b;
        const int idx = batch_start + tr;
        if (idx < range_end) {
            const int g = flatten_ids[idx];
            const float2 xy = means2d[g];
            xy_opac_batch[tr] = make_float3(xy.x, xy.y, opacities[g]);
            conic_batch[tr] = make_float3(conics[3 * g], conics[3 * g + 1], conics[3 * g + 2]);
            bin_batch[tr] = bins[g % N];
        }
        block.sync();
        const int batch_size = min(block_size, range_end - batch_start);
        for (int t = 0; t < batch_size && kstar > 0; ++t) {
            const float3 c = conic_batch[t];
            const float3 xo = xy_opac_batch[t];
            const float dx = xo.x - px, dy = xo.y - py;
            const float sigma = 0.5f * (c.x * dx * dx + c.z * dy * dy) + c.y * dx * dy;
            const float alpha = fminf(0.999f, xo.z * __expf(-sigma));
            if (sigma < 0.f || alpha < ALPHA_THRESHOLD) continue;
            occ_step<KMAX, true>(L, S_last, kstar, bin_batch[t], __logf(1.f - alpha), occ_pix, slice_stride);
        }
    }
    if (!inside) return;
    float S = 0.f;
    for (int k = 0; k < kstar; ++k) {
        S += L[k];
        occ_pix[k * slice_stride] = 1.f - __expf(S);
    }
}

template <int KMAX>
__global__ void occ_bwd_kernel(
    const int I, const int N, const int n_isects, const int K1,
    const float2 *__restrict__ means2d, const float *__restrict__ conics,
    const float *__restrict__ opacities, const int *__restrict__ bins,
    const int W, const int H, const int tile_size, const int tw, const int th,
    const int *__restrict__ tile_offsets, const int *__restrict__ flatten_ids,
    const float *__restrict__ occ, const float *__restrict__ v_occ,
    float2 *__restrict__ v_means2d, float *__restrict__ v_conics, float *__restrict__ v_opacities) {
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);
    const int image_id = block.group_index().x;
    const int tile_id = block.group_index().y * tw + block.group_index().z;
    const int i = block.group_index().y * tile_size + block.thread_index().y;
    const int j = block.group_index().z * tile_size + block.thread_index().x;
    const float px = (float)j + 0.5f, py = (float)i + 0.5f;
    const bool inside = (i < H && j < W);
    const size_t slice_stride = (size_t)H * W;
    const size_t pix0 = (size_t)image_id * K1 * slice_stride + (inside ? i * W + j : 0);

    const int *offs = tile_offsets + image_id * th * tw;
    const int range_start = offs[tile_id];
    const int range_end = (image_id == I - 1 && tile_id == tw * th - 1) ? n_isects : offs[tile_id + 1];
    const int block_size = block.size();
    const int num_batches = (range_end - range_start + block_size - 1) / block_size;

    extern __shared__ int smem[];
    int *id_batch = smem;
    int *bin_batch = &id_batch[block_size];
    float3 *xy_opac_batch = reinterpret_cast<float3 *>(&bin_batch[block_size]);
    float3 *conic_batch = &xy_opac_batch[block_size];

    // G[b] = sum_{k >= b} dLoss/dS_k,  dLoss/dS_k = -v_occ_k * T_k (T_k = 1 - occ_k: final, possibly stopped)
    float G[KMAX + 1];
#pragma unroll
    for (int k = 0; k <= KMAX; ++k) G[k] = 0.f;
    bool any_grad = false;
    if (inside) {
        float run = 0.f;
        for (int k = K1 - 1; k >= 0; --k) {
            const size_t o = pix0 + k * slice_stride;
            run -= v_occ[o] * (1.f - occ[o]);
            G[k] = run;
            any_grad |= (run != 0.f);
        }
    }
    if (__syncthreads_count(inside && any_grad) == 0) return;  // whole tile has zero upstream gradient

    float L[KMAX];
#pragma unroll
    for (int k = 0; k < KMAX; ++k) L[k] = 0.f;
    float S_last = 0.f;
    int kstar = (inside && any_grad) ? K1 : 0;

    const int tr = block.thread_rank();
    for (int b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(kstar == 0) >= block_size) break;
        const int batch_start = range_start + block_size * b;
        const int idx = batch_start + tr;
        if (idx < range_end) {
            const int g = flatten_ids[idx];
            id_batch[tr] = g;
            const float2 xy = means2d[g];
            xy_opac_batch[tr] = make_float3(xy.x, xy.y, opacities[g]);
            conic_batch[tr] = make_float3(conics[3 * g], conics[3 * g + 1], conics[3 * g + 2]);
            bin_batch[tr] = bins[g % N];
        }
        block.sync();
        const int batch_size = min(block_size, range_end - batch_start);
        for (int t = 0; t < batch_size; ++t) {
            bool valid = kstar > 0;
            float3 c, xo;
            float dx = 0.f, dy = 0.f, vis = 0.f, alpha = 0.f;
            int bb = 0, kafter = 0;
            if (valid) {
                c = conic_batch[t];
                xo = xy_opac_batch[t];
                dx = xo.x - px; dy = xo.y - py;
                const float sigma = 0.5f * (c.x * dx * dx + c.z * dy * dy) + c.y * dx * dy;
                vis = __expf(-sigma);
                alpha = fminf(0.999f, xo.z * vis);
                if (sigma < 0.f || alpha < ALPHA_THRESHOLD) valid = false;
            }
            if (valid) {
                bb = bin_batch[t];
                kafter = occ_step<KMAX, false>(L, S_last, kstar, bb, __logf(1.f - alpha), nullptr, 0);
                valid = bb < kafter;  // entered slices [bb, kafter)
            }
            if (!warp.any(valid)) continue;
            float vcx = 0.f, vcy = 0.f, vcz = 0.f, vx = 0.f, vy = 0.f, vo = 0.f;
            if (valid && xo.z * vis <= 0.999f) {
                // each entered slice k: S_k += log(1 - alpha)  =>  dLoss/dalpha = -(G[bb] - G[kafter]) / (1 - alpha)
                const float v_alpha = -(G[bb] - G[kafter]) / (1.f - alpha);
                const float v_sigma = -xo.z * vis * v_alpha;
                vcx = 0.5f * v_sigma * dx * dx;
                vcy = v_sigma * dx * dy;
                vcz = 0.5f * v_sigma * dy * dy;
                vx = v_sigma * (c.x * dx + c.y * dy);
                vy = v_sigma * (c.y * dx + c.z * dy);
                vo = vis * v_alpha;
            }
            vcx = cg::reduce(warp, vcx, cg::plus<float>());
            vcy = cg::reduce(warp, vcy, cg::plus<float>());
            vcz = cg::reduce(warp, vcz, cg::plus<float>());
            vx = cg::reduce(warp, vx, cg::plus<float>());
            vy = cg::reduce(warp, vy, cg::plus<float>());
            vo = cg::reduce(warp, vo, cg::plus<float>());
            if (warp.thread_rank() == 0) {
                const int g = id_batch[t];
                atomicAdd(v_conics + 3 * g, vcx);
                atomicAdd(v_conics + 3 * g + 1, vcy);
                atomicAdd(v_conics + 3 * g + 2, vcz);
                atomicAdd(&v_means2d[g].x, vx);
                atomicAdd(&v_means2d[g].y, vy);
                atomicAdd(v_opacities + g, vo);
            }
        }
    }
}

#define DISPATCH_K(K1, KERNEL, GRID, THREADS, SH, STREAM, ...)                          \
    if (K1 <= 17) KERNEL<17><<<GRID, THREADS, SH, STREAM>>>(__VA_ARGS__);             \
    else if (K1 <= 33) KERNEL<33><<<GRID, THREADS, SH, STREAM>>>(__VA_ARGS__);        \
    else if (K1 <= 65) KERNEL<65><<<GRID, THREADS, SH, STREAM>>>(__VA_ARGS__);        \
    else if (K1 <= 129) KERNEL<129><<<GRID, THREADS, SH, STREAM>>>(__VA_ARGS__);      \
    else TORCH_CHECK(false, "occ_fused: at most 129 slices");

torch::Tensor occ_fwd(torch::Tensor means2d, torch::Tensor conics, torch::Tensor opacities, torch::Tensor bins,
                      int64_t K1, int64_t W, int64_t H, int64_t tile_size,
                      torch::Tensor tile_offsets, torch::Tensor flatten_ids) {
    const int I = means2d.size(0), N = means2d.size(1);
    const int th = tile_offsets.size(1), tw = tile_offsets.size(2);
    const int n_isects = flatten_ids.size(0);
    auto occ = torch::zeros({I, K1, H, W}, means2d.options());
    if (n_isects == 0) return occ;
    dim3 threads(tile_size, tile_size, 1), grid(I, th, tw);
    const size_t sh = tile_size * tile_size * (sizeof(int) + 2 * sizeof(float3));
    auto stream = at::cuda::getCurrentCUDAStream();
    DISPATCH_K(K1, occ_fwd_kernel, grid, threads, sh, stream,
        I, N, n_isects, (int)K1, (const float2 *)means2d.data_ptr<float>(), conics.data_ptr<float>(),
        opacities.data_ptr<float>(), bins.data_ptr<int>(), (int)W, (int)H, (int)tile_size, tw, th,
        tile_offsets.data_ptr<int>(), flatten_ids.data_ptr<int>(), occ.data_ptr<float>());
    return occ;
}

std::vector<torch::Tensor> occ_bwd(torch::Tensor means2d, torch::Tensor conics, torch::Tensor opacities,
                                   torch::Tensor bins, int64_t K1, int64_t W, int64_t H, int64_t tile_size,
                                   torch::Tensor tile_offsets, torch::Tensor flatten_ids, torch::Tensor occ,
                                   torch::Tensor v_occ) {
    const int I = means2d.size(0), N = means2d.size(1);
    const int th = tile_offsets.size(1), tw = tile_offsets.size(2);
    const int n_isects = flatten_ids.size(0);
    auto v_means2d = torch::zeros_like(means2d);
    auto v_conics = torch::zeros_like(conics);
    auto v_opac = torch::zeros_like(opacities);
    if (n_isects == 0) return {v_means2d, v_conics, v_opac};
    dim3 threads(tile_size, tile_size, 1), grid(I, th, tw);
    const size_t sh = tile_size * tile_size * (2 * sizeof(int) + 2 * sizeof(float3));
    auto stream = at::cuda::getCurrentCUDAStream();
    DISPATCH_K(K1, occ_bwd_kernel, grid, threads, sh, stream,
        I, N, n_isects, (int)K1, (const float2 *)means2d.data_ptr<float>(), conics.data_ptr<float>(),
        opacities.data_ptr<float>(), bins.data_ptr<int>(), (int)W, (int)H, (int)tile_size, tw, th,
        tile_offsets.data_ptr<int>(), flatten_ids.data_ptr<int>(), occ.data_ptr<float>(), v_occ.data_ptr<float>(),
        (float2 *)v_means2d.data_ptr<float>(), v_conics.data_ptr<float>(), v_opac.data_ptr<float>());
    return {v_means2d, v_conics, v_opac};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("occ_fwd", &occ_fwd, "one-pass opacity shadow map stack (forward)");
    m.def("occ_bwd", &occ_bwd, "one-pass opacity shadow map stack (backward)");
}
