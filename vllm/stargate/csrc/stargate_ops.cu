// Stargate standalone sm_86 CUDA kernels for Qwen 3.8 27B Merlin TP=2 (2x RTX 3090 NV4):
//   4A: head4r_rescore_bf16       - UVA pinned-host BF16 top-K + verbalizer FP32 rescore
//   4B: nv4_ar_add_rmsnorm_qwen35 - Deterministic FP32 1-stage NV4 P2P AllReduce + ResidualAdd + GemmaRMSNorm
//       nv4_allreduce_bf16        - Deterministic FP32 1-stage NV4 P2P AllReduce (M <= 256)
//   4C: lora_shrink_expand_bf16   - Small-batch rank-aware skip-zero sm_86 LoRA shrink+expand
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#define STARGATE_CUDA_CHECK(call)                                                      \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            throw std::runtime_error(std::string("CUDA error: ") +                     \
                                     cudaGetErrorString(err));                         \
        }                                                                              \
    } while (0)

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

// ============================================================================
// 4A: head4r_rescore_bf16 (UVA pinned-host BF16 gather + deterministic FP32 dot)
// ============================================================================
constexpr int HEAD4R_THREADS = 128;  // 4 warps

__global__ void head4r_rescore_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden,     // [N, H]
    const __nv_bfloat16* __restrict__ weight_uva, // [V, H] (UVA host pinned)
    const int64_t* __restrict__ cand_ids,         // [N, C]
    float* __restrict__ out_fp32,                 // [N, C]
    int H,
    int C,
    int64_t V
) {
    const int c = blockIdx.x;
    const int n = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t vid = cand_ids[(int64_t)n * C + c];
    if (vid < 0 || vid >= V) {
        if (tid == 0) out_fp32[(int64_t)n * C + c] = 0.0f;
        return;
    }

    const int vec_len = H >> 3;  // 8 bf16 per int4 (16 bytes)
    const int4* h_vec = reinterpret_cast<const int4*>(hidden + (int64_t)n * H);
    const int4* w_vec = reinterpret_cast<const int4*>(weight_uva + vid * H);

    float acc = 0.0f;
    for (int i = tid; i < vec_len; i += HEAD4R_THREADS) {
        int4 hv = h_vec[i];
        int4 wv = w_vec[i];
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            acc = fmaf(hf.x, wf.x, acc);
            acc = fmaf(hf.y, wf.y, acc);
        }
    }

    // Deterministic fixed-order reduction: warp shuffle -> 4-warp shared sum.
    acc = warp_reduce_sum(acc);
    __shared__ float smem[HEAD4R_THREADS / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        float total = smem[0] + smem[1] + smem[2] + smem[3];
        out_fp32[(int64_t)n * C + c] = total;
    }
}

// ============================================================================
// 4B: Deterministic FP32 1-stage NV4 P2P AllReduce (+ ResidualAdd + GemmaRMSNorm)
// ============================================================================
constexpr int NV4_RING_SLOTS = 4;
constexpr int NV4_THREADS = 256;  // 8 warps

struct NV4Workspace {
    bool initialized = false;
    int rank = 0;
    int max_tokens = 0;
    int hidden_size = 0;
    __nv_bfloat16* local_buf = nullptr;   // [4, max_tokens, hidden_size]
    __nv_bfloat16* peer_buf = nullptr;
    uint32_t* local_flags = nullptr;      // [4, max_tokens]
    uint32_t* peer_flags = nullptr;
    uint32_t* row_seq = nullptr;          // [max_tokens]
    cudaIpcMemHandle_t buf_handle{};
    cudaIpcMemHandle_t flag_handle{};
};

NV4Workspace g_nv4;

__global__ void nv4_ar_add_rmsnorm_qwen35_kernel(
    const __nv_bfloat16* __restrict__ inp,       // [M, H]
    __nv_bfloat16* __restrict__ residual,        // [M, H] in-place updated
    const __nv_bfloat16* __restrict__ weight,    // [H] zero-centered GemmaRMSNorm
    __nv_bfloat16* __restrict__ out,             // [M, H]
    __nv_bfloat16* __restrict__ local_buf,       // [4, max_tokens, H]
    __nv_bfloat16* __restrict__ peer_buf,        // [4, max_tokens, H]
    uint32_t* __restrict__ local_flags,          // [4, max_tokens]
    uint32_t* __restrict__ peer_flags,           // [4, max_tokens]
    uint32_t* __restrict__ row_seq,              // [max_tokens]
    int max_tokens,
    int H,
    float eps,
    int rank
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_len = H >> 3;  // 8 bf16 per int4

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t next_seq = row_seq[m] + 1u;
        row_seq[m] = next_seq;
        s_seq = next_seq;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (NV4_RING_SLOTS - 1));
    const int64_t row_off = ((int64_t)slot * max_tokens + m) * H;
    const int flag_idx = slot * max_tokens + m;

    // 1. Push local partial row directly to peer's ring slot over NV4 P2P.
    const int4* inp_vec = reinterpret_cast<const int4*>(inp + (int64_t)m * H);
    int4* peer_vec = reinterpret_cast<int4*>(peer_buf + row_off);
    for (int i = tid; i < vec_len; i += NV4_THREADS) {
        peer_vec[i] = inp_vec[i];
    }
    __syncthreads();

    // 2. Signal peer & wait for peer's push to land in our local_buf[slot, m].
    if (tid == 0) {
        st_release_sys_u32(peer_flags + flag_idx, seq);
        while (ld_acquire_sys_u32(local_flags + flag_idx) < seq) {
            // NV4 P2P spin (~1-2 us)
        }
    }
    __syncthreads();

    // 3. Deterministic FP32 sum (fixed rank0 + rank1 order) + FP32 residual add + sum of squares.
    const int4* recv_vec = reinterpret_cast<const int4*>(local_buf + row_off);
    int4* res_vec = reinterpret_cast<int4*>(residual + (int64_t)m * H);

    float sq_sum = 0.0f;
    for (int i = tid; i < vec_len; i += NV4_THREADS) {
        int4 lv = inp_vec[i];
        int4 pv = recv_vec[i];
        int4 rv = res_vec[i];
        const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lv);
        const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
        __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 lf = __bfloat1622float2(lp[j]);
            float2 pf = __bfloat1622float2(pp[j]);
            float2 rf = __bfloat1622float2(rp[j]);
            float arx = (rank == 0) ? (lf.x + pf.x) : (pf.x + lf.x);
            float ary = (rank == 0) ? (lf.y + pf.y) : (pf.y + lf.y);
            float new_rx = arx + rf.x;
            float new_ry = ary + rf.y;
            sq_sum = fmaf(new_rx, new_rx, sq_sum);
            sq_sum = fmaf(new_ry, new_ry, sq_sum);
            rp[j] = __floats2bfloat162_rn(new_rx, new_ry);
        }
        res_vec[i] = rv;
    }

    // 4. Deterministic FP32 block reduction for inv_rms.
    sq_sum = warp_reduce_sum(sq_sum);
    __shared__ float smem[NV4_THREADS / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = sq_sum;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < (NV4_THREADS / 32); ++w) {
            total += smem[w];
        }
        s_inv_rms = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();

    // 5. Apply Gemma zero-centered RMSNorm: out = res * inv_rms * (1.0f + w).
    const float inv_rms = s_inv_rms;
    const int4* w_vec = reinterpret_cast<const int4*>(weight);
    int4* out_vec = reinterpret_cast<int4*>(out + (int64_t)m * H);
    for (int i = tid; i < vec_len; i += NV4_THREADS) {
        int4 rv = res_vec[i];
        int4 wv = w_vec[i];
        int4 ov;
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 rf = __bfloat1622float2(rp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            float ox = rf.x * inv_rms * (1.0f + wf.x);
            float oy = rf.y * inv_rms * (1.0f + wf.y);
            op[j] = __floats2bfloat162_rn(ox, oy);
        }
        out_vec[i] = ov;
    }
}

__global__ void nv4_allreduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,       // [M, H]
    __nv_bfloat16* __restrict__ out,             // [M, H]
    __nv_bfloat16* __restrict__ local_buf,
    __nv_bfloat16* __restrict__ peer_buf,
    uint32_t* __restrict__ local_flags,
    uint32_t* __restrict__ peer_flags,
    uint32_t* __restrict__ row_seq,
    int max_tokens,
    int H,
    int rank
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_len = H >> 3;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t next_seq = row_seq[m] + 1u;
        row_seq[m] = next_seq;
        s_seq = next_seq;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (NV4_RING_SLOTS - 1));
    const int64_t row_off = ((int64_t)slot * max_tokens + m) * H;
    const int flag_idx = slot * max_tokens + m;

    const int4* inp_vec = reinterpret_cast<const int4*>(inp + (int64_t)m * H);
    int4* peer_vec = reinterpret_cast<int4*>(peer_buf + row_off);
    for (int i = tid; i < vec_len; i += NV4_THREADS) {
        peer_vec[i] = inp_vec[i];
    }
    __syncthreads();

    if (tid == 0) {
        st_release_sys_u32(peer_flags + flag_idx, seq);
        while (ld_acquire_sys_u32(local_flags + flag_idx) < seq) {
        }
    }
    __syncthreads();

    const int4* recv_vec = reinterpret_cast<const int4*>(local_buf + row_off);
    int4* out_vec = reinterpret_cast<int4*>(out + (int64_t)m * H);
    for (int i = tid; i < vec_len; i += NV4_THREADS) {
        int4 lv = inp_vec[i];
        int4 pv = recv_vec[i];
        int4 ov;
        const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lv);
        const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 lf = __bfloat1622float2(lp[j]);
            float2 pf = __bfloat1622float2(pp[j]);
            float ax = (rank == 0) ? (lf.x + pf.x) : (pf.x + lf.x);
            float ay = (rank == 0) ? (lf.y + pf.y) : (pf.y + lf.y);
            op[j] = __floats2bfloat162_rn(ax, ay);
        }
        out_vec[i] = ov;
    }
}

__global__ void fused_add_gemma_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,       // [M, H]
    __nv_bfloat16* __restrict__ residual,        // [M, H] in-place updated
    const __nv_bfloat16* __restrict__ weight,    // [H] zero-centered GemmaRMSNorm
    __nv_bfloat16* __restrict__ out,             // [M, H]
    int H,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_len = H >> 3;

    const int4* inp_vec = reinterpret_cast<const int4*>(inp + (int64_t)m * H);
    int4* res_vec = reinterpret_cast<int4*>(residual + (int64_t)m * H);

    float sq_sum = 0.0f;
    for (int i = tid; i < vec_len; i += NV4_THREADS) {
        int4 lv = inp_vec[i];
        int4 rv = res_vec[i];
        const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lv);
        __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 lf = __bfloat1622float2(lp[j]);
            float2 rf = __bfloat1622float2(rp[j]);
            float new_rx = lf.x + rf.x;
            float new_ry = lf.y + rf.y;
            sq_sum = fmaf(new_rx, new_rx, sq_sum);
            sq_sum = fmaf(new_ry, new_ry, sq_sum);
            rp[j] = __floats2bfloat162_rn(new_rx, new_ry);
        }
        res_vec[i] = rv;
    }

    sq_sum = warp_reduce_sum(sq_sum);
    __shared__ float smem[NV4_THREADS / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = sq_sum;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < (NV4_THREADS / 32); ++w) {
            total += smem[w];
        }
        s_inv_rms = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const int4* w_vec = reinterpret_cast<const int4*>(weight);
    int4* out_vec = reinterpret_cast<int4*>(out + (int64_t)m * H);
    for (int i = tid; i < vec_len; i += NV4_THREADS) {
        int4 rv = res_vec[i];
        int4 wv = w_vec[i];
        int4 ov;
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 rf = __bfloat1622float2(rp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            op[j] = __floats2bfloat162_rn(
                rf.x * inv_rms * (1.0f + wf.x),
                rf.y * inv_rms * (1.0f + wf.y)
            );
        }
        out_vec[i] = ov;
    }
}

// ============================================================================
// 4C: Fast sm_86 small-batch rank-aware skip-zero LoRA shrink + expand
// ============================================================================
constexpr int LORA_SHRINK_THREADS = 128;  // 4 warps
constexpr int LORA_EXPAND_THREADS = 128;

__global__ void stargate_lora_shrink_sm86_kernel(
    const __nv_bfloat16* __restrict__ x,              // [M, K]
    const int64_t* __restrict__ lora_a_ptrs,          // [S] ptrs to [max_loras, 1, max_rank, K]
    const int32_t* __restrict__ slot_ranks,           // [S * max_loras] actual rank (0 = untargeted!)
    const int64_t* __restrict__ token_lora_indices,   // [M] (-1 = no LoRA)
    float* __restrict__ mid,                          // [S, M, max_rank]
    int K,
    int M,
    int max_loras,
    int max_rank,
    float scale
) {
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    const int s = blockIdx.z;

    const int64_t slot = token_lora_indices[m];
    if (slot < 0 || slot >= max_loras) return;
    const int eff_r = slot_ranks[s * max_loras + static_cast<int>(slot)];
    if (r >= eff_r) return;

    const __nv_bfloat16* a_base = reinterpret_cast<const __nv_bfloat16*>(lora_a_ptrs[s]);
    const __nv_bfloat16* a_row = a_base + (slot * max_rank + r) * K;
    const __nv_bfloat16* x_row = x + (int64_t)m * K;

    const int tid = threadIdx.x;
    const int vec_len = K >> 3;
    const int4* x_vec = reinterpret_cast<const int4*>(x_row);
    const int4* a_vec = reinterpret_cast<const int4*>(a_row);

    float acc = 0.0f;
    for (int i = tid; i < vec_len; i += LORA_SHRINK_THREADS) {
        int4 xv = x_vec[i];
        int4 av = a_vec[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 af = __bfloat1622float2(ap[j]);
            acc = fmaf(xf.x, af.x, acc);
            acc = fmaf(xf.y, af.y, acc);
        }
    }
    // Tail if K not multiple of 8
    for (int k = (vec_len << 3) + tid; k < K; k += LORA_SHRINK_THREADS) {
        acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(a_row[k]), acc);
    }

    acc = warp_reduce_sum(acc);
    __shared__ float smem[LORA_SHRINK_THREADS / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        float total = (smem[0] + smem[1] + smem[2] + smem[3]) * scale;
        mid[((int64_t)s * M + m) * max_rank + r] = total;
    }
}

__global__ void stargate_lora_expand_sm86_kernel(
    __nv_bfloat16* __restrict__ y,                    // [M, N_total] in-place
    const float* __restrict__ mid,                    // [S, M, max_rank]
    const int64_t* __restrict__ lora_b_ptrs,          // [S] ptrs to [max_loras, 1, N_s, max_rank]
    const int32_t* __restrict__ slice_offsets,        // [S]
    const int32_t* __restrict__ slice_widths,         // [S]
    const int32_t* __restrict__ slot_ranks,           // [S * max_loras]
    const int64_t* __restrict__ token_lora_indices,   // [M]
    int N_total,
    int M,
    int S,
    int max_loras,
    int max_rank
) {
    const int col = blockIdx.x * LORA_EXPAND_THREADS + threadIdx.x;
    const int m = blockIdx.y;
    if (col >= N_total) return;

    const int64_t slot = token_lora_indices[m];
    if (slot < 0 || slot >= max_loras) return;

    // Locate owning slice s (S <= 4)
    int s = 0;
    int local_col = col;
    for (int i = 0; i < S; ++i) {
        int off = slice_offsets[i];
        int w = slice_widths[i];
        if (col >= off && col < off + w) {
            s = i;
            local_col = col - off;
            break;
        }
    }

    const int eff_r = slot_ranks[s * max_loras + static_cast<int>(slot)];
    if (eff_r <= 0) return;

    const int w_s = slice_widths[s];
    const __nv_bfloat16* b_base = reinterpret_cast<const __nv_bfloat16*>(lora_b_ptrs[s]);
    const __nv_bfloat16* b_row = b_base + ((slot * w_s + local_col) * max_rank);
    const float* m_row = mid + ((int64_t)s * M + m) * max_rank;

    float acc = 0.0f;
    int r = 0;
    // Unroll 4x for fast FP32 FMA accumulation
    for (; r + 3 < eff_r; r += 4) {
        acc = fmaf(m_row[r],     __bfloat162float(b_row[r]),     acc);
        acc = fmaf(m_row[r + 1], __bfloat162float(b_row[r + 1]), acc);
        acc = fmaf(m_row[r + 2], __bfloat162float(b_row[r + 2]), acc);
        acc = fmaf(m_row[r + 3], __bfloat162float(b_row[r + 3]), acc);
    }
    for (; r < eff_r; ++r) {
        acc = fmaf(m_row[r], __bfloat162float(b_row[r]), acc);
    }

    __nv_bfloat16* y_ptr = y + (int64_t)m * N_total + col;
    *y_ptr = __float2bfloat16(__bfloat162float(*y_ptr) + acc);
}

}  // namespace

// ============================================================================
// PyBind11 / Torch Entry Points
// ============================================================================

void head4r_rescore_bf16(
    torch::Tensor hidden,
    torch::Tensor weight_uva,
    torch::Tensor cand_ids,
    torch::Tensor out_fp32
) {
    TORCH_CHECK(hidden.is_cuda() && hidden.dtype() == torch::kBFloat16);
    TORCH_CHECK(weight_uva.is_cuda() && weight_uva.dtype() == torch::kBFloat16);
    TORCH_CHECK(cand_ids.is_cuda() && cand_ids.dtype() == torch::kInt64);
    TORCH_CHECK(out_fp32.is_cuda() && out_fp32.dtype() == torch::kFloat32);
    const int N = static_cast<int>(hidden.size(0));
    const int H = static_cast<int>(hidden.size(1));
    const int C = static_cast<int>(cand_ids.size(1));
    const int64_t V = weight_uva.size(0);
    TORCH_CHECK(H % 8 == 0, "head4r hidden_size must be divisible by 8");
    if (N == 0 || C == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(C, N);
    head4r_rescore_bf16_kernel<<<grid, HEAD4R_THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight_uva.data_ptr<at::BFloat16>()),
        cand_ids.data_ptr<int64_t>(),
        out_fp32.data_ptr<float>(),
        H, C, V
    );
}

std::tuple<torch::Tensor, torch::Tensor> nv4_ipc_alloc(
    int64_t max_tokens, int64_t hidden_size, int64_t rank
) {
    if (g_nv4.initialized) {
        auto bh = torch::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))}, torch::kUInt8);
        auto fh = torch::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))}, torch::kUInt8);
        std::memcpy(bh.data_ptr<uint8_t>(), &g_nv4.buf_handle, sizeof(cudaIpcMemHandle_t));
        std::memcpy(fh.data_ptr<uint8_t>(), &g_nv4.flag_handle, sizeof(cudaIpcMemHandle_t));
        return {bh, fh};
    }
    g_nv4.rank = static_cast<int>(rank);
    g_nv4.max_tokens = static_cast<int>(max_tokens);
    g_nv4.hidden_size = static_cast<int>(hidden_size);

    size_t buf_bytes = static_cast<size_t>(NV4_RING_SLOTS) * max_tokens * hidden_size * sizeof(__nv_bfloat16);
    size_t flag_bytes = static_cast<size_t>(NV4_RING_SLOTS) * max_tokens * sizeof(uint32_t);
    size_t seq_bytes = static_cast<size_t>(max_tokens) * sizeof(uint32_t);

    STARGATE_CUDA_CHECK(cudaMalloc(&g_nv4.local_buf, buf_bytes));
    STARGATE_CUDA_CHECK(cudaMemset(g_nv4.local_buf, 0, buf_bytes));
    STARGATE_CUDA_CHECK(cudaMalloc(&g_nv4.local_flags, flag_bytes));
    STARGATE_CUDA_CHECK(cudaMemset(g_nv4.local_flags, 0, flag_bytes));
    STARGATE_CUDA_CHECK(cudaMalloc(&g_nv4.row_seq, seq_bytes));
    STARGATE_CUDA_CHECK(cudaMemset(g_nv4.row_seq, 0, seq_bytes));

    STARGATE_CUDA_CHECK(cudaIpcGetMemHandle(&g_nv4.buf_handle, g_nv4.local_buf));
    STARGATE_CUDA_CHECK(cudaIpcGetMemHandle(&g_nv4.flag_handle, g_nv4.local_flags));

    auto bh = torch::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))}, torch::kUInt8);
    auto fh = torch::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))}, torch::kUInt8);
    std::memcpy(bh.data_ptr<uint8_t>(), &g_nv4.buf_handle, sizeof(cudaIpcMemHandle_t));
    std::memcpy(fh.data_ptr<uint8_t>(), &g_nv4.flag_handle, sizeof(cudaIpcMemHandle_t));
    return {bh, fh};
}

void nv4_ipc_connect(torch::Tensor peer_buf_handle, torch::Tensor peer_flag_handle) {
    if (g_nv4.initialized) return;
    TORCH_CHECK(peer_buf_handle.numel() == sizeof(cudaIpcMemHandle_t));
    TORCH_CHECK(peer_flag_handle.numel() == sizeof(cudaIpcMemHandle_t));
    cudaIpcMemHandle_t pbh{}, pfh{};
    std::memcpy(&pbh, peer_buf_handle.data_ptr<uint8_t>(), sizeof(cudaIpcMemHandle_t));
    std::memcpy(&pfh, peer_flag_handle.data_ptr<uint8_t>(), sizeof(cudaIpcMemHandle_t));
    STARGATE_CUDA_CHECK(
        cudaIpcOpenMemHandle(reinterpret_cast<void**>(&g_nv4.peer_buf), pbh, cudaIpcMemLazyEnablePeerAccess)
    );
    STARGATE_CUDA_CHECK(
        cudaIpcOpenMemHandle(reinterpret_cast<void**>(&g_nv4.peer_flags), pfh, cudaIpcMemLazyEnablePeerAccess)
    );
    g_nv4.initialized = true;
}

bool nv4_is_ready() {
    return g_nv4.initialized;
}

void nv4_ar_add_rmsnorm_qwen35(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor out,
    double eps
) {
    TORCH_CHECK(g_nv4.initialized, "NV4 IPC workspace not initialized");
    TORCH_CHECK(inp.is_cuda() && inp.dtype() == torch::kBFloat16);
    TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kBFloat16);
    TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kBFloat16);
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16);
    const int M = static_cast<int>(inp.size(0));
    const int H = static_cast<int>(inp.size(1));
    TORCH_CHECK(M <= g_nv4.max_tokens && H == g_nv4.hidden_size && H % 8 == 0);
    if (M == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    nv4_ar_add_rmsnorm_qwen35_kernel<<<M, NV4_THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        g_nv4.local_buf,
        g_nv4.peer_buf,
        g_nv4.local_flags,
        g_nv4.peer_flags,
        g_nv4.row_seq,
        g_nv4.max_tokens,
        H,
        static_cast<float>(eps),
        g_nv4.rank
    );
}

void nv4_allreduce_bf16(torch::Tensor inp, torch::Tensor out) {
    TORCH_CHECK(g_nv4.initialized, "NV4 IPC workspace not initialized");
    TORCH_CHECK(inp.is_cuda() && inp.dtype() == torch::kBFloat16);
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16);
    const int M = static_cast<int>(inp.size(0));
    const int H = static_cast<int>(inp.size(1));
    TORCH_CHECK(M <= g_nv4.max_tokens && H == g_nv4.hidden_size && H % 8 == 0);
    if (M == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    nv4_allreduce_bf16_kernel<<<M, NV4_THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        g_nv4.local_buf,
        g_nv4.peer_buf,
        g_nv4.local_flags,
        g_nv4.peer_flags,
        g_nv4.row_seq,
        g_nv4.max_tokens,
        H,
        g_nv4.rank
    );
}

void lora_shrink_expand_bf16(
    torch::Tensor y,
    torch::Tensor x,
    torch::Tensor lora_a_ptrs,
    torch::Tensor lora_b_ptrs,
    torch::Tensor slice_offsets,
    torch::Tensor slice_widths,
    torch::Tensor slot_ranks,
    torch::Tensor token_lora_indices,
    torch::Tensor mid_buf,
    double scale,
    int64_t max_loras,
    int64_t max_rank
) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N_total = static_cast<int>(y.size(1));
    const int S = static_cast<int>(lora_a_ptrs.size(0));
    if (M == 0 || S == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 shrink_grid(static_cast<unsigned>(max_rank), static_cast<unsigned>(M), static_cast<unsigned>(S));
    stargate_lora_shrink_sm86_kernel<<<shrink_grid, LORA_SHRINK_THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        lora_a_ptrs.data_ptr<int64_t>(),
        slot_ranks.data_ptr<int32_t>(),
        token_lora_indices.data_ptr<int64_t>(),
        mid_buf.data_ptr<float>(),
        K, M, static_cast<int>(max_loras), static_cast<int>(max_rank),
        static_cast<float>(scale)
    );

    dim3 expand_grid(
        static_cast<unsigned>((N_total + LORA_EXPAND_THREADS - 1) / LORA_EXPAND_THREADS),
        static_cast<unsigned>(M)
    );
    stargate_lora_expand_sm86_kernel<<<expand_grid, LORA_EXPAND_THREADS, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        mid_buf.data_ptr<float>(),
        lora_b_ptrs.data_ptr<int64_t>(),
        slice_offsets.data_ptr<int32_t>(),
        slice_widths.data_ptr<int32_t>(),
        slot_ranks.data_ptr<int32_t>(),
        token_lora_indices.data_ptr<int64_t>(),
        N_total, M, S, static_cast<int>(max_loras), static_cast<int>(max_rank)
    );
}

void fused_add_gemma_rmsnorm_bf16(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor out,
    double eps
) {
    TORCH_CHECK(inp.is_cuda() && inp.dtype() == torch::kBFloat16);
    TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kBFloat16);
    TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kBFloat16);
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16);
    const int M = static_cast<int>(inp.size(0));
    const int H = static_cast<int>(inp.size(1));
    TORCH_CHECK(H % 8 == 0);
    if (M == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    fused_add_gemma_rmsnorm_bf16_kernel<<<M, NV4_THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        H,
        static_cast<float>(eps)
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("head4r_rescore_bf16", &head4r_rescore_bf16, "4A: UVA pinned-host BF16 top-K FP32 rescore");
    m.def("nv4_ipc_alloc", &nv4_ipc_alloc, "4B: Allocate local NV4 IPC ring buffers and export handles");
    m.def("nv4_ipc_connect", &nv4_ipc_connect, "4B: Open peer NV4 IPC handles");
    m.def("nv4_is_ready", &nv4_is_ready, "4B: Whether NV4 IPC workspace is connected");
    m.def("nv4_ar_add_rmsnorm_qwen35", &nv4_ar_add_rmsnorm_qwen35, "4B: Deterministic FP32 NV4 AllReduce + ResidualAdd + GemmaRMSNorm");
    m.def("nv4_allreduce_bf16", &nv4_allreduce_bf16, "4B: Deterministic FP32 NV4 AllReduce");
    m.def("fused_add_gemma_rmsnorm_bf16", &fused_add_gemma_rmsnorm_bf16, "4B: Single-kernel FP32 ResidualAdd + GemmaRMSNorm for M > NV4_MAX_TOKENS");
    m.def("lora_shrink_expand_bf16", &lora_shrink_expand_bf16, "4C: Small-batch rank-aware skip-zero LoRA shrink+expand");
}
