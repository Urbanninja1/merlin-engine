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
#include <cstring>
#include <stdexcept>
#include <string>

#include "cpu_cold_moe_abi.h"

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
constexpr int NV4_RING_SLOTS = 8;
constexpr int NV4_THREADS = 256;  // 8 warps

struct NV4Workspace {
    bool initialized = false;
    int rank = 0;          // local rank inside NV4 pair (0 or 1)
    int max_tokens = 0;
    int hidden_size = 0;
    __nv_bfloat16* local_buf = nullptr;   // [NV4_RING_SLOTS, max_tokens, hidden_size]
    __nv_bfloat16* peer_buf = nullptr;
    uint32_t* local_flags = nullptr;      // [NV4_RING_SLOTS, max_tokens]
    uint32_t* peer_flags = nullptr;
    uint32_t* row_seq = nullptr;          // [max_tokens]
    cudaIpcMemHandle_t buf_handle{};
    cudaIpcMemHandle_t flag_handle{};
    // Hierarchical TP=4 (2 x NV4 pairs + pinned UVA cross-pair host ring):
    bool tp4_initialized = false;
    int pair_id = 0;                      // 0 or 1
    void* host_shm_ptr = nullptr;
    float* host_pair_buf = nullptr;       // [NV4_RING_SLOTS, 2, max_tokens, hidden_size]
    uint32_t* host_pair_flags = nullptr;  // [NV4_RING_SLOTS, 2, max_tokens]
};

NV4Workspace g_nv4;

__global__ void nv4_ar_add_rmsnorm_qwen35_kernel(
    const __nv_bfloat16* __restrict__ inp,       // [M, H]
    __nv_bfloat16* __restrict__ residual,        // [M, H] in-place updated
    const __nv_bfloat16* __restrict__ weight,    // [H] RMSNorm / GemmaRMSNorm
    __nv_bfloat16* __restrict__ out,             // [M, H]
    __nv_bfloat16* __restrict__ local_buf,       // [NV4_RING_SLOTS, max_tokens, H]
    __nv_bfloat16* __restrict__ peer_buf,        // [NV4_RING_SLOTS, max_tokens, H]
    uint32_t* __restrict__ local_flags,          // [NV4_RING_SLOTS, max_tokens]
    uint32_t* __restrict__ peer_flags,           // [NV4_RING_SLOTS, max_tokens]
    uint32_t* __restrict__ row_seq,              // [max_tokens]
    int max_tokens,
    int H,
    float eps,
    int rank,
    float weight_bias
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

    // 5. Apply RMSNorm (weight_bias=0) or Gemma zero-centered RMSNorm (weight_bias=1).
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
            float ox = rf.x * inv_rms * (weight_bias + wf.x);
            float oy = rf.y * inv_rms * (weight_bias + wf.y);
            op[j] = __floats2bfloat162_rn(ox, oy);
        }
        out_vec[i] = ov;
    }
}

__global__ void nv4_tp4_ar_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ inp,       // [M, H]
    __nv_bfloat16* __restrict__ residual,        // [M, H] in-place updated
    const __nv_bfloat16* __restrict__ weight,    // [H]
    __nv_bfloat16* __restrict__ out,             // [M, H]
    __nv_bfloat16* __restrict__ local_buf,
    __nv_bfloat16* __restrict__ peer_buf,
    uint32_t* __restrict__ local_flags,
    uint32_t* __restrict__ peer_flags,
    float* __restrict__ host_pair_buf,           // [NV4_RING_SLOTS, 2, max_tokens, H]
    uint32_t* __restrict__ host_pair_flags,      // [NV4_RING_SLOTS, 2, max_tokens]
    uint32_t* __restrict__ row_seq,
    int max_tokens,
    int H,
    float eps,
    int local_rank,
    int pair_id,
    float weight_bias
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

    // Stage 1: Direct NV4 P2P exchange inside each NVLink pair (~1-2 us).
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

    // Stage 2: Pair leader (local_rank == 0) publishes deterministic FP32 pair sum to UVA host ring.
    const int4* recv_vec = reinterpret_cast<const int4*>(local_buf + row_off);
    const int64_t my_host_off = (((int64_t)slot * 2 + pair_id) * max_tokens + m) * H;
    const int64_t other_host_off = (((int64_t)slot * 2 + (1 - pair_id)) * max_tokens + m) * H;
    const int my_host_flag = (slot * 2 + pair_id) * max_tokens + m;
    const int other_host_flag = (slot * 2 + (1 - pair_id)) * max_tokens + m;

    if (local_rank == 0) {
        float4* dst_f4 = reinterpret_cast<float4*>(host_pair_buf + my_host_off);
        for (int i = tid; i < vec_len; i += NV4_THREADS) {
            int4 lv = inp_vec[i];
            int4 pv = recv_vec[i];
            const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lv);
            const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
            float2 a0 = __bfloat1622float2(lp[0]), b0 = __bfloat1622float2(pp[0]);
            float2 a1 = __bfloat1622float2(lp[1]), b1 = __bfloat1622float2(pp[1]);
            float2 a2 = __bfloat1622float2(lp[2]), b2 = __bfloat1622float2(pp[2]);
            float2 a3 = __bfloat1622float2(lp[3]), b3 = __bfloat1622float2(pp[3]);
            dst_f4[i * 2 + 0] = make_float4(a0.x + b0.x, a0.y + b0.y, a1.x + b1.x, a1.y + b1.y);
            dst_f4[i * 2 + 1] = make_float4(a2.x + b2.x, a2.y + b2.y, a3.x + b3.x, a3.y + b3.y);
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(host_pair_flags + my_host_flag, seq);
        }
    }

    // Stage 3: All 4 ranks wait for the other pair's sum, reduce in fixed pair0 + pair1 order,
    // and fuse ResidualAdd + RMSNorm/GemmaRMSNorm.
    if (tid == 0) {
        while (ld_acquire_sys_u32(host_pair_flags + other_host_flag) < seq) {
        }
    }
    __syncthreads();

    const float4* other_f4 = reinterpret_cast<const float4*>(host_pair_buf + other_host_off);
    int4* res_vec = reinterpret_cast<int4*>(residual + (int64_t)m * H);
    float sq_sum = 0.0f;
    for (int i = tid; i < vec_len; i += NV4_THREADS) {
        int4 lv = inp_vec[i];
        int4 pv = recv_vec[i];
        int4 rv = res_vec[i];
        float4 o0 = other_f4[i * 2 + 0];
        float4 o1 = other_f4[i * 2 + 1];
        const float other_arr[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
        const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lv);
        const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
        __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 lf = __bfloat1622float2(lp[j]);
            float2 pf = __bfloat1622float2(pp[j]);
            float2 rf = __bfloat1622float2(rp[j]);
            float px = (local_rank == 0) ? (lf.x + pf.x) : (pf.x + lf.x);
            float py = (local_rank == 0) ? (lf.y + pf.y) : (pf.y + lf.y);
            float ox_other = other_arr[j * 2 + 0];
            float oy_other = other_arr[j * 2 + 1];
            float arx = (pair_id == 0) ? (px + ox_other) : (ox_other + px);
            float ary = (pair_id == 0) ? (py + oy_other) : (oy_other + py);
            float new_rx = arx + rf.x;
            float new_ry = ary + rf.y;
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
                rf.x * inv_rms * (weight_bias + wf.x),
                rf.y * inv_rms * (weight_bias + wf.y)
            );
        }
        out_vec[i] = ov;
    }
}

__global__ void nv4_tp4_allreduce_fp32_kernel(
    const float* __restrict__ inp,
    float* __restrict__ out,
    float* __restrict__ local_buf_f32,
    float* __restrict__ peer_buf_f32,
    uint32_t* __restrict__ local_flags,
    uint32_t* __restrict__ peer_flags,
    float* __restrict__ host_pair_buf,
    uint32_t* __restrict__ host_pair_flags,
    uint32_t* __restrict__ row_seq,
    int max_tokens,
    int stride_f32,
    int H_host,
    int C,
    int local_rank,
    int pair_id
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t next_seq = row_seq[m] + 1u;
        row_seq[m] = next_seq;
        s_seq = next_seq;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (NV4_RING_SLOTS - 1));
    const int64_t row_off = ((int64_t)slot * max_tokens + m) * stride_f32;
    const int flag_idx = slot * max_tokens + m;

    const float* inp_row = inp + (int64_t)m * C;
    float* peer_row = peer_buf_f32 + row_off;
    for (int i = tid; i < C; i += NV4_THREADS) {
        peer_row[i] = inp_row[i];
    }
    __syncthreads();

    if (tid == 0) {
        st_release_sys_u32(peer_flags + flag_idx, seq);
        while (ld_acquire_sys_u32(local_flags + flag_idx) < seq) {
        }
    }
    __syncthreads();

    const float* recv_row = local_buf_f32 + row_off;
    const int64_t my_host_off = (((int64_t)slot * 2 + pair_id) * max_tokens + m) * H_host;
    const int64_t other_host_off = (((int64_t)slot * 2 + (1 - pair_id)) * max_tokens + m) * H_host;
    const int my_host_flag = (slot * 2 + pair_id) * max_tokens + m;
    const int other_host_flag = (slot * 2 + (1 - pair_id)) * max_tokens + m;

    if (local_rank == 0) {
        float* dst = host_pair_buf + my_host_off;
        for (int i = tid; i < C; i += NV4_THREADS) {
            dst[i] = inp_row[i] + recv_row[i];
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(host_pair_flags + my_host_flag, seq);
        }
    }

    if (tid == 0) {
        while (ld_acquire_sys_u32(host_pair_flags + other_host_flag) < seq) {
        }
    }
    __syncthreads();

    const float* other_row = host_pair_buf + other_host_off;
    float* out_row = out + (int64_t)m * C;
    for (int i = tid; i < C; i += NV4_THREADS) {
        float my_pair = (local_rank == 0) ? (inp_row[i] + recv_row[i]) : (recv_row[i] + inp_row[i]);
        float other_pair = other_row[i];
        out_row[i] = (pair_id == 0) ? (my_pair + other_pair) : (other_pair + my_pair);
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

__global__ void nv4_allreduce_fp32_kernel(
    const float* __restrict__ inp,       // [M, C]
    float* __restrict__ out,             // [M, C]
    float* __restrict__ local_buf_f32,   // reinterpreted NV4 ring [RING, max_tokens, H/2]
    float* __restrict__ peer_buf_f32,
    uint32_t* __restrict__ local_flags,
    uint32_t* __restrict__ peer_flags,
    uint32_t* __restrict__ row_seq,
    int max_tokens,
    int stride_f32,
    int C,
    int rank
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t next_seq = row_seq[m] + 1u;
        row_seq[m] = next_seq;
        s_seq = next_seq;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (NV4_RING_SLOTS - 1));
    const int64_t row_off = ((int64_t)slot * max_tokens + m) * stride_f32;
    const int flag_idx = slot * max_tokens + m;

    const float* inp_row = inp + (int64_t)m * C;
    float* peer_row = peer_buf_f32 + row_off;
    for (int i = tid; i < C; i += NV4_THREADS) {
        peer_row[i] = inp_row[i];
    }
    __syncthreads();

    if (tid == 0) {
        st_release_sys_u32(peer_flags + flag_idx, seq);
        while (ld_acquire_sys_u32(local_flags + flag_idx) < seq) {
        }
    }
    __syncthreads();

    const float* recv_row = local_buf_f32 + row_off;
    float* out_row = out + (int64_t)m * C;
    for (int i = tid; i < C; i += NV4_THREADS) {
        float lv = inp_row[i];
        float pv = recv_row[i];
        out_row[i] = (rank == 0) ? (lv + pv) : (pv + lv);
    }
}

__global__ void fused_add_gemma_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,       // [M, H]
    __nv_bfloat16* __restrict__ residual,        // [M, H] in-place updated
    const __nv_bfloat16* __restrict__ weight,    // [H] RMSNorm / GemmaRMSNorm
    __nv_bfloat16* __restrict__ out,             // [M, H]
    int H,
    float eps,
    float weight_bias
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
                rf.x * inv_rms * (weight_bias + wf.x),
                rf.y * inv_rms * (weight_bias + wf.y)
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

void nv4_tp4_host_connect(uint64_t host_ptr_u64, int64_t total_bytes, int64_t pair_id) {
    if (g_nv4.tp4_initialized) return;
    TORCH_CHECK(g_nv4.initialized, "NV4 IPC workspace must be initialized before TP4 host connect");
    void* host_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(host_ptr_u64));
    TORCH_CHECK(host_ptr != nullptr && total_bytes > 0);
    const size_t buf_bytes =
        static_cast<size_t>(NV4_RING_SLOTS) * 2 * g_nv4.max_tokens * g_nv4.hidden_size * sizeof(float);
    const size_t flags_off = (buf_bytes + 255u) & ~static_cast<size_t>(255u);
    const size_t flag_bytes =
        static_cast<size_t>(NV4_RING_SLOTS) * 2 * g_nv4.max_tokens * sizeof(uint32_t);
    TORCH_CHECK(static_cast<size_t>(total_bytes) >= flags_off + flag_bytes);

    STARGATE_CUDA_CHECK(cudaHostRegister(host_ptr, static_cast<size_t>(total_bytes), cudaHostRegisterMapped));
    void* dev_ptr = nullptr;
    STARGATE_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0));
    g_nv4.host_shm_ptr = host_ptr;
    g_nv4.host_pair_buf = reinterpret_cast<float*>(dev_ptr);
    g_nv4.host_pair_flags = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(dev_ptr) + flags_off);
    g_nv4.pair_id = static_cast<int>(pair_id);
    g_nv4.tp4_initialized = true;
}

bool nv4_tp4_is_ready() {
    return g_nv4.initialized && g_nv4.tp4_initialized;
}

int64_t nv4_tp4_required_shm_bytes(int64_t max_tokens, int64_t hidden_size) {
    const size_t buf_bytes =
        static_cast<size_t>(NV4_RING_SLOTS) * 2 * max_tokens * hidden_size * sizeof(float);
    const size_t flags_off = (buf_bytes + 255u) & ~static_cast<size_t>(255u);
    const size_t flag_bytes =
        static_cast<size_t>(NV4_RING_SLOTS) * 2 * max_tokens * sizeof(uint32_t);
    return static_cast<int64_t>(flags_off + flag_bytes + 256u);
}

static void _launch_nv4_ar_add_rmsnorm(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    float weight_bias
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
    if (g_nv4.tp4_initialized) {
        nv4_tp4_ar_add_rmsnorm_kernel<<<M, NV4_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            g_nv4.local_buf,
            g_nv4.peer_buf,
            g_nv4.local_flags,
            g_nv4.peer_flags,
            g_nv4.host_pair_buf,
            g_nv4.host_pair_flags,
            g_nv4.row_seq,
            g_nv4.max_tokens,
            H,
            static_cast<float>(eps),
            g_nv4.rank,
            g_nv4.pair_id,
            weight_bias
        );
    } else {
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
            g_nv4.rank,
            weight_bias
        );
    }
}

void nv4_ar_add_rmsnorm_qwen35(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor out,
    double eps
) {
    _launch_nv4_ar_add_rmsnorm(inp, residual, weight, out, eps, 1.0f);
}

void nv4_ar_add_rmsnorm_std(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor out,
    double eps
) {
    _launch_nv4_ar_add_rmsnorm(inp, residual, weight, out, eps, 0.0f);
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

void nv4_allreduce_fp32(torch::Tensor inp, torch::Tensor out) {
    TORCH_CHECK(g_nv4.initialized, "NV4 IPC workspace not initialized");
    TORCH_CHECK(inp.is_cuda() && inp.dtype() == torch::kFloat32);
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat32);
    const int M = static_cast<int>(inp.size(0));
    const int C = static_cast<int>(inp.size(1));
    const int stride_f32 = g_nv4.hidden_size / 2;
    TORCH_CHECK(M <= g_nv4.max_tokens && C <= stride_f32);
    if (M == 0 || C == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (g_nv4.tp4_initialized) {
        nv4_tp4_allreduce_fp32_kernel<<<M, NV4_THREADS, 0, stream>>>(
            inp.data_ptr<float>(),
            out.data_ptr<float>(),
            reinterpret_cast<float*>(g_nv4.local_buf),
            reinterpret_cast<float*>(g_nv4.peer_buf),
            g_nv4.local_flags,
            g_nv4.peer_flags,
            g_nv4.host_pair_buf,
            g_nv4.host_pair_flags,
            g_nv4.row_seq,
            g_nv4.max_tokens,
            stride_f32,
            g_nv4.hidden_size,
            C,
            g_nv4.rank,
            g_nv4.pair_id
        );
    } else {
        nv4_allreduce_fp32_kernel<<<M, NV4_THREADS, 0, stream>>>(
            inp.data_ptr<float>(),
            out.data_ptr<float>(),
            reinterpret_cast<float*>(g_nv4.local_buf),
            reinterpret_cast<float*>(g_nv4.peer_buf),
            g_nv4.local_flags,
            g_nv4.peer_flags,
            g_nv4.row_seq,
            g_nv4.max_tokens,
            stride_f32,
            C,
            g_nv4.rank
        );
    }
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

static void _launch_fused_add_rmsnorm_bf16(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    float weight_bias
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
        static_cast<float>(eps),
        weight_bias
    );
}

void fused_add_gemma_rmsnorm_bf16(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor out,
    double eps
) {
    _launch_fused_add_rmsnorm_bf16(inp, residual, weight, out, eps, 1.0f);
}

void fused_add_rmsnorm_bf16(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor out,
    double eps
) {
    _launch_fused_add_rmsnorm_bf16(inp, residual, weight, out, eps, 0.0f);
}

// -----------------------------------------------------------------------------
// 5. Async-safe GPU Suffix Draft Override (zero CPU-GPU sync, works on UVA all_token_ids)
//    Scans the recent history window of each active request for the most recent exact
//    `min_match`-token suffix match and writes up to `num_spec_tokens` continuation
//    tokens directly into `draft_tokens[req_idx, :]` on GPU.
// -----------------------------------------------------------------------------

__global__ void gpu_suffix_override_kernel(
    const int32_t* __restrict__ all_token_ids,  // [max_reqs, max_model_len] (UVA or GPU)
    const int32_t* __restrict__ total_len,      // [max_reqs]
    const int32_t* __restrict__ idx_mapping,    // [num_reqs]
    int64_t* __restrict__ draft_tokens,         // [max_reqs, draft_stride]
    int64_t max_model_len,
    int draft_stride,
    int num_spec_tokens,
    int min_match,
    int max_window
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int req_idx = idx_mapping[b];
    const int L = total_len[req_idx];
    if (L < min_match + 3 || num_spec_tokens <= 0) return;

    const int32_t* row = all_token_ids + (int64_t)req_idx * max_model_len;
    const int search_start = (L - max_window > min_match) ? (L - max_window) : min_match;
    // Candidate match end `pos` (inclusive) must leave >= 2 continuation tokens before L-1.
    const int search_end = L - 3;
    if (search_end < search_start) return;

    // Cache the last `min_match` tokens in shared memory (at most 16).
    __shared__ int32_t s_pat[16];
    if (tid < min_match) {
        s_pat[tid] = row[L - min_match + tid];
    }
    __syncthreads();

    int best_pos = -1;
    for (int pos = search_end - tid; pos >= search_start; pos -= blockDim.x) {
        if (row[pos] == s_pat[min_match - 1]) {
            bool ok = true;
            #pragma unroll 8
            for (int j = 0; j < min_match - 1; ++j) {
                if (row[pos - (min_match - 1) + j] != s_pat[j]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                best_pos = pos;
                break;  // scanning descending -> first hit per thread is its latest match
            }
        }
    }

    // Deterministic max reduction across threads -> identical on TP0 and TP1.
    __shared__ int s_best[256];
    s_best[tid] = best_pos;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_best[tid + stride] > s_best[tid]) {
            s_best[tid] = s_best[tid + stride];
        }
        __syncthreads();
    }

    const int match_pos = s_best[0];
    if (match_pos < 0) return;

    // Available continuation tokens strictly before current end L (match_pos+1 .. L-1).
    const int avail = L - 1 - match_pos;
    if (avail < 2) return;
    if (tid < num_spec_tokens) {
        int64_t* dst = draft_tokens + (int64_t)req_idx * draft_stride;
        if (tid < avail) {
            dst[tid] = static_cast<int64_t>(row[match_pos + 1 + tid]);
        }
    }
}

void gpu_suffix_override_i32(
    torch::Tensor all_token_ids,
    torch::Tensor total_len,
    torch::Tensor idx_mapping,
    torch::Tensor draft_tokens,
    int64_t num_spec_tokens,
    int64_t min_match,
    int64_t max_window
) {
    const int num_reqs = static_cast<int>(idx_mapping.size(0));
    if (num_reqs == 0 || num_spec_tokens <= 0) return;
    TORCH_CHECK(min_match >= 2 && min_match <= 16);
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.dtype() == torch::kInt64);
    TORCH_CHECK(total_len.is_cuda() && total_len.dtype() == torch::kInt32);
    TORCH_CHECK(idx_mapping.is_cuda() && idx_mapping.dtype() == torch::kInt32);
    const int64_t max_model_len = all_token_ids.size(1);
    const int draft_stride = static_cast<int>(draft_tokens.size(1));
    const int k_eff = static_cast<int>(num_spec_tokens < draft_stride ? num_spec_tokens : draft_stride);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    gpu_suffix_override_kernel<<<num_reqs, 256, 0, stream>>>(
        all_token_ids.data_ptr<int32_t>(),
        total_len.data_ptr<int32_t>(),
        idx_mapping.data_ptr<int32_t>(),
        draft_tokens.data_ptr<int64_t>(),
        max_model_len,
        draft_stride,
        k_eff,
        static_cast<int>(min_match),
        static_cast<int>(max_window)
    );
}

// ============================================================================
// Section 6: Stage 2 CPU Cold-Expert Pack / HostFunc / Scatter CUDA Glue
// ============================================================================

struct ColdStaging {
    stargate::cold::ColdHeader* h_header = nullptr;
    stargate::cold::ColdHeader* d_header = nullptr;
    stargate::cold::ColdPairMeta* h_meta = nullptr;
    stargate::cold::ColdPairMeta* d_meta = nullptr;
    uint16_t* h_cold_x = nullptr;
    uint16_t* d_cold_x = nullptr;
    uint16_t* h_cold_out = nullptr;
    uint16_t* d_cold_out = nullptr;
    stargate::cold::ColdDoorbell* h_doorbell = nullptr;
    stargate::cold::ColdDoorbell* d_doorbell = nullptr;
    stargate::cold::ColdStagingView h_view{};
    uint64_t* d_doorbell_seq = nullptr;
    uint64_t* d_doorbell_expected = nullptr;
    int32_t* d_compact_to_tok = nullptr;
    uint32_t* d_counts = nullptr;  // [2]: [0]=n_cold_pairs, [1]=n_cold_toks (GPU L2 fast check)
    uint32_t max_tokens = 0;
    uint32_t max_pairs = 0;
    uint32_t K = 0;
    cudaStream_t cold_stream = nullptr;
    cudaEvent_t ev_pack = nullptr;
    cudaEvent_t ev_cpu = nullptr;
};

__global__ void cold_doorbell_ring_kernel(
    stargate::cold::ColdDoorbell* __restrict__ d_doorbell,
    uint64_t* __restrict__ d_seq,
    uint64_t* __restrict__ d_expected,
    const uint32_t* __restrict__ d_counts,
    uint64_t layer_ptr
) {
    if (d_counts[0] == 0u) {
        *d_expected = 0ULL;
        return;
    }
    const uint64_t seq = (*d_seq) + 1ULL;
    *d_seq = seq;
    *d_expected = seq;
    d_doorbell->layer_ptr = layer_ptr;
    __threadfence_system();
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 :: "l"(&d_doorbell->req_seq), "l"(seq) : "memory");
}

__global__ void cold_doorbell_wait_kernel(
    const stargate::cold::ColdDoorbell* __restrict__ d_doorbell,
    const uint64_t* __restrict__ d_expected
) {
    const uint64_t target = *d_expected;
    if (target == 0ULL) return;
    uint64_t ack = 0ULL;
    for (;;) {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(ack) : "l"(&d_doorbell->ack_seq) : "memory");
        if (ack >= target) break;
#if __CUDA_ARCH__ >= 700
        __nanosleep(256);
#endif
    }
}

static void CUDART_CB stargate_cold_host_trampoline(void* user_data) {
    auto* ctx = static_cast<stargate::cold::ColdCallbackCtx*>(user_data);
    if (ctx && ctx->exec_fn && ctx->layer_ptr) {
        ctx->exec_fn(ctx->layer_ptr, &ctx->staging);
    }
}

template <typename IndexT>
__global__ void cold_pack_scan_kernel(
    const IndexT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ cold_map,
    stargate::cold::ColdHeader* __restrict__ d_header,
    stargate::cold::ColdPairMeta* __restrict__ d_meta,
    int32_t* __restrict__ d_compact_to_tok,
    uint32_t* __restrict__ d_counts,
    int M,
    int topk,
    int G,
    int K,
    uint32_t max_tokens,
    uint32_t max_pairs,
    uint32_t mul_in_gemm2,
    uint32_t mul_on_input
) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_tok[256];
    __shared__ uint32_t s_pair_base;
    __shared__ uint32_t s_tok_base;

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_pair_base = 0;
        s_tok_base = 0;
    }
    __syncthreads();

    for (int t0 = 0; t0 < M; t0 += 256) {
        const int t = t0 + tid;
        uint32_t c = 0;
        if (t < M) {
            const IndexT* row_ids = topk_ids + static_cast<int64_t>(t) * topk;
            for (int k = 0; k < topk; ++k) {
                const int64_t g = static_cast<int64_t>(row_ids[k]);
                if (g >= 0 && g < G && cold_map[g] >= 0) {
                    c++;
                }
            }
        }
        s_cnt[tid] = c;
        s_tok[tid] = (c > 0) ? 1u : 0u;
        __syncthreads();

        // Exclusive scan over 256 entries (single-warp/block sequential by tid 0 is ~300 cycles,
        // wait: Hillis-Steele takes only 8 syncthreads and is fully parallel!).
        uint32_t p_val = s_cnt[tid];
        uint32_t t_val = s_tok[tid];
        for (int offset = 1; offset < 256; offset <<= 1) {
            uint32_t p_add = (tid >= offset) ? s_cnt[tid - offset] : 0u;
            uint32_t t_add = (tid >= offset) ? s_tok[tid - offset] : 0u;
            __syncthreads();
            p_val += p_add;
            t_val += t_add;
            s_cnt[tid] = p_val;
            s_tok[tid] = t_val;
            __syncthreads();
        }
        const uint32_t pair_off = s_pair_base + (p_val - c);
        const uint32_t tok_off = s_tok_base + (t_val - ((c > 0) ? 1u : 0u));

        if (c > 0 && t < M && tok_off < max_tokens) {
            d_compact_to_tok[tok_off] = t;
            const IndexT* row_ids = topk_ids + static_cast<int64_t>(t) * topk;
            const float* row_wts = topk_weights + static_cast<int64_t>(t) * topk;
            uint32_t cur = pair_off;
            for (int k = 0; k < topk; ++k) {
                const int64_t g = static_cast<int64_t>(row_ids[k]);
                if (g >= 0 && g < G) {
                    const int32_t le = cold_map[g];
                    if (le >= 0 && cur < max_pairs) {
                        stargate::cold::ColdPairMeta m;
                        m.tok_compact = static_cast<int32_t>(tok_off);
                        m.out_row = t * topk + k;
                        m.local_expert = le;
                        m.weight = row_wts[k];
                        d_meta[cur++] = m;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 255) {
            s_pair_base += s_cnt[255];
            s_tok_base += s_tok[255];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const uint32_t n_pairs = (s_pair_base <= max_pairs) ? s_pair_base : max_pairs;
        const uint32_t n_toks = (s_tok_base <= max_tokens) ? s_tok_base : max_tokens;
        d_counts[0] = n_pairs;
        d_counts[1] = n_toks;
        d_header->n_cold_pairs = n_pairs;
        d_header->n_cold_toks = n_toks;
        d_header->M = static_cast<uint32_t>(M);
        d_header->topk = static_cast<uint32_t>(topk);
        d_header->K = static_cast<uint32_t>(K);
        d_header->mul_topk_weights_in_gemm2 = mul_in_gemm2;
        d_header->apply_router_weight_on_input = mul_on_input;
        __threadfence_system();
    }
}

__global__ void cold_pack_copy_x_kernel(
    const uint16_t* __restrict__ hidden_states,
    uint16_t* __restrict__ d_cold_x,
    const int32_t* __restrict__ d_compact_to_tok,
    const uint32_t* __restrict__ d_counts,
    int K
) {
    const uint32_t n_toks = d_counts[1];
    if (n_toks == 0) return;
    const int vec_n = K / 8;  // 8 BF16 = 16 bytes = int4
    for (uint32_t c = blockIdx.x; c < n_toks; c += gridDim.x) {
        const int t = d_compact_to_tok[c];
        const int4* src = reinterpret_cast<const int4*>(hidden_states + static_cast<int64_t>(t) * K);
        int4* dst = reinterpret_cast<int4*>(d_cold_x + static_cast<int64_t>(c) * K);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void cold_scatter_outputs_kernel(
    const uint16_t* __restrict__ d_cold_out,
    const stargate::cold::ColdPairMeta* __restrict__ d_meta,
    uint16_t* __restrict__ rows,
    const uint32_t* __restrict__ d_counts,
    int K
) {
    const uint32_t n_pairs = d_counts[0];
    if (n_pairs == 0) return;
    const int vec_n = K / 8;
    for (uint32_t p = blockIdx.x; p < n_pairs; p += gridDim.x) {
        const int out_row = d_meta[p].out_row;
        const int4* src = reinterpret_cast<const int4*>(d_cold_out + static_cast<int64_t>(p) * K);
        int4* dst = reinterpret_cast<int4*>(rows + static_cast<int64_t>(out_row) * K);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

int64_t cold_staging_create(int64_t max_tokens, int64_t max_pairs, int64_t K) {
    TORCH_CHECK(max_tokens > 0 && max_pairs > 0 && K > 0 && K % 8 == 0,
                "invalid cold staging dimensions");
    auto* st = new ColdStaging();
    st->max_tokens = static_cast<uint32_t>(max_tokens);
    st->max_pairs = static_cast<uint32_t>(max_pairs);
    st->K = static_cast<uint32_t>(K);

    const unsigned flags = cudaHostAllocMapped;
    STARGATE_CUDA_CHECK(cudaHostAlloc(&st->h_header, sizeof(stargate::cold::ColdHeader), flags));
    STARGATE_CUDA_CHECK(cudaHostAlloc(&st->h_meta, static_cast<size_t>(max_pairs) * sizeof(stargate::cold::ColdPairMeta), flags));
    STARGATE_CUDA_CHECK(cudaHostAlloc(&st->h_cold_x, static_cast<size_t>(max_tokens) * static_cast<size_t>(K) * sizeof(uint16_t), flags));
    STARGATE_CUDA_CHECK(cudaHostAlloc(&st->h_cold_out, static_cast<size_t>(max_pairs) * static_cast<size_t>(K) * sizeof(uint16_t), flags));
    STARGATE_CUDA_CHECK(cudaHostAlloc(&st->h_doorbell, sizeof(stargate::cold::ColdDoorbell), flags));
    std::memset(st->h_header, 0, sizeof(stargate::cold::ColdHeader));
    std::memset(st->h_doorbell, 0, sizeof(stargate::cold::ColdDoorbell));

    st->h_view.header = st->h_header;
    st->h_view.meta = st->h_meta;
    st->h_view.cold_x = st->h_cold_x;
    st->h_view.cold_out = st->h_cold_out;
    st->h_view.max_tokens = st->max_tokens;
    st->h_view.max_pairs = st->max_pairs;
    st->h_view.K = st->K;

    STARGATE_CUDA_CHECK(cudaHostGetDevicePointer(&st->d_header, st->h_header, 0));
    STARGATE_CUDA_CHECK(cudaHostGetDevicePointer(&st->d_meta, st->h_meta, 0));
    STARGATE_CUDA_CHECK(cudaHostGetDevicePointer(&st->d_cold_x, st->h_cold_x, 0));
    STARGATE_CUDA_CHECK(cudaHostGetDevicePointer(&st->d_cold_out, st->h_cold_out, 0));
    STARGATE_CUDA_CHECK(cudaHostGetDevicePointer(&st->d_doorbell, st->h_doorbell, 0));

    STARGATE_CUDA_CHECK(cudaMalloc(&st->d_doorbell_seq, sizeof(uint64_t)));
    STARGATE_CUDA_CHECK(cudaMemset(st->d_doorbell_seq, 0, sizeof(uint64_t)));
    STARGATE_CUDA_CHECK(cudaMalloc(&st->d_doorbell_expected, sizeof(uint64_t)));
    STARGATE_CUDA_CHECK(cudaMemset(st->d_doorbell_expected, 0, sizeof(uint64_t)));

    STARGATE_CUDA_CHECK(cudaMalloc(&st->d_compact_to_tok, static_cast<size_t>(max_tokens) * sizeof(int32_t)));
    STARGATE_CUDA_CHECK(cudaMalloc(&st->d_counts, 2 * sizeof(uint32_t)));
    STARGATE_CUDA_CHECK(cudaMemset(st->d_counts, 0, 2 * sizeof(uint32_t)));

    STARGATE_CUDA_CHECK(cudaStreamCreateWithFlags(&st->cold_stream, cudaStreamNonBlocking));
    STARGATE_CUDA_CHECK(cudaEventCreateWithFlags(&st->ev_pack, cudaEventDisableTiming));
    STARGATE_CUDA_CHECK(cudaEventCreateWithFlags(&st->ev_cpu, cudaEventDisableTiming));
    return reinterpret_cast<int64_t>(st);
}

void cold_staging_destroy(int64_t handle) {
    if (handle == 0) return;
    auto* st = reinterpret_cast<ColdStaging*>(handle);
    if (st->ev_pack) cudaEventDestroy(st->ev_pack);
    if (st->ev_cpu) cudaEventDestroy(st->ev_cpu);
    if (st->cold_stream) cudaStreamDestroy(st->cold_stream);
    if (st->d_counts) cudaFree(st->d_counts);
    if (st->d_compact_to_tok) cudaFree(st->d_compact_to_tok);
    if (st->d_doorbell_expected) cudaFree(st->d_doorbell_expected);
    if (st->d_doorbell_seq) cudaFree(st->d_doorbell_seq);
    if (st->h_doorbell) cudaFreeHost(st->h_doorbell);
    if (st->h_cold_out) cudaFreeHost(st->h_cold_out);
    if (st->h_cold_x) cudaFreeHost(st->h_cold_x);
    if (st->h_meta) cudaFreeHost(st->h_meta);
    if (st->h_header) cudaFreeHost(st->h_header);
    delete st;
}

std::tuple<int64_t, int64_t> cold_staging_doorbell_info(int64_t handle) {
    auto* st = reinterpret_cast<ColdStaging*>(handle);
    TORCH_CHECK(st != nullptr && st->h_doorbell != nullptr, "cold_staging_doorbell_info: null handle");
    return std::make_tuple(
        reinterpret_cast<int64_t>(st->h_doorbell),
        reinterpret_cast<int64_t>(&st->h_view)
    );
}

int64_t cold_callback_ctx_create(int64_t layer_ptr, int64_t staging_handle, int64_t exec_fn_ptr) {
    TORCH_CHECK(layer_ptr != 0 && staging_handle != 0 && exec_fn_ptr != 0,
                "cold_callback_ctx_create: null pointer");
    auto* st = reinterpret_cast<ColdStaging*>(staging_handle);
    auto* ctx = new stargate::cold::ColdCallbackCtx();
    ctx->layer_ptr = reinterpret_cast<void*>(layer_ptr);
    ctx->staging.header = st->h_header;
    ctx->staging.meta = st->h_meta;
    ctx->staging.cold_x = st->h_cold_x;
    ctx->staging.cold_out = st->h_cold_out;
    ctx->staging.max_tokens = st->max_tokens;
    ctx->staging.max_pairs = st->max_pairs;
    ctx->staging.K = st->K;
    ctx->exec_fn = reinterpret_cast<stargate::cold::ColdExecFn>(exec_fn_ptr);
    return reinterpret_cast<int64_t>(ctx);
}

void cold_callback_ctx_destroy(int64_t handle) {
    if (handle == 0) return;
    delete reinterpret_cast<stargate::cold::ColdCallbackCtx*>(handle);
}

void cold_pack_inputs(
    torch::Tensor hidden_states,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor cold_map,
    int64_t staging_handle,
    bool mul_topk_weights_in_gemm2,
    bool apply_router_weight_on_input
) {
    auto* st = reinterpret_cast<ColdStaging*>(staging_handle);
    TORCH_CHECK(st != nullptr, "null ColdStaging handle");
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.dtype() == torch::kBFloat16 && hidden_states.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(cold_map.is_cuda() && cold_map.dtype() == torch::kInt32 && cold_map.is_contiguous());

    const int M = static_cast<int>(hidden_states.size(0));
    const int K = static_cast<int>(hidden_states.size(1));
    const int topk = static_cast<int>(topk_ids.size(1));
    const int G = static_cast<int>(cold_map.numel());
    TORCH_CHECK(static_cast<uint32_t>(K) == st->K, "cold_pack_inputs: K mismatch");
    TORCH_CHECK(static_cast<uint32_t>(M) <= st->max_tokens && static_cast<uint32_t>(M * topk) <= st->max_pairs,
                "cold_pack_inputs: batch exceeds ColdStaging capacity");
    if (M == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (topk_ids.dtype() == torch::kInt64) {
        cold_pack_scan_kernel<int64_t><<<1, 256, 0, stream>>>(
            topk_ids.data_ptr<int64_t>(),
            topk_weights.data_ptr<float>(),
            cold_map.data_ptr<int32_t>(),
            st->d_header,
            st->d_meta,
            st->d_compact_to_tok,
            st->d_counts,
            M, topk, G, K,
            st->max_tokens, st->max_pairs,
            mul_topk_weights_in_gemm2 ? 1u : 0u,
            apply_router_weight_on_input ? 1u : 0u
        );
    } else {
        TORCH_CHECK(topk_ids.dtype() == torch::kInt32, "topk_ids must be int32 or int64");
        cold_pack_scan_kernel<int32_t><<<1, 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(),
            topk_weights.data_ptr<float>(),
            cold_map.data_ptr<int32_t>(),
            st->d_header,
            st->d_meta,
            st->d_compact_to_tok,
            st->d_counts,
            M, topk, G, K,
            st->max_tokens, st->max_pairs,
            mul_topk_weights_in_gemm2 ? 1u : 0u,
            apply_router_weight_on_input ? 1u : 0u
        );
    }
    const int copy_blocks = (M < 128) ? M : 128;
    cold_pack_copy_x_kernel<<<copy_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(hidden_states.data_ptr<at::BFloat16>()),
        st->d_cold_x,
        st->d_compact_to_tok,
        st->d_counts,
        K
    );
}

void cold_launch_host(int64_t cb_ctx_handle, int64_t staging_handle, bool overlap) {
    auto* ctx = reinterpret_cast<stargate::cold::ColdCallbackCtx*>(cb_ctx_handle);
    auto* st = reinterpret_cast<ColdStaging*>(staging_handle);
    TORCH_CHECK(ctx != nullptr && st != nullptr, "cold_launch_host: null handle");
    cudaStream_t main_stream = at::cuda::getCurrentCUDAStream();
    if (overlap) {
        STARGATE_CUDA_CHECK(cudaEventRecord(st->ev_pack, main_stream));
        STARGATE_CUDA_CHECK(cudaStreamWaitEvent(st->cold_stream, st->ev_pack, 0));
        STARGATE_CUDA_CHECK(cudaLaunchHostFunc(st->cold_stream, stargate_cold_host_trampoline, ctx));
    } else {
        STARGATE_CUDA_CHECK(cudaLaunchHostFunc(main_stream, stargate_cold_host_trampoline, ctx));
    }
}

void cold_join_and_scatter(torch::Tensor rows, int64_t staging_handle, bool overlap) {
    auto* st = reinterpret_cast<ColdStaging*>(staging_handle);
    TORCH_CHECK(st != nullptr, "cold_join_and_scatter: null handle");
    TORCH_CHECK(rows.is_cuda() && rows.dtype() == torch::kBFloat16 && rows.is_contiguous());
    const int n_rows = static_cast<int>(rows.size(0));
    const int K = static_cast<int>(rows.size(1));
    TORCH_CHECK(static_cast<uint32_t>(K) == st->K, "cold_join_and_scatter: K mismatch");
    if (n_rows == 0) return;

    cudaStream_t main_stream = at::cuda::getCurrentCUDAStream();
    if (overlap) {
        STARGATE_CUDA_CHECK(cudaEventRecord(st->ev_cpu, st->cold_stream));
        STARGATE_CUDA_CHECK(cudaStreamWaitEvent(main_stream, st->ev_cpu, 0));
    }
    const int blocks = (n_rows < 128) ? n_rows : 128;
    cold_scatter_outputs_kernel<<<blocks, 256, 0, main_stream>>>(
        st->d_cold_out,
        st->d_meta,
        reinterpret_cast<uint16_t*>(rows.data_ptr<at::BFloat16>()),
        st->d_counts,
        K
    );
}

void cold_launch_doorbell(int64_t layer_ptr, int64_t staging_handle) {
    auto* st = reinterpret_cast<ColdStaging*>(staging_handle);
    TORCH_CHECK(layer_ptr != 0 && st != nullptr && st->d_doorbell != nullptr,
                "cold_launch_doorbell: null handle");
    cudaStream_t main_stream = at::cuda::getCurrentCUDAStream();
    cold_doorbell_ring_kernel<<<1, 1, 0, main_stream>>>(
        st->d_doorbell,
        st->d_doorbell_seq,
        st->d_doorbell_expected,
        st->d_counts,
        static_cast<uint64_t>(layer_ptr)
    );
}

void cold_wait_and_scatter_doorbell(torch::Tensor rows, int64_t staging_handle) {
    auto* st = reinterpret_cast<ColdStaging*>(staging_handle);
    TORCH_CHECK(st != nullptr && st->d_doorbell != nullptr, "cold_wait_and_scatter_doorbell: null handle");
    TORCH_CHECK(rows.is_cuda() && rows.dtype() == torch::kBFloat16 && rows.is_contiguous());
    const int n_rows = static_cast<int>(rows.size(0));
    const int K = static_cast<int>(rows.size(1));
    TORCH_CHECK(static_cast<uint32_t>(K) == st->K, "cold_wait_and_scatter_doorbell: K mismatch");
    if (n_rows == 0) return;

    cudaStream_t main_stream = at::cuda::getCurrentCUDAStream();
    cold_doorbell_wait_kernel<<<1, 1, 0, main_stream>>>(
        st->d_doorbell,
        st->d_doorbell_expected
    );
    const int blocks = (n_rows < 128) ? n_rows : 128;
    cold_scatter_outputs_kernel<<<blocks, 256, 0, main_stream>>>(
        st->d_cold_out,
        st->d_meta,
        reinterpret_cast<uint16_t*>(rows.data_ptr<at::BFloat16>()),
        st->d_counts,
        K
    );
}

// =========================================================================
// Section 6B: Stage-3 Hybrid Prefill — GPU Zen-3 -> K-first INT4 unpack &
//             per-expert cold routing counter (eager prefill only, zero dup RAM)
// =========================================================================

// Converts Zen-3 host bank layout [B, N_out/8, K_in/128, 32, 16] uint8 directly
// into K-first packed [B, K_in/8, N_out] int32 for vllm._custom_ops.gptq_marlin_moe_repack.
// Coalesced along N_out (8 consecutive threads read 8 consecutive bytes and write 8 int32s).
__global__ void zen3_to_kfirst_u4_kernel(
    const uint8_t* __restrict__ zen3,
    int32_t* __restrict__ kfirst,
    int B,
    int K_words,  // K_in / 8 == G * 16
    int N_out     // nb_total * 8
) {
    const int64_t total = static_cast<int64_t>(B) * K_words * N_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int n = static_cast<int>(idx % N_out);
    const int64_t rem = idx / N_out;
    const int kw = static_cast<int>(rem % K_words);
    const int b = static_cast<int>(rem / K_words);

    const int nb_total = N_out >> 3;
    const int G = K_words >> 4;
    const int nb = n >> 3;
    const int r = n & 7;
    const int g = kw >> 4;
    const int qp = kw & 15;
    const int q0 = qp << 1;

    // zen3 offset: ((((b * nb_total + nb) * G + g) * 32 + q0) * 16)
    const int64_t base = (((static_cast<int64_t>(b) * nb_total + nb) * G + g) * 32 + q0) * 16;
    const uint32_t b0 = zen3[base + r];
    const uint32_t b1 = zen3[base + 8 + r];
    const uint32_t b2 = zen3[base + 16 + r];
    const uint32_t b3 = zen3[base + 24 + r];
    kfirst[idx] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

void zen3_to_kfirst_u4(torch::Tensor zen3_u8, torch::Tensor kfirst_i32) {
    TORCH_CHECK(zen3_u8.is_cuda() && zen3_u8.dtype() == torch::kUInt8 && zen3_u8.is_contiguous(),
                "zen3_to_kfirst_u4: zen3_u8 must be contiguous CUDA uint8 [B, N/8, G, 32, 16]");
    TORCH_CHECK(kfirst_i32.is_cuda() && kfirst_i32.dtype() == torch::kInt32 && kfirst_i32.is_contiguous(),
                "zen3_to_kfirst_u4: kfirst_i32 must be contiguous CUDA int32 [B, K/8, N]");
    TORCH_CHECK(zen3_u8.dim() == 5 && kfirst_i32.dim() == 3);
    const int B = static_cast<int>(zen3_u8.size(0));
    const int nb_total = static_cast<int>(zen3_u8.size(1));
    const int G = static_cast<int>(zen3_u8.size(2));
    TORCH_CHECK(zen3_u8.size(3) == 32 && zen3_u8.size(4) == 16);
    const int K_words = G * 16;
    const int N_out = nb_total * 8;
    TORCH_CHECK(kfirst_i32.size(0) == B && kfirst_i32.size(1) == K_words && kfirst_i32.size(2) == N_out,
                "zen3_to_kfirst_u4: output shape mismatch");
    if (B == 0) return;

    const int64_t total = static_cast<int64_t>(B) * K_words * N_out;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    zen3_to_kfirst_u4_kernel<<<blocks, threads, 0, stream>>>(
        zen3_u8.data_ptr<uint8_t>(),
        kfirst_i32.data_ptr<int32_t>(),
        B, K_words, N_out
    );
}

// Direct 1-kernel batched conversion from Zen-3 host bank layout
//   [B, N_out/8, K_in/128, 32, 16] uint8
// straight into Marlin W4A16 (num_bits=4, is_a_8bit=false) repacked layout
//   [B, K_in/16, N_out * 2] int32
// Bit-for-bit identical to zen3_to_kfirst_u4 + vllm._custom_ops.gptq_marlin_moe_repack,
// eliminating intermediate kfirst_buf (50 MiB VRAM), 64x/batch Python loop, and all allocs.
__global__ void zen3_to_marlin_u4_kernel(
    const uint8_t* __restrict__ zen3,
    uint32_t* __restrict__ marlin_out,
    int B,
    int K_in,
    int N_out
) {
    const int k_tiles = K_in >> 4;   // K_in / 16
    const int n_tiles = N_out >> 6;  // N_out / 64
    const int64_t words_per_exp = static_cast<int64_t>(k_tiles) * n_tiles * 128;
    const int64_t total = static_cast<int64_t>(B) * words_per_exp;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t b = idx / words_per_exp;
    const int64_t rem = idx - b * words_per_exp;
    const int idx_in_tile = static_cast<int>(rem & 127);
    const int tile_idx = static_cast<int>(rem >> 7);
    const int k_tile_id = tile_idx / n_tiles;
    const int n_tile_id = tile_idx - k_tile_id * n_tiles;

    const int warp_id = idx_in_tile & 3;
    const int th_id = idx_in_tile >> 2;
    const int tc_col = th_id >> 2;        // 0..7 -> row r inside 8-row block
    const int tc_row = (th_id & 3) << 1;  // 0, 2, 4, 6

    const int nb_total = N_out >> 3;
    const int G = K_in >> 7;
    const int nb1 = (n_tile_id << 3) + (warp_id << 1);

    const int kA = (k_tile_id << 4) + tc_row;
    const int g = kA >> 7;
    const int k_in_g = kA & 127;
    const int qA = k_in_g >> 2;
    const int qB = qA + 2;  // kA + 8 is always in the same 128-element K-group!
    const int boff = ((k_in_g & 2) ? 8 : 0) + tc_col;

    const int64_t g_stride = 512;
    const int64_t nb_stride = static_cast<int64_t>(G) * g_stride;
    const int64_t exp_base = b * static_cast<int64_t>(nb_total) * nb_stride;
    const int64_t base1 = exp_base + static_cast<int64_t>(nb1) * nb_stride + static_cast<int64_t>(g) * g_stride;
    const int64_t base2 = base1 + nb_stride;

    const uint8_t b1A = zen3[base1 + (qA << 4) + boff];
    const uint8_t b1B = zen3[base1 + (qB << 4) + boff];
    const uint8_t b2A = zen3[base2 + (qA << 4) + boff];
    const uint8_t b2B = zen3[base2 + (qB << 4) + boff];

    const uint32_t v0 = b1A & 0x0Fu;
    const uint32_t v1 = (b1A >> 4) & 0x0Fu;
    const uint32_t v2 = b1B & 0x0Fu;
    const uint32_t v3 = (b1B >> 4) & 0x0Fu;
    const uint32_t v4 = b2A & 0x0Fu;
    const uint32_t v5 = (b2A >> 4) & 0x0Fu;
    const uint32_t v6 = b2B & 0x0Fu;
    const uint32_t v7 = (b2B >> 4) & 0x0Fu;

    // pack_idx = {0, 2, 4, 6, 1, 3, 5, 7}
    const uint32_t res = v0 | (v2 << 4) | (v4 << 8) | (v6 << 12)
                       | (v1 << 16) | (v3 << 20) | (v5 << 24) | (v7 << 28);
    marlin_out[idx] = res;
}

void zen3_to_marlin_u4(torch::Tensor zen3_u8, torch::Tensor marlin_i32) {
    TORCH_CHECK(zen3_u8.is_cuda() && zen3_u8.dtype() == torch::kUInt8 && zen3_u8.is_contiguous(),
                "zen3_to_marlin_u4: zen3_u8 must be contiguous CUDA uint8 [B, N/8, K/128, 32, 16]");
    TORCH_CHECK(zen3_u8.dim() == 5 && zen3_u8.size(3) == 32 && zen3_u8.size(4) == 16,
                "zen3_to_marlin_u4: bad zen3_u8 shape");
    TORCH_CHECK(marlin_i32.is_cuda() && marlin_i32.dtype() == torch::kInt32 && marlin_i32.is_contiguous(),
                "zen3_to_marlin_u4: marlin_i32 must be contiguous CUDA int32 [B, K/16, N*2]");
    const int B = static_cast<int>(zen3_u8.size(0));
    const int N_out = static_cast<int>(zen3_u8.size(1)) * 8;
    const int K_in = static_cast<int>(zen3_u8.size(2)) * 128;
    TORCH_CHECK(N_out % 64 == 0 && K_in % 128 == 0, "zen3_to_marlin_u4: N_out%64 and K_in%128 required");
    TORCH_CHECK(marlin_i32.dim() == 3 && marlin_i32.size(0) == B
                && marlin_i32.size(1) == K_in / 16 && marlin_i32.size(2) == N_out * 2,
                "zen3_to_marlin_u4: marlin_i32 shape mismatch");
    if (B == 0) return;
    const int64_t total = static_cast<int64_t>(B) * (K_in / 16) * (N_out * 2);
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    zen3_to_marlin_u4_kernel<<<blocks, threads, 0, stream>>>(
        zen3_u8.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(marlin_i32.data_ptr<int32_t>()),
        B, K_in, N_out
    );
}

template <typename IdT>
__global__ void cold_count_experts_kernel(
    const IdT* __restrict__ topk_ids,
    const int32_t* __restrict__ cold_map,
    int32_t* __restrict__ counts_g,
    int total_pairs,
    int G
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    const int64_t g = static_cast<int64_t>(topk_ids[idx]);
    if (g >= 0 && g < G && cold_map[g] >= 0) {
        atomicAdd(&counts_g[g], 1);
    }
}

void cold_count_experts(torch::Tensor topk_ids, torch::Tensor cold_map, torch::Tensor counts_g) {
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous());
    TORCH_CHECK(cold_map.is_cuda() && cold_map.dtype() == torch::kInt32 && cold_map.is_contiguous());
    TORCH_CHECK(counts_g.is_cuda() && counts_g.dtype() == torch::kInt32 && counts_g.is_contiguous());
    const int G = static_cast<int>(cold_map.numel());
    TORCH_CHECK(counts_g.numel() == G);
    const int total_pairs = static_cast<int>(topk_ids.numel());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    STARGATE_CUDA_CHECK(cudaMemsetAsync(counts_g.data_ptr<int32_t>(), 0, static_cast<size_t>(G) * sizeof(int32_t), stream));
    if (total_pairs == 0) return;
    constexpr int threads = 256;
    const int blocks = (total_pairs + threads - 1) / threads;
    if (topk_ids.dtype() == torch::kInt64) {
        cold_count_experts_kernel<int64_t><<<blocks, threads, 0, stream>>>(
            topk_ids.data_ptr<int64_t>(), cold_map.data_ptr<int32_t>(), counts_g.data_ptr<int32_t>(), total_pairs, G
        );
    } else {
        TORCH_CHECK(topk_ids.dtype() == torch::kInt32, "topk_ids must be int32 or int64");
        cold_count_experts_kernel<int32_t><<<blocks, threads, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(), cold_map.data_ptr<int32_t>(), counts_g.data_ptr<int32_t>(), total_pairs, G
        );
    }
}

template <typename IdT>
__global__ void cold_count_all_experts_kernel(
    const IdT* __restrict__ topk_ids,
    int32_t* __restrict__ counts_g,
    int total_pairs,
    int G
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    const int64_t g = static_cast<int64_t>(topk_ids[idx]);
    if (g >= 0 && g < G) {
        atomicAdd(&counts_g[g], 1);
    }
}

void cold_count_all_experts(torch::Tensor topk_ids, torch::Tensor counts_g) {
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous());
    TORCH_CHECK(counts_g.is_cuda() && counts_g.dtype() == torch::kInt32 && counts_g.is_contiguous());
    const int G = static_cast<int>(counts_g.numel());
    const int total_pairs = static_cast<int>(topk_ids.numel());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    STARGATE_CUDA_CHECK(cudaMemsetAsync(counts_g.data_ptr<int32_t>(), 0, static_cast<size_t>(G) * sizeof(int32_t), stream));
    if (total_pairs == 0) return;
    constexpr int threads = 256;
    const int blocks = (total_pairs + threads - 1) / threads;
    if (topk_ids.dtype() == torch::kInt64) {
        cold_count_all_experts_kernel<int64_t><<<blocks, threads, 0, stream>>>(
            topk_ids.data_ptr<int64_t>(), counts_g.data_ptr<int32_t>(), total_pairs, G
        );
    } else {
        TORCH_CHECK(topk_ids.dtype() == torch::kInt32, "topk_ids must be int32 or int64");
        cold_count_all_experts_kernel<int32_t><<<blocks, threads, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(), counts_g.data_ptr<int32_t>(), total_pairs, G
        );
    }
}

// ============================================================================
// 7: rank1_abliterate_bf16 - Per-token deterministic FP32 rank-1 projection
//    y[m] <- y[m] - s[slot] * dot(y[m], r[slot]) * r[slot]
// ============================================================================
constexpr int ABL_THREADS = 256;  // 8 warps

__global__ void rank1_abliterate_bf16_kernel(
    __nv_bfloat16* __restrict__ y,                     // [M, H] (stride0 = row_stride, stride1 = 1)
    const int64_t* __restrict__ token_lora_indices,    // [>= M] (-1 = base)
    const float* __restrict__ slot_dirs,               // [max_loras, H] unit vectors
    const float* __restrict__ slot_strengths,          // [max_loras]
    const int32_t* __restrict__ slot_site_masks,       // [max_loras]
    int64_t row_stride,
    int H,
    int max_loras,
    int32_t site_bit
) {
    const int m = blockIdx.x;
    const int64_t slot = token_lora_indices[m];
    if (slot < 0 || slot >= max_loras) return;
    const int32_t mask = slot_site_masks[slot];
    if ((mask & site_bit) == 0) return;
    const float s = slot_strengths[slot];
    if (s == 0.0f) return;

    const int tid = threadIdx.x;
    __nv_bfloat16* y_row = y + static_cast<int64_t>(m) * row_stride;
    const float* r_row = slot_dirs + slot * static_cast<int64_t>(H);

    float acc = 0.0f;
    for (int i = tid; i < H; i += ABL_THREADS) {
        acc = fmaf(__bfloat162float(y_row[i]), r_row[i], acc);
    }
    acc = warp_reduce_sum(acc);

    __shared__ float smem[ABL_THREADS / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    __shared__ float s_coeff;
    if (tid == 0) {
        // Fixed binary-tree reduction for deterministic FP32 summation.
        const float sum01 = smem[0] + smem[1];
        const float sum23 = smem[2] + smem[3];
        const float sum45 = smem[4] + smem[5];
        const float sum67 = smem[6] + smem[7];
        const float dot = (sum01 + sum23) + (sum45 + sum67);
        s_coeff = s * dot;
    }
    __syncthreads();

    const float coeff = s_coeff;
    for (int i = tid; i < H; i += ABL_THREADS) {
        const float v = __bfloat162float(y_row[i]);
        y_row[i] = __float2bfloat16_rn(fmaf(-coeff, r_row[i], v));
    }
}

void rank1_abliterate_bf16(
    torch::Tensor y,
    torch::Tensor token_lora_indices,
    torch::Tensor slot_dirs,
    torch::Tensor slot_strengths,
    torch::Tensor slot_site_masks,
    int64_t site_bit
) {
    TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kBFloat16 && y.dim() == 2);
    TORCH_CHECK(y.stride(1) == 1, "y must have inner stride 1");
    TORCH_CHECK(token_lora_indices.is_cuda() && token_lora_indices.dtype() == torch::kInt64);
    TORCH_CHECK(slot_dirs.is_cuda() && slot_dirs.dtype() == torch::kFloat32 && slot_dirs.is_contiguous());
    TORCH_CHECK(slot_strengths.is_cuda() && slot_strengths.dtype() == torch::kFloat32 && slot_strengths.is_contiguous());
    TORCH_CHECK(slot_site_masks.is_cuda() && slot_site_masks.dtype() == torch::kInt32 && slot_site_masks.is_contiguous());
    const int M = static_cast<int>(y.size(0));
    if (M <= 0) return;
    const int H = static_cast<int>(y.size(1));
    const int max_loras = static_cast<int>(slot_dirs.size(0));
    TORCH_CHECK(slot_dirs.size(1) == H, "slot_dirs hidden dim mismatch");
    TORCH_CHECK(token_lora_indices.size(0) >= M, "token_lora_indices shorter than M");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    rank1_abliterate_bf16_kernel<<<M, ABL_THREADS, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        token_lora_indices.data_ptr<int64_t>(),
        slot_dirs.data_ptr<float>(),
        slot_strengths.data_ptr<float>(),
        slot_site_masks.data_ptr<int32_t>(),
        y.stride(0),
        H,
        max_loras,
        static_cast<int32_t>(site_bit)
    );
}

// ============================================================================
// 8: Exact-sized pinned UVA host allocations (bypass PyTorch CachingHostAllocator
//    power-of-2 slab rounding and slab retention for head4r & packed CPU LoRAs)
// ============================================================================
torch::Tensor alloc_pinned_exact(int64_t nbytes) {
    TORCH_CHECK(nbytes >= 0, "nbytes must be non-negative");
    auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);
    if (nbytes == 0) {
        return torch::empty({0}, opts);
    }
    void* ptr = nullptr;
    STARGATE_CUDA_CHECK(cudaHostAlloc(&ptr, static_cast<size_t>(nbytes), cudaHostAllocMapped));
    auto deleter = [](void* p) {
        if (p != nullptr) {
            // Never throw during interpreter/CUDA teardown (cudaErrorCudartUnloading).
            (void)cudaFreeHost(p);
        }
    };
    return torch::from_blob(ptr, {nbytes}, deleter, opts);
}

torch::Tensor uva_view_of_pinned(torch::Tensor cpu_tensor) {
    TORCH_CHECK(!cpu_tensor.is_cuda(), "uva_view_of_pinned requires a CPU pinned tensor");
    TORCH_CHECK(cpu_tensor.numel() > 0, "uva_view_of_pinned requires a non-empty tensor");
    void* dev_ptr = nullptr;
    STARGATE_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, cpu_tensor.data_ptr(), 0));
    int dev = 0;
    STARGATE_CUDA_CHECK(cudaGetDevice(&dev));
    auto opts = torch::TensorOptions().dtype(cpu_tensor.dtype()).device(torch::kCUDA, dev);
    return torch::from_blob(
        dev_ptr,
        cpu_tensor.sizes(),
        cpu_tensor.strides(),
        [](void*) {},
        opts
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("head4r_rescore_bf16", &head4r_rescore_bf16, "4A: UVA pinned-host BF16 top-K FP32 rescore");
    m.def("nv4_ipc_alloc", &nv4_ipc_alloc, "4B: Allocate local NV4 IPC ring buffers and export handles");
    m.def("nv4_ipc_connect", &nv4_ipc_connect, "4B: Open peer NV4 IPC handles");
    m.def("nv4_is_ready", &nv4_is_ready, "4B: Whether NV4 IPC workspace is connected");
    m.def("nv4_tp4_host_connect", &nv4_tp4_host_connect, "4B: Register shared UVA host ring for hierarchical 2xNV4 TP=4 all-reduce");
    m.def("nv4_tp4_is_ready", &nv4_tp4_is_ready, "4B: Whether hierarchical 2xNV4 TP=4 workspace is connected");
    m.def("nv4_tp4_required_shm_bytes", &nv4_tp4_required_shm_bytes, "4B: Required shared-memory byte size for TP=4 UVA host ring");
    m.def("nv4_ar_add_rmsnorm_qwen35", &nv4_ar_add_rmsnorm_qwen35, "4B: Deterministic FP32 NV4 (TP2/TP4) AllReduce + ResidualAdd + GemmaRMSNorm");
    m.def("nv4_ar_add_rmsnorm_std", &nv4_ar_add_rmsnorm_std, "4B: Deterministic FP32 NV4 (TP2/TP4) AllReduce + ResidualAdd + standard RMSNorm");
    m.def("nv4_allreduce_bf16", &nv4_allreduce_bf16, "4B: Deterministic FP32 NV4 AllReduce");
    m.def("nv4_allreduce_fp32", &nv4_allreduce_fp32, "4B: Deterministic FP32 NV4 (TP2/TP4) AllReduce for head4r logits");
    m.def("fused_add_gemma_rmsnorm_bf16", &fused_add_gemma_rmsnorm_bf16, "4B: Single-kernel FP32 ResidualAdd + GemmaRMSNorm for M > NV4_MAX_TOKENS");
    m.def("fused_add_rmsnorm_bf16", &fused_add_rmsnorm_bf16, "4B: Single-kernel FP32 ResidualAdd + standard RMSNorm for M > NV4_MAX_TOKENS");
    m.def("lora_shrink_expand_bf16", &lora_shrink_expand_bf16, "4C: Small-batch rank-aware skip-zero LoRA shrink+expand");
    m.def("gpu_suffix_override_i32", &gpu_suffix_override_i32, "5: Async-safe GPU suffix draft override on UVA all_token_ids");
    m.def("cold_staging_create", &cold_staging_create, "6: Allocate pinned mapped staging + doorbell + side stream for Stage-2 CPU cold experts");
    m.def("cold_staging_destroy", &cold_staging_destroy, "6: Free Stage-2 ColdStaging");
    m.def("cold_staging_doorbell_info", &cold_staging_doorbell_info, "6: Return (h_doorbell_ptr, h_view_ptr) for Stage-2 pinned-memory doorbell watcher");
    m.def("cold_callback_ctx_create", &cold_callback_ctx_create, "6: Create per-layer ColdCallbackCtx for cudaLaunchHostFunc");
    m.def("cold_callback_ctx_destroy", &cold_callback_ctx_destroy, "6: Free ColdCallbackCtx");
    m.def("cold_pack_inputs", &cold_pack_inputs, "6: Pack cold token activations and routing metadata to pinned UVA staging");
    m.def("cold_launch_host", &cold_launch_host, "6: Launch Stage-2 Zen-3 CPU cold-expert callback (overlapped or inline)");
    m.def("cold_join_and_scatter", &cold_join_and_scatter, "6: Join cold_stream and scatter CPU cold outputs into shared rows buffer");
    m.def("cold_launch_doorbell", &cold_launch_doorbell, "6: Ring CUDA-graph-safe pinned-memory doorbell for Stage-2 Zen-3 CPU cold experts");
    m.def("cold_wait_and_scatter_doorbell", &cold_wait_and_scatter_doorbell, "6: Wait on pinned-memory doorbell ack and scatter CPU cold outputs into rows");
    m.def("zen3_to_kfirst_u4", &zen3_to_kfirst_u4, "6B: Convert Zen-3 INT4 bank layout directly to K-first int32 on GPU for Marlin repack");
    m.def("zen3_to_marlin_u4", &zen3_to_marlin_u4, "6B: Fused 1-kernel batched Zen-3 -> Marlin W4A16 repack (zero alloc, zero loop)");
    m.def("cold_count_experts", &cold_count_experts, "6B: Count routed token-pairs per global cold expert on GPU");
    m.def("cold_count_all_experts", &cold_count_all_experts, "6B: Count routed token-pairs across all global experts on GPU");
    m.def("rank1_abliterate_bf16", &rank1_abliterate_bf16, "7: Per-token deterministic FP32 rank-1 abliteration epilogue");
    m.def("alloc_pinned_exact", &alloc_pinned_exact, "8: Exact-sized cudaHostAllocMapped byte buffer bypassing CachingHostAllocator");
    m.def("uva_view_of_pinned", &uva_view_of_pinned, "8: CUDA UVA view of a cudaHostAllocMapped CPU tensor");
}
