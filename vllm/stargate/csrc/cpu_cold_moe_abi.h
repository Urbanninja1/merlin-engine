// SPDX-License-Identifier: Apache-2.0
// Shared C++ ABI between _stargate_cpu_cold_moe.so (Zen-3 AVX2) and
// _stargate_merlin_ops.so (sm_86 CUDA pack/scatter + doorbell / HostFunc).
#pragma once

#include <cstdint>

namespace stargate::cold {

struct alignas(64) ColdHeader {
    uint32_t n_cold_pairs;
    uint32_t n_cold_toks;
    uint32_t M;
    uint32_t topk;
    uint32_t K;
    uint32_t N;
    uint32_t mul_topk_weights_in_gemm2;
    uint32_t apply_router_weight_on_input;
    uint32_t _pad[8];
};
static_assert(sizeof(ColdHeader) == 64, "ColdHeader must be 64 bytes");

struct alignas(16) ColdPairMeta {
    int32_t tok_compact;
    int32_t out_row;
    int32_t local_expert;
    float weight;
};
static_assert(sizeof(ColdPairMeta) == 16, "ColdPairMeta must be 16 bytes");

struct ColdStagingView {
    ColdHeader* header;
    ColdPairMeta* meta;
    uint16_t* cold_x;    // [max_tokens, K] BF16 (pinned mapped host memory)
    uint16_t* cold_out;  // [max_pairs, K] BF16 (pinned mapped host memory)
    uint32_t max_tokens;
    uint32_t max_pairs;
    uint32_t K;
};

// Two-cache-line pinned-memory GPU<->CPU doorbell (CUDA-graph-safe).
// Line 0 (written by GPU via st.release.sys, read by CPU via __ATOMIC_ACQUIRE):
//   req_seq   : monotonically increasing per-dispatch sequence number
//   layer_ptr : opaque CpuColdLayer* for the dispatched layer
// Line 1 (written by CPU via __ATOMIC_RELEASE, read by GPU via ld.acquire.sys):
//   ack_seq   : matches req_seq once cold_out stores are globally visible
struct alignas(64) ColdDoorbell {
    volatile uint64_t req_seq;
    volatile uint64_t layer_ptr;
    uint64_t _pad0[6];
    volatile uint64_t ack_seq;
    uint64_t _pad1[7];
};
static_assert(sizeof(ColdDoorbell) == 128, "ColdDoorbell must occupy 2 cache lines");

using ColdExecFn = void (*)(void* layer_ptr, const ColdStagingView* staging);

struct ColdCallbackCtx {
    void* layer_ptr;
    ColdStagingView staging;
    ColdExecFn exec_fn;
};

}  // namespace stargate::cold
