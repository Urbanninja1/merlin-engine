// SPDX-License-Identifier: Apache-2.0
// Shared C++ ABI between _stargate_cpu_cold_moe.so (Zen-3 AVX2) and
// _stargate_merlin_ops.so (sm_86 CUDA pack/scatter + cudaLaunchHostFunc).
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

using ColdExecFn = void (*)(void* layer_ptr, const ColdStagingView* staging);

struct ColdCallbackCtx {
    void* layer_ptr;
    ColdStagingView staging;
    ColdExecFn exec_fn;
};

}  // namespace stargate::cold
