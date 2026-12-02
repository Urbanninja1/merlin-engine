// SPDX-License-Identifier: Apache-2.0
// Stage 2: 5995WX Zen-3 AVX2 W4A16 (uint4b8 g128, BF16 scales/activations, FP32 acc)
// CPU cold-expert MoE kernel + persistent pinned worker pool + stargate-cpu-lease.
//
// Weight layout (exact same byte size as checkpoint & Marlin: E * N * K / 2):
//   w_zen3: [E, N/8, K/128, 32, 16] uint8
//     For 8-row block nb (rows 8*nb + r, r in 0..7), group g (k = 128*g),
//     quad q (k0 = 128*g + 4*q):
//       bytes[0..7]  : src_u8[row, k0/2]     (lo = k0,   hi = k0+1)
//       bytes[8..15] : src_u8[row, k0/2 + 1] (lo = k0+2, hi = k0+3)
//   s_zen3: [E, N/8, K/128, 8] uint16 (BF16)
//
// Zero bit shifts needed during pack or unpack; 100% sequential DRAM streaming
// per 8-row block; NR=2 (16 outputs) x NT=1..6 register-blocked FP32 FMA inner
// loop with zero horizontal reductions.

#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <torch/extension.h>

#include "cpu_cold_moe_abi.h"
#include "stargate_cpu_lease.h"

#define SG_INLINE __attribute__((always_inline)) inline

namespace stargate::cold {

namespace {

// ------------------------------------------------------------------ time & wait
inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

inline long sys_futex(void* addr, int op, uint32_t val) {
    return syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), op, val, nullptr, nullptr, 0);
}

bool g_has_mwaitx = false;

bool detect_mwaitx() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(0x80000001u));
    return ((c >> 29) & 1u) != 0;
}

inline void monitorx(const void* addr) {
    __asm__ volatile("monitorx" ::"a"(addr), "c"(0u), "d"(0u));
}

inline void mwaitx(unsigned cycles) {
    __asm__ volatile("mwaitx" ::"a"(0u), "b"(cycles), "c"(2u));
}

int read_sysfs_int(const std::string& path, int fallback) {
    std::ifstream f(path);
    int v = fallback;
    if (f) f >> v;
    return v;
}

bool pin_to_cpu(int cpu_id) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu_id, &s);
    return pthread_setaffinity_np(pthread_self(), sizeof(s), &s) == 0;
}

// ------------------------------------------------------------------ hugepage alloc
struct HugeAllocMeta {
    void* ptr;
    size_t bytes;
};

torch::Tensor alloc_huge_tensor(const std::vector<int64_t>& sizes, torch::ScalarType dtype, bool advise_before_fault = true) {
    int64_t numel = 1;
    for (int64_t d : sizes) numel *= d;
    const size_t elem_sz = torch::elementSize(dtype);
    const size_t raw_bytes = size_t(numel) * elem_sz;
    constexpr size_t kHuge = size_t(2) << 20;
    const size_t alloc_bytes = ((raw_bytes + kHuge - 1) / kHuge) * kHuge;
    if (alloc_bytes == 0) {
        return torch::empty(sizes, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
    }
    // Over-allocate by 2 MiB so we can align cleanly to 2 MiB and trim edges.
    const size_t span = alloc_bytes + kHuge;
    void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return torch::empty(sizes, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned = (base + kHuge - 1) & ~(kHuge - 1);
    const size_t head = aligned - base;
    if (head > 0) ::munmap(raw, head);
    const size_t tail = span - head - alloc_bytes;
    if (tail > 0) ::munmap(reinterpret_cast<void*>(aligned + alloc_bytes), tail);
    void* ptr = reinterpret_cast<void*>(aligned);
    if (advise_before_fault) {
        ::madvise(ptr, alloc_bytes, MADV_HUGEPAGE);
    }

    auto* meta = new HugeAllocMeta{ptr, alloc_bytes};
    auto deleter = [meta](void*) {
        ::munmap(meta->ptr, meta->bytes);
        delete meta;
    };
    return torch::from_blob(
        ptr,
        sizes,
        deleter,
        torch::TensorOptions().dtype(dtype).device(torch::kCPU)
    );
}

void advise_huge_tensor(const torch::Tensor& t) {
    constexpr size_t kHuge = size_t(2) << 20;
    const size_t raw_bytes = size_t(t.numel()) * size_t(t.element_size());
    const size_t alloc_bytes = ((raw_bytes + kHuge - 1) / kHuge) * kHuge;
    if (alloc_bytes > 0) {
        ::madvise(t.data_ptr(), alloc_bytes, MADV_HUGEPAGE);
    }
}

// ------------------------------------------------------------------ BF16 / AVX2 math
SG_INLINE __m256 bf16_to_fp32(__m128i b) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
}

SG_INLINE __m128i fp32_to_bf16_rne(__m256 v) {
    const __m256i u = _mm256_castps_si256(v);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    const __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    return _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
}

SG_INLINE uint16_t fp32_to_bf16_scalar_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

SG_INLINE float bf16_to_fp32_scalar(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

SG_INLINE float bf16_round_f32(float f) {
    return bf16_to_fp32_scalar(fp32_to_bf16_scalar_rne(f));
}

SG_INLINE __m256 bf16_round_f32_avx2(__m256 v) {
    return bf16_to_fp32(fp32_to_bf16_rne(v));
}

// Fast exact-parity AVX2 exp(z) using Cody-Waite range reduction + degree-5 poly.
// Clamped to [-87.3, 87.3] so ki + 127 stays in [1, 253] (always normal FP32, zero NaN/Inf).
// Max relative error < 2e-7 (~1 ULP FP32, >10,000x finer than BF16).
SG_INLINE __m256 exp_avx2(__m256 z) {
    const __m256 lo = _mm256_set1_ps(-87.3f);
    const __m256 hi = _mm256_set1_ps(87.3f);
    z = _mm256_max_ps(lo, _mm256_min_ps(hi, z));
    const __m256 kf = _mm256_round_ps(
        _mm256_mul_ps(z, _mm256_set1_ps(1.44269504088896341f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
    );
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), z);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(0.008333334f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256 pow2 = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23)
    );
    return _mm256_mul_ps(p, pow2);
}

SG_INLINE __m256 silu_mul_bf16_avx2(__m256 g_raw, __m256 u_raw) {
    const __m256 gv = bf16_round_f32_avx2(g_raw);
    const __m256 uv = bf16_round_f32_avx2(u_raw);
    const __m256 neg_gv = _mm256_sub_ps(_mm256_setzero_ps(), gv);
    const __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), exp_avx2(neg_gv));
    const __m256 silu = _mm256_div_ps(gv, denom);
    return bf16_round_f32_avx2(_mm256_mul_ps(silu, uv));
}

void cvt_bf16_row_to_fp32(const uint16_t* src, float* dst, int K) {
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k + 8));
        _mm256_storeu_ps(dst + k, bf16_to_fp32(b0));
        _mm256_storeu_ps(dst + k + 8, bf16_to_fp32(b1));
    }
    for (; k < K; ++k) dst[k] = bf16_to_fp32_scalar(src[k]);
}

void cvt_bf16_row_to_fp32_scaled(const uint16_t* src, float* dst, int K, float scale) {
    const __m256 sv = _mm256_set1_ps(scale);
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k + 8));
        _mm256_storeu_ps(dst + k, _mm256_mul_ps(bf16_to_fp32(b0), sv));
        _mm256_storeu_ps(dst + k + 8, _mm256_mul_ps(bf16_to_fp32(b1), sv));
    }
    for (; k < K; ++k) dst[k] = bf16_to_fp32_scalar(src[k]) * scale;
}

// ------------------------------------------------------------------ Zen-3 AVX2 W4A16 microkernel
// Computes NR * 8 output rows (starting at 8 * nb0) for NT activation rows
// x[0..NT-1] of length K (multiple of 128), writing into y[r][0..NR*8-1].
// W layout for expert: [N/8, G, 32, 16] uint8; stride per 8-row block = G * 512 bytes.
// S layout for expert: [N/8, G, 8] uint16 BF16; stride per 8-row block = G * 8 uint16.
//
// Register budget (16 YMM registers):
//   NR=2, NT=1..5 : 2*NT accumulators (<=10) + 2 weights + 1 bcast + 2 XMM = <=15 YMM (ZERO spills)
//   NR=1, NT=1..10: NT accumulators   (<=10) + 1 weight  + 1 bcast + 2 XMM = <=14 YMM (ZERO spills)
template <int NR, int NT>
__attribute__((noinline)) void w4a16_nb_kernel(
    const uint8_t* __restrict__ w_base,
    const uint16_t* __restrict__ s_base,
    int G,
    const float* const* __restrict__ x,
    float* const* __restrict__ y
) {
    const size_t w_rb_stride = size_t(G) * 512;
    const size_t s_rb_stride = size_t(G) * 8;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);

    alignas(32) float tot_mem[NR][NT][8];
    for (int j = 0; j < NR; ++j)
        for (int r = 0; r < NT; ++r)
            _mm256_store_ps(tot_mem[j][r], _mm256_setzero_ps());

    for (int g = 0; g < G; ++g) {
        __m256 acc[NR][NT];
#pragma GCC unroll 2
        for (int j = 0; j < NR; ++j)
#pragma GCC unroll 10
            for (int r = 0; r < NT; ++r) acc[j][r] = _mm256_setzero_ps();

        const uint8_t* wp[NR];
#pragma GCC unroll 2
        for (int j = 0; j < NR; ++j) wp[j] = w_base + size_t(j) * w_rb_stride + size_t(g) * 512;

        if (g + 1 < G) {
#pragma GCC unroll 2
            for (int j = 0; j < NR; ++j) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[j] + 512), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(wp[j] + 576), _MM_HINT_T0);
            }
        }

        const int kg = g * 128;
        for (int q = 0; q < 32; ++q) {
            const int k0 = kg + q * 4;
            if ((q & 3) == 0 && q + 4 < 32) {
#pragma GCC unroll 2
                for (int j = 0; j < NR; ++j)
                    _mm_prefetch(reinterpret_cast<const char*>(wp[j] + (q + 4) * 16), _MM_HINT_T0);
            }

            // Unpack 4 K-steps one step at a time so only NR weight vectors are live at once!
            __m128i lo[NR], hi[NR];
#pragma GCC unroll 2
            for (int j = 0; j < NR; ++j) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[j] + q * 16));
                lo[j] = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
                hi[j] = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
            }

            // k0 + 0
            {
                __m256 wv[NR];
#pragma GCC unroll 2
                for (int j = 0; j < NR; ++j) wv[j] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[j]));
#pragma GCC unroll 10
                for (int r = 0; r < NT; ++r) {
                    const __m256 a = _mm256_broadcast_ss(x[r] + k0 + 0);
#pragma GCC unroll 2
                    for (int j = 0; j < NR; ++j) acc[j][r] = _mm256_fmadd_ps(wv[j], a, acc[j][r]);
                }
            }
            // k0 + 1
            {
                __m256 wv[NR];
#pragma GCC unroll 2
                for (int j = 0; j < NR; ++j) wv[j] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[j]));
#pragma GCC unroll 10
                for (int r = 0; r < NT; ++r) {
                    const __m256 a = _mm256_broadcast_ss(x[r] + k0 + 1);
#pragma GCC unroll 2
                    for (int j = 0; j < NR; ++j) acc[j][r] = _mm256_fmadd_ps(wv[j], a, acc[j][r]);
                }
            }
            // k0 + 2
            {
                __m256 wv[NR];
#pragma GCC unroll 2
                for (int j = 0; j < NR; ++j)
                    wv[j] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[j], 8)));
#pragma GCC unroll 10
                for (int r = 0; r < NT; ++r) {
                    const __m256 a = _mm256_broadcast_ss(x[r] + k0 + 2);
#pragma GCC unroll 2
                    for (int j = 0; j < NR; ++j) acc[j][r] = _mm256_fmadd_ps(wv[j], a, acc[j][r]);
                }
            }
            // k0 + 3
            {
                __m256 wv[NR];
#pragma GCC unroll 2
                for (int j = 0; j < NR; ++j)
                    wv[j] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[j], 8)));
#pragma GCC unroll 10
                for (int r = 0; r < NT; ++r) {
                    const __m256 a = _mm256_broadcast_ss(x[r] + k0 + 3);
#pragma GCC unroll 2
                    for (int j = 0; j < NR; ++j) acc[j][r] = _mm256_fmadd_ps(wv[j], a, acc[j][r]);
                }
            }
        }

#pragma GCC unroll 2
        for (int j = 0; j < NR; ++j) {
            const __m128i s16 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(s_base + size_t(j) * s_rb_stride + size_t(g) * 8)
            );
            const __m256 sf = bf16_to_fp32(s16);
#pragma GCC unroll 10
            for (int r = 0; r < NT; ++r) {
                const __m256 prev = _mm256_load_ps(tot_mem[j][r]);
                _mm256_store_ps(tot_mem[j][r], _mm256_fmadd_ps(acc[j][r], sf, prev));
            }
        }
    }

#pragma GCC unroll 2
    for (int j = 0; j < NR; ++j) {
#pragma GCC unroll 10
        for (int r = 0; r < NT; ++r) {
            _mm256_storeu_ps(y[r] + j * 8, _mm256_load_ps(tot_mem[j][r]));
        }
    }
}

SG_INLINE void w4a16_dispatch_nr2(
    int nt, const uint8_t* w_base, const uint16_t* s_base, int G,
    const float* const* x, float* const* y
) {
    switch (nt) {
        case 1: w4a16_nb_kernel<2, 1>(w_base, s_base, G, x, y); break;
        case 2: w4a16_nb_kernel<2, 2>(w_base, s_base, G, x, y); break;
        case 3: w4a16_nb_kernel<2, 3>(w_base, s_base, G, x, y); break;
        case 4: w4a16_nb_kernel<2, 4>(w_base, s_base, G, x, y); break;
        case 5: w4a16_nb_kernel<2, 5>(w_base, s_base, G, x, y); break;
        default: break;
    }
}

SG_INLINE void w4a16_dispatch_nr1(
    int nt, const uint8_t* w_base, const uint16_t* s_base, int G,
    const float* const* x, float* const* y
) {
    switch (nt) {
        case 1:  w4a16_nb_kernel<1, 1>(w_base, s_base, G, x, y); break;
        case 2:  w4a16_nb_kernel<1, 2>(w_base, s_base, G, x, y); break;
        case 3:  w4a16_nb_kernel<1, 3>(w_base, s_base, G, x, y); break;
        case 4:  w4a16_nb_kernel<1, 4>(w_base, s_base, G, x, y); break;
        case 5:  w4a16_nb_kernel<1, 5>(w_base, s_base, G, x, y); break;
        case 6:  w4a16_nb_kernel<1, 6>(w_base, s_base, G, x, y); break;
        case 7:  w4a16_nb_kernel<1, 7>(w_base, s_base, G, x, y); break;
        case 8:  w4a16_nb_kernel<1, 8>(w_base, s_base, G, x, y); break;
        case 9:  w4a16_nb_kernel<1, 9>(w_base, s_base, G, x, y); break;
        case 10: w4a16_nb_kernel<1, 10>(w_base, s_base, G, x, y); break;
        default: break;
    }
}

// Fused Gate + Up 8-row microkernel for decode (NT = 1..5):
// Reads each x[r][k] ONCE for both Gate (w0/s0) and Up (w1/s1), then
// immediately applies AVX2 BF16-rounded SiLU(gate) * up -> y_mid[r][0..7].
// Register budget: 2*NT accumulators (<=10) + 2 weights + 1 bcast + 2 XMM <= 15 YMM (0 spills).
template <int NT>
__attribute__((noinline)) void w4a16_gate_up_silu_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint16_t* __restrict__ s_gate,
    const uint8_t* __restrict__ w_up,
    const uint16_t* __restrict__ s_up,
    int G,
    const float* const* __restrict__ x,
    float* const* __restrict__ y_mid
) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);

    const float* xp[NT];
#pragma GCC unroll 5
    for (int r = 0; r < NT; ++r) xp[r] = x[r];

    alignas(32) float tot_g[NT][8];
    alignas(32) float tot_u[NT][8];
    for (int r = 0; r < NT; ++r) {
        _mm256_store_ps(tot_g[r], _mm256_setzero_ps());
        _mm256_store_ps(tot_u[r], _mm256_setzero_ps());
    }

    for (int g = 0; g < G; ++g) {
        __m256 acc_g[NT], acc_u[NT];
#pragma GCC unroll 5
        for (int r = 0; r < NT; ++r) {
            acc_g[r] = _mm256_setzero_ps();
            acc_u[r] = _mm256_setzero_ps();
        }
        const uint8_t* wg = w_gate + size_t(g) * 512;
        const uint8_t* wu = w_up + size_t(g) * 512;
        if (g + 1 < G) {
            _mm_prefetch(reinterpret_cast<const char*>(wg + 512), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wu + 512), _MM_HINT_T0);
        }
        const int kg = g * 128;
        for (int q = 0; q < 32; ++q) {
            const int k0 = kg + q * 4;
            if ((q & 3) == 0 && q + 4 < 32) {
                _mm_prefetch(reinterpret_cast<const char*>(wg + (q + 4) * 16), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(wu + (q + 4) * 16), _MM_HINT_T0);
            }
            const __m128i rg = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wg + q * 16));
            const __m128i ru = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wu + q * 16));

            // Low nibbles: k0 + 0 and k0 + 2 (keeps live XMM count <= 2*NT+6 -> 0 spills!)
            {
                const __m128i lg = _mm_sub_epi8(_mm_and_si128(rg, mask0f), bias8);
                const __m128i lu = _mm_sub_epi8(_mm_and_si128(ru, mask0f), bias8);
                {
                    const __m256 vg = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lg));
                    const __m256 vu = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lu));
#pragma GCC unroll 5
                    for (int r = 0; r < NT; ++r) {
                        const __m256 a = _mm256_broadcast_ss(xp[r] + k0 + 0);
                        acc_g[r] = _mm256_fmadd_ps(vg, a, acc_g[r]);
                        acc_u[r] = _mm256_fmadd_ps(vu, a, acc_u[r]);
                    }
                }
                {
                    const __m256 vg = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lg, 8)));
                    const __m256 vu = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lu, 8)));
#pragma GCC unroll 5
                    for (int r = 0; r < NT; ++r) {
                        const __m256 a = _mm256_broadcast_ss(xp[r] + k0 + 2);
                        acc_g[r] = _mm256_fmadd_ps(vg, a, acc_g[r]);
                        acc_u[r] = _mm256_fmadd_ps(vu, a, acc_u[r]);
                    }
                }
            }
            // High nibbles: k0 + 1 and k0 + 3
            {
                const __m128i hg = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(rg, 4), mask0f), bias8);
                const __m128i hu = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(ru, 4), mask0f), bias8);
                {
                    const __m256 vg = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hg));
                    const __m256 vu = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hu));
#pragma GCC unroll 5
                    for (int r = 0; r < NT; ++r) {
                        const __m256 a = _mm256_broadcast_ss(xp[r] + k0 + 1);
                        acc_g[r] = _mm256_fmadd_ps(vg, a, acc_g[r]);
                        acc_u[r] = _mm256_fmadd_ps(vu, a, acc_u[r]);
                    }
                }
                {
                    const __m256 vg = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hg, 8)));
                    const __m256 vu = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hu, 8)));
#pragma GCC unroll 5
                    for (int r = 0; r < NT; ++r) {
                        const __m256 a = _mm256_broadcast_ss(xp[r] + k0 + 3);
                        acc_g[r] = _mm256_fmadd_ps(vg, a, acc_g[r]);
                        acc_u[r] = _mm256_fmadd_ps(vu, a, acc_u[r]);
                    }
                }
            }
        }
        const __m256 sfg = bf16_to_fp32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_gate + size_t(g) * 8)));
        const __m256 sfu = bf16_to_fp32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_up + size_t(g) * 8)));
#pragma GCC unroll 5
        for (int r = 0; r < NT; ++r) {
            _mm256_store_ps(tot_g[r], _mm256_fmadd_ps(acc_g[r], sfg, _mm256_load_ps(tot_g[r])));
            _mm256_store_ps(tot_u[r], _mm256_fmadd_ps(acc_u[r], sfu, _mm256_load_ps(tot_u[r])));
        }
    }

#pragma GCC unroll 5
    for (int r = 0; r < NT; ++r) {
        const __m256 out = silu_mul_bf16_avx2(_mm256_load_ps(tot_g[r]), _mm256_load_ps(tot_u[r]));
        _mm256_storeu_ps(y_mid[r], out);
    }
}

SG_INLINE void w4a16_dispatch_gate_up_silu(
    int nt,
    const uint8_t* w_gate, const uint16_t* s_gate,
    const uint8_t* w_up, const uint16_t* s_up,
    int G, const float* const* x, float* const* y_mid
) {
    switch (nt) {
        case 1: w4a16_gate_up_silu_kernel<1>(w_gate, s_gate, w_up, s_up, G, x, y_mid); break;
        case 2: w4a16_gate_up_silu_kernel<2>(w_gate, s_gate, w_up, s_up, G, x, y_mid); break;
        case 3: w4a16_gate_up_silu_kernel<3>(w_gate, s_gate, w_up, s_up, G, x, y_mid); break;
        case 4: w4a16_gate_up_silu_kernel<4>(w_gate, s_gate, w_up, s_up, G, x, y_mid); break;
        case 5: w4a16_gate_up_silu_kernel<5>(w_gate, s_gate, w_up, s_up, G, x, y_mid); break;
        default: break;
    }
}

// K-group L1d-tiled FMA microkernel for prefill (m_e >= 6):
// Dequantizes 1 K-group (128 K-elements x 16 output rows = 8 KiB) into L1d ONCE,
// then runs NR=2 x NT<=5 pure FMA strips across all m_e tokens at peak Zen-3 FP32 FMA rate
// (7 loads / 10 FMAs per K-step, 0 bit-unpacking inside the token loop).
// Preserves exact bit-for-bit per-group BF16 scaling order.
template <int NT>
SG_INLINE void fma_kgroup_nr2(
    const float (* __restrict__ w_deq)[16],
    __m256 sf0, __m256 sf1,
    const float* const* __restrict__ x,
    int kg,
    float* const* __restrict__ y,
    bool first_group
) {
    __m256 a0[NT], a1[NT];
    const float* xp[NT];
#pragma GCC unroll 5
    for (int r = 0; r < NT; ++r) {
        a0[r] = _mm256_setzero_ps();
        a1[r] = _mm256_setzero_ps();
        xp[r] = x[r] + kg;
    }
    for (int k = 0; k < 128; k += 2) {
        const __m256 w0a = _mm256_load_ps(w_deq[k]);
        const __m256 w1a = _mm256_load_ps(w_deq[k] + 8);
#pragma GCC unroll 5
        for (int r = 0; r < NT; ++r) {
            const __m256 xv = _mm256_broadcast_ss(xp[r] + k);
            a0[r] = _mm256_fmadd_ps(w0a, xv, a0[r]);
            a1[r] = _mm256_fmadd_ps(w1a, xv, a1[r]);
        }
        const __m256 w0b = _mm256_load_ps(w_deq[k + 1]);
        const __m256 w1b = _mm256_load_ps(w_deq[k + 1] + 8);
#pragma GCC unroll 5
        for (int r = 0; r < NT; ++r) {
            const __m256 xv = _mm256_broadcast_ss(xp[r] + k + 1);
            a0[r] = _mm256_fmadd_ps(w0b, xv, a0[r]);
            a1[r] = _mm256_fmadd_ps(w1b, xv, a1[r]);
        }
    }
    if (first_group) {
#pragma GCC unroll 5
        for (int r = 0; r < NT; ++r) {
            _mm256_storeu_ps(y[r], _mm256_mul_ps(a0[r], sf0));
            _mm256_storeu_ps(y[r] + 8, _mm256_mul_ps(a1[r], sf1));
        }
    } else {
#pragma GCC unroll 5
        for (int r = 0; r < NT; ++r) {
            _mm256_storeu_ps(y[r], _mm256_fmadd_ps(a0[r], sf0, _mm256_loadu_ps(y[r])));
            _mm256_storeu_ps(y[r] + 8, _mm256_fmadd_ps(a1[r], sf1, _mm256_loadu_ps(y[r] + 8)));
        }
    }
}

__attribute__((noinline)) void w4a16_band_gemm_tiled16(
    const uint8_t* __restrict__ w_base,
    const uint16_t* __restrict__ s_base,
    int G,
    const float* const* __restrict__ x_ptrs,
    float* const* __restrict__ y_ptrs,
    int m_e
) {
    const size_t w_rb_stride = size_t(G) * 512;
    const size_t s_rb_stride = size_t(G) * 8;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);

    alignas(32) float w_deq[128][16];

    for (int g = 0; g < G; ++g) {
        const uint8_t* wp0 = w_base + size_t(g) * 512;
        const uint8_t* wp1 = w_base + w_rb_stride + size_t(g) * 512;
        if (g + 1 < G) {
            _mm_prefetch(reinterpret_cast<const char*>(wp0 + 512), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wp1 + 512), _MM_HINT_T0);
        }
        // Dequantize 128 x 16 INT4 weights ONCE into 8 KiB L1d tile.
        for (int q = 0; q < 32; ++q) {
            const int k0 = q * 4;
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp0 + q * 16));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp1 + q * 16));
            const __m128i l0 = _mm_sub_epi8(_mm_and_si128(r0, mask0f), bias8);
            const __m128i h0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(r0, 4), mask0f), bias8);
            const __m128i l1 = _mm_sub_epi8(_mm_and_si128(r1, mask0f), bias8);
            const __m128i h1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(r1, 4), mask0f), bias8);

            _mm256_store_ps(w_deq[k0 + 0],     _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l0)));
            _mm256_store_ps(w_deq[k0 + 0] + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l1)));
            _mm256_store_ps(w_deq[k0 + 1],     _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h0)));
            _mm256_store_ps(w_deq[k0 + 1] + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h1)));
            _mm256_store_ps(w_deq[k0 + 2],     _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l0, 8))));
            _mm256_store_ps(w_deq[k0 + 2] + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l1, 8))));
            _mm256_store_ps(w_deq[k0 + 3],     _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h0, 8))));
            _mm256_store_ps(w_deq[k0 + 3] + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h1, 8))));
        }

        const __m256 sf0 = bf16_to_fp32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_base + size_t(g) * 8)));
        const __m256 sf1 = bf16_to_fp32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_base + s_rb_stride + size_t(g) * 8)));
        const int kg = g * 128;
        const bool first = (g == 0);

        int r0 = 0;
        for (; r0 + 5 <= m_e; r0 += 5) {
            fma_kgroup_nr2<5>(w_deq, sf0, sf1, x_ptrs + r0, kg, y_ptrs + r0, first);
        }
        const int rem = m_e - r0;
        switch (rem) {
            case 1: fma_kgroup_nr2<1>(w_deq, sf0, sf1, x_ptrs + r0, kg, y_ptrs + r0, first); break;
            case 2: fma_kgroup_nr2<2>(w_deq, sf0, sf1, x_ptrs + r0, kg, y_ptrs + r0, first); break;
            case 3: fma_kgroup_nr2<3>(w_deq, sf0, sf1, x_ptrs + r0, kg, y_ptrs + r0, first); break;
            case 4: fma_kgroup_nr2<4>(w_deq, sf0, sf1, x_ptrs + r0, kg, y_ptrs + r0, first); break;
            default: break;
        }
    }
}

// Compute a band of `rows_in_band` (8 or 16) output rows for arbitrary M_e pairs.
// For M_e <= 5 on 16-row bands: NR=2 x NT=M_e (1 single pass, 0 spills).
// For M_e >= 6 on 16-row bands: K-group L1d-tiled NR=2 x NT=5 (1 dequant per K-group, peak Zen-3 FMA).
void w4a16_band_gemm(
    const uint8_t* w_base,
    const uint16_t* s_base,
    int G,
    int rows_in_band,
    const float* const* x_ptrs,
    float* const* y_ptrs,
    int m_e
) {
    if (rows_in_band == 16) {
        if (m_e <= 5) {
            w4a16_dispatch_nr2(m_e, w_base, s_base, G, x_ptrs, y_ptrs);
        } else {
            w4a16_band_gemm_tiled16(w_base, s_base, G, x_ptrs, y_ptrs, m_e);
        }
        return;
    }
    const size_t w_rb_stride = size_t(G) * 512;
    const size_t s_rb_stride = size_t(G) * 8;
    float* y_off[10];
    int r0 = 0;
    while (r0 < m_e) {
        const int nt = std::min(10, m_e - r0);
        for (int r = 0; r < nt; ++r) y_off[r] = y_ptrs[r0 + r];
        w4a16_dispatch_nr1(nt, w_base, s_base, G, x_ptrs + r0, y_off);
        r0 += nt;
    }
    (void)w_rb_stride;
    (void)s_rb_stride;
}

// ------------------------------------------------------------------ Layer handle
struct CpuColdLayer {
    int layer_idx = 0;
    int E_local = 0;
    int K = 0;
    int N = 0;
    int G_w13 = 0;
    int G_w2 = 0;

    // Owned hugepage-backed Zen-3 tensors:
    // w13: [E_local, (2*N)/8, K/128, 32, 16] uint8  (bytes == E_local * 2*N * K / 2)
    // w2:  [E_local, K/8, N/128, 32, 16] uint8      (bytes == E_local * K * N / 2)
    // s13: [E_local, (2*N)/8, K/128, 8] uint16 BF16
    // s2:  [E_local, K/8, N/128, 8] uint16 BF16
    torch::Tensor w13_buf;
    torch::Tensor w2_buf;
    torch::Tensor s13_buf;
    torch::Tensor s2_buf;

    const uint8_t* w13_ptr = nullptr;
    const uint8_t* w2_ptr = nullptr;
    const uint16_t* s13_ptr = nullptr;
    const uint16_t* s2_ptr = nullptr;

    size_t w13_expert_bytes = 0;
    size_t w2_expert_bytes = 0;
    size_t s13_expert_elems = 0;
    size_t s2_expert_elems = 0;
};

// ------------------------------------------------------------------ Persistent Worker Pool
struct alignas(64) PadU32 {
    std::atomic<uint32_t> v{0};
};

constexpr int kMaxWorkers = 128;
constexpr int kMaxGroups = 16;
constexpr int kMaxPhysCcds = 64;

struct ActiveExpertGroup {
    int local_expert;
    int pair_start;  // index into sorted_pairs[]
    int pair_count;
};

struct ColdJob {
    const CpuColdLayer* layer = nullptr;
    const ColdStagingView* staging = nullptr;
    bool mul_in_gemm2 = true;
    bool mul_on_input = false;
    bool phase0_done = false;

    int n_pairs = 0;
    int n_toks = 0;
    int n_groups = 0;
    int bands_p1 = 0;  // ceil(N / 16)
    int bands_p2 = 0;  // ceil(K / 32): 32 BF16 = 64B exact cache line (0 false sharing)
    int total_units_p1 = 0;
    int total_units_p2 = 0;

    // Pre-allocated scratch buffers (owned by pool, grown only if needed)
    std::vector<ColdPairMeta> sorted_pairs;
    std::vector<ActiveExpertGroup> groups;
    std::vector<float> x_fp32;        // [n_toks, K] (or [n_pairs, K] when mul_on_input)
    std::vector<float> mid_fp32;      // [n_pairs, N] (BF16-rounded FP32 values)
    std::vector<int> exp_counts;
    std::vector<int> exp_offsets;
};

class ColdWorkerPool {
public:
    static ColdWorkerPool& instance() {
        static ColdWorkerPool p;
        return p;
    }

    void init(int rank, int world_size, const std::string& cores_spec, bool use_lease) {
        std::lock_guard<std::mutex> lk(init_mu_);
        if (initialized_) return;

        g_has_mwaitx = detect_mwaitx();
        rank_ = rank;
        world_size_ = std::max(1, world_size);

        // Build physical CPU list (exclude host CCD 0..7 unless explicit cores_spec given).
        std::vector<int> cpus = parse_cores(cores_spec);
        if (cpus.empty()) {
            const int ncpu = int(sysconf(_SC_NPROCESSORS_ONLN));
            const int nphys = std::min(ncpu, 64);
            const int start = (nphys >= 16) ? 8 : 0;
            for (int c = start; c < nphys; ++c) cpus.push_back(c);
        }
        if (cpus.empty()) cpus.push_back(0);

        // Open stargate-cpu-lease if requested.
        if (use_lease) {
            const char* env_path = std::getenv("STARGATE_CPU_LEASE_PATH");
            lease_ = scl_open_path(env_path && env_path[0] ? env_path : nullptr);
            if (lease_) {
                char slot_name[16];
                std::snprintf(slot_name, sizeof(slot_name), "merlin-r%d", rank_);
                lease_slot_ = scl_register(lease_, slot_name);
                if (lease_slot_ < 0) {
                    scl_close(lease_);
                    lease_ = nullptr;
                }
            }
        }

        // If lease unavailable and world_size > 1, partition cores cleanly across ranks per CCD.
        if (!lease_ && world_size_ > 1) {
            std::vector<int> mine;
            for (size_t i = 0; i < cpus.size(); ++i) {
                if (int(i) % world_size_ == (rank_ % world_size_)) mine.push_back(cpus[i]);
            }
            if (!mine.empty()) cpus.swap(mine);
        }

        N_ = std::min(kMaxWorkers, int(cpus.size()));
        cpus_.assign(cpus.begin(), cpus.begin() + N_);
        phys_ccd_.resize(N_);
        max_phys_ccd_ = 0;
        for (int w = 0; w < N_; ++w) {
            int pc = read_sysfs_int(
                "/sys/devices/system/cpu/cpu" + std::to_string(cpus_[w]) + "/cache/index3/id",
                cpus_[w] / 8
            );
            if (pc < 0 || pc >= kMaxPhysCcds) pc = cpus_[w] % kMaxPhysCcds;
            phys_ccd_[w] = pc;
            if (pc > max_phys_ccd_) max_phys_ccd_ = pc;
        }

        // Pre-allocate job scratch for typical decode/prefill sizes.
        job_.sorted_pairs.reserve(16384);
        orig_idx_.reserve(16384);
        job_.groups.reserve(512);
        job_.x_fp32.reserve(size_t(2048) * 2560);
        job_.mid_fp32.reserve(size_t(16384) * 640);
        job_.exp_counts.assign(512, 0);
        job_.exp_offsets.assign(512, 0);

        // Spawn persistent pinned workers.
        threads_.reserve(N_);
        for (int w = 0; w < N_; ++w) {
            threads_.emplace_back([this, w] { worker_loop(w); });
        }
        initialized_ = true;
    }

    ~ColdWorkerPool() {
        if (!initialized_) return;
        stop_.store(true, std::memory_order_release);
        for (int w = 0; w < N_; ++w) {
            w_wake_[w].seq.fetch_add(1, std::memory_order_seq_cst);
            if (w_wake_[w].sleeping.load(std::memory_order_seq_cst)) {
                sys_futex(&w_wake_[w].seq, FUTEX_WAKE_PRIVATE, 1);
            }
        }
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
        if (lease_) {
            scl_unregister(lease_, lease_slot_);
            scl_close(lease_);
            lease_ = nullptr;
            lease_slot_ = -1;
        }
    }

    void ensure_initialized() {
        if (__builtin_expect(initialized_, 1)) return;
        int rank = 0;
        int ws = 1;
        if (const char* r = std::getenv("STARGATE_CPU_COLD_RANK")) rank = std::atoi(r);
        if (const char* w = std::getenv("STARGATE_CPU_COLD_WORLD_SIZE")) ws = std::max(1, std::atoi(w));
        const char* cores = std::getenv("STARGATE_CPU_COLD_CORES");
        const char* lease_env = std::getenv("STARGATE_CPU_LEASE");
        bool use_lease = !(lease_env && std::strcmp(lease_env, "0") == 0);
        init(rank, ws, cores ? std::string(cores) : std::string(), use_lease);
    }

    // Parallel helper for load-time weight packing (uses up to all workers without lease).
    void pack_nfirst_parallel(
        const int32_t* src_i32,
        uint8_t* dst_u8,
        int E,
        int N_out,
        int K_in
    ) {
        const int nb_total = N_out / 8;
        const int G = K_in / 128;
        const size_t src_row_bytes = size_t(K_in / 2);
        const size_t src_exp_bytes = size_t(N_out) * src_row_bytes;
        const size_t dst_exp_bytes = size_t(nb_total) * size_t(G) * 512;
        const uint8_t* src_u8 = reinterpret_cast<const uint8_t*>(src_i32);

        const int nthreads = std::min(56, std::max(1, E));
        std::atomic<int> next_e{0};
        auto work = [&]() {
            for (;;) {
                const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                if (e >= E) break;
                const uint8_t* se = src_u8 + size_t(e) * src_exp_bytes;
                uint8_t* de = dst_u8 + size_t(e) * dst_exp_bytes;
                for (int nb = 0; nb < nb_total; ++nb) {
                    uint8_t* db = de + size_t(nb) * size_t(G) * 512;
                    for (int g = 0; g < G; ++g) {
                        uint8_t* dg = db + size_t(g) * 512;
                        const size_t kb0 = size_t(g) * 64;  // 128 nibbles = 64 bytes
                        for (int q = 0; q < 32; ++q) {
                            uint8_t* dq = dg + size_t(q) * 16;
                            const size_t kb = kb0 + size_t(q) * 2;
                            for (int r = 0; r < 8; ++r) {
                                const uint8_t* sr = se + size_t(nb * 8 + r) * src_row_bytes + kb;
                                dq[r] = sr[0];
                                dq[8 + r] = sr[1];
                            }
                        }
                    }
                }
            }
        };
        if (nthreads <= 1) {
            work();
        } else {
            std::vector<std::thread> ts;
            ts.reserve(nthreads);
            for (int t = 0; t < nthreads; ++t) ts.emplace_back(work);
            for (auto& t : ts) t.join();
        }
    }

    // Execute one layer's cold experts from `staging` into `staging->cold_out`.
    void execute(const CpuColdLayer* layer, const ColdStagingView* staging) {
        const uint32_t n_pairs = __atomic_load_n(&staging->header->n_cold_pairs, __ATOMIC_ACQUIRE);
        if (n_pairs == 0) return;

        ensure_initialized();
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        const uint64_t t0 = now_ns();

        const uint32_t n_toks = __atomic_load_n(&staging->header->n_cold_toks, __ATOMIC_ACQUIRE);
        const int E = layer->E_local;
        const int K = layer->K;
        const int N = layer->N;

        // 1. Group pairs by local_expert (O(n_pairs + E) counting sort, zero heap allocs).
        if (int(job_.exp_counts.size()) < E) {
            job_.exp_counts.resize(E, 0);
            job_.exp_offsets.resize(E, 0);
        }
        std::fill(job_.exp_counts.begin(), job_.exp_counts.begin() + E, 0);
        const ColdPairMeta* meta = staging->meta;
        for (uint32_t i = 0; i < n_pairs; ++i) {
            const int le = meta[i].local_expert;
            if (le >= 0 && le < E) job_.exp_counts[le]++;
        }

        job_.groups.clear();
        int running = 0;
        for (int e = 0; e < E; ++e) {
            const int c = job_.exp_counts[e];
            if (c > 0) {
                job_.exp_offsets[e] = running;
                job_.groups.push_back({e, running, c});
                running += c;
            }
        }
        if (running == 0) return;

        job_.sorted_pairs.resize(running);
        orig_idx_.resize(running);
        for (uint32_t i = 0; i < n_pairs; ++i) {
            const int le = meta[i].local_expert;
            if (le >= 0 && le < E) {
                const int pos = job_.exp_offsets[le]++;
                job_.sorted_pairs[pos] = meta[i];
                orig_idx_[pos] = int32_t(i);
            }
        }

        job_.layer = layer;
        job_.staging = staging;
        job_.mul_in_gemm2 = staging->header->mul_topk_weights_in_gemm2 != 0;
        job_.mul_on_input = staging->header->apply_router_weight_on_input != 0;
        job_.n_pairs = running;
        job_.n_toks = int(n_toks);
        job_.n_groups = int(job_.groups.size());
        job_.bands_p1 = (N + 15) / 16;
        job_.bands_p2 = (K + 31) / 32;  // 32 BF16 = 64 bytes = 1 cache line (0 cross-CCD false sharing)
        job_.total_units_p1 = job_.n_groups * job_.bands_p1;
        job_.total_units_p2 = job_.n_groups * job_.bands_p2;

        // Ensure scratch buffers fit.
        const int n_x_rows = job_.mul_on_input ? running : int(n_toks);
        const size_t need_x = size_t(n_x_rows) * size_t(K);
        if (job_.x_fp32.size() < need_x) job_.x_fp32.resize(need_x);
        const size_t need_mid = size_t(running) * size_t(N);
        if (job_.mid_fp32.size() < need_mid) job_.mid_fp32.resize(need_mid);

        // Inline Phase-0 BF16->FP32 on dispatcher thread for small decode batches (<=8 rows):
        // takes ~1-2 us inline and eliminates a full cross-CCD barrier per layer (48 barriers/step).
        if (n_x_rows <= 8) {
            for (int r = 0; r < n_x_rows; ++r) {
                if (job_.mul_on_input) {
                    const ColdPairMeta& m = job_.sorted_pairs[r];
                    cvt_bf16_row_to_fp32_scaled(
                        staging->cold_x + size_t(m.tok_compact) * size_t(K),
                        job_.x_fp32.data() + size_t(r) * size_t(K),
                        K,
                        m.weight
                    );
                } else {
                    cvt_bf16_row_to_fp32(
                        staging->cold_x + size_t(r) * size_t(K),
                        job_.x_fp32.data() + size_t(r) * size_t(K),
                        K
                    );
                }
            }
            job_.phase0_done = true;
        } else {
            job_.phase0_done = false;
        }

        // 2. Acquire stargate-cpu-lease cores for this layer call.
        // Request all leased cores (BW | COMPUTE, want_per_ccd=0) consistently across
        // decode & prefill: eliminates 28<->56 core futex-wake oscillation AND doubles
        // AVX2 FMA throughput on C1 (M=4, m_e=3..4) and C4/C8 decode (m_e=2..8).
        // When peers (e.g. tce) are busy, stargate-cpu-lease still arbitrates cleanly.
        scl_mask held{{0, 0}};
        bool lease_taken = false;
        if (lease_) {
            const uint32_t demand = SCL_BW | SCL_COMPUTE;
            held = scl_begin_step_peer_aware(lease_, lease_slot_, demand, 0u, "merlin-");
            lease_taken = true;
        }

        // Select active workers matching lease (stack arrays: 0 heap allocations on hot path).
        n_active_ = 0;
        const int n_ccd_slots = max_phys_ccd_ + 1;
        int ccd_count[kMaxPhysCcds];
        int pc_to_gid[kMaxPhysCcds];
        for (int c = 0; c < n_ccd_slots; ++c) {
            ccd_count[c] = 0;
            pc_to_gid[c] = -1;
        }
        for (int w = 0; w < N_; ++w) {
            bool ok = true;
            if (lease_taken) ok = scl_mask_has(held.w, cpus_[w]) != 0;
            const int pc = phys_ccd_[w];
            if (ok) {
                ccd_count[pc]++;
                active_rank_[w] = n_active_++;
            } else {
                active_rank_[w] = -1;
            }
        }
        // Always ensure at least 1 worker runs.
        if (n_active_ == 0) {
            for (int w = 0; w < N_; ++w) {
                if (!lease_taken || scl_mask_has(held.w, cpus_[w])) {
                    active_rank_[w] = 0;
                    n_active_ = 1;
                    break;
                }
            }
            if (n_active_ == 0) {
                active_rank_[0] = 0;
                n_active_ = 1;
            }
        }

        // Setup 2-level CCD barrier geometry for the active set (stack array, 0 heap allocs).
        for (int g = 0; g < kMaxGroups; ++g) {
            grp_n_[g] = 0;
            grp_ctr_[g].v.store(0, std::memory_order_relaxed);
        }
        int num_dense_ccds = 0;
        for (int w = 0; w < N_; ++w) {
            if (active_rank_[w] < 0) continue;
            const int pc = phys_ccd_[w];
            int gid = pc_to_gid[pc];
            if (gid < 0) {
                gid = num_dense_ccds;
                if (gid >= kMaxGroups) gid = kMaxGroups - 1;
                else num_dense_ccds++;
                pc_to_gid[pc] = gid;
            }
            grp_of_[w] = gid;
            grp_n_[gid]++;
        }
        ngroups_ = std::max(1, num_dense_ccds);
        glob_ctr_.v.store(0, std::memory_order_relaxed);

        // Reset completion counters and barrier sequence (zero per-unit atomics!).
        done_cnt_.store(0, std::memory_order_relaxed);
        seq_++;
        release_base_ = release_.v.load(std::memory_order_relaxed);

        // Publish job ONLY to active workers (inactive workers stay in futex and never preempt peer ranks).
        for (int w = 0; w < N_; ++w) {
            if (active_rank_[w] >= 0) {
                w_wake_[w].seq.fetch_add(1, std::memory_order_seq_cst);
                if (w_wake_[w].sleeping.load(std::memory_order_seq_cst)) {
                    sys_futex(&w_wake_[w].seq, FUTEX_WAKE_PRIVATE, 1);
                }
            }
        }

        // Wait for completion (spin briefly, then futex).
        const uint64_t wait_t0 = now_ns();
        while (done_seq_.load(std::memory_order_acquire) != seq_) {
            if (now_ns() - wait_t0 < 2000000ull) {
                _mm_pause();
            } else {
                caller_sleeping_.store(1, std::memory_order_seq_cst);
                if (done_seq_.load(std::memory_order_seq_cst) != seq_) {
                    sys_futex(&done_seq_, FUTEX_WAIT_PRIVATE, seq_ - 1);
                }
                caller_sleeping_.store(0, std::memory_order_relaxed);
            }
        }

        if (lease_taken) {
            scl_end_step_release(lease_, lease_slot_);
        }

        // Ensure CPU stores to pinned staging->cold_out are globally visible before returning.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();

        const uint64_t dt_ns = now_ns() - t0;
        stat_calls_.fetch_add(1, std::memory_order_relaxed);
        stat_pairs_.fetch_add(uint64_t(running), std::memory_order_relaxed);
        stat_experts_.fetch_add(uint64_t(job_.n_groups), std::memory_order_relaxed);
        stat_compute_ns_.fetch_add(dt_ns, std::memory_order_relaxed);
        const uint64_t expert_bytes = uint64_t(job_.n_groups) *
            (layer->w13_expert_bytes + layer->w2_expert_bytes +
             (layer->s13_expert_elems + layer->s2_expert_elems) * 2);
        stat_bytes_read_.fetch_add(expert_bytes, std::memory_order_relaxed);
    }

    int num_workers() const { return N_; }
    bool lease_active() const { return lease_ != nullptr; }
    uint64_t stat_calls() const { return stat_calls_.load(std::memory_order_relaxed); }
    uint64_t stat_pairs() const { return stat_pairs_.load(std::memory_order_relaxed); }
    uint64_t stat_experts() const { return stat_experts_.load(std::memory_order_relaxed); }
    uint64_t stat_compute_ns() const { return stat_compute_ns_.load(std::memory_order_relaxed); }
    uint64_t stat_bytes_read() const { return stat_bytes_read_.load(std::memory_order_relaxed); }
    void reset_stats() {
        stat_calls_.store(0, std::memory_order_relaxed);
        stat_pairs_.store(0, std::memory_order_relaxed);
        stat_experts_.store(0, std::memory_order_relaxed);
        stat_compute_ns_.store(0, std::memory_order_relaxed);
        stat_bytes_read_.store(0, std::memory_order_relaxed);
    }

private:
    static std::vector<int> parse_cores(const std::string& spec) {
        std::vector<int> out;
        if (spec.empty()) return out;
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t comma = spec.find(',', pos);
            std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            size_t dash = tok.find('-');
            if (dash != std::string::npos) {
                int lo = std::atoi(tok.substr(0, dash).c_str());
                int hi = std::atoi(tok.substr(dash + 1).c_str());
                for (int c = lo; c <= hi; ++c) out.push_back(c);
            } else if (!tok.empty()) {
                out.push_back(std::atoi(tok.c_str()));
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return out;
    }

    void barrier(int w, uint32_t target) {
        const int g = grp_of_[w];
        if (grp_ctr_[g].v.fetch_add(1, std::memory_order_acq_rel) + 1 == uint32_t(grp_n_[g])) {
            grp_ctr_[g].v.store(0, std::memory_order_relaxed);
            if (glob_ctr_.v.fetch_add(1, std::memory_order_acq_rel) + 1 == uint32_t(ngroups_)) {
                glob_ctr_.v.store(0, std::memory_order_relaxed);
                release_.v.store(target, std::memory_order_release);
                return;
            }
        }
        for (int spin = 0; int32_t(release_.v.load(std::memory_order_acquire) - target) < 0; ++spin) {
            if (spin < 64 || !g_has_mwaitx) {
                _mm_pause();
            } else {
                monitorx(&release_.v);
                if (int32_t(release_.v.load(std::memory_order_acquire) - target) >= 0) break;
                mwaitx(20000);
            }
        }
    }

    void idle_wait(int w, uint32_t seen) {
        WorkerWake& wk = w_wake_[w];
        const uint64_t t0 = now_ns();
        for (;;) {
            if (wk.seq.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_relaxed)) return;
            const uint64_t dt = now_ns() - t0;
            if (dt < 500000ull) {  // 500 us spin between consecutive layers
                _mm_pause();
            } else if (dt < 25000000ull) {  // 25 ms MONITORX/MWAITX covers inter-step gap & PLE gathers (<0.5 us wake)
                if (g_has_mwaitx) {
                    monitorx(&wk.seq);
                    if (wk.seq.load(std::memory_order_acquire) != seen) return;
                    mwaitx(40000);
                } else {
                    _mm_pause();
                }
            } else {
                wk.sleeping.store(1, std::memory_order_seq_cst);
                if (wk.seq.load(std::memory_order_seq_cst) == seen && !stop_.load(std::memory_order_seq_cst)) {
                    sys_futex(&wk.seq, FUTEX_WAIT_PRIVATE, seen);
                }
                wk.sleeping.store(0, std::memory_order_relaxed);
                if (wk.seq.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_relaxed)) return;
            }
        }
    }

    void run_job_worker(int w, int my_rank) {
        const CpuColdLayer& L = *job_.layer;
        const ColdStagingView& S = *job_.staging;
        const int K = L.K;
        const int N = L.N;
        const int G1 = L.G_w13;
        const int G2 = L.G_w2;
        const int nb_n = N / 8;
        const int nb_k = K / 8;
        const int stride = n_active_;

        // ---- Phase 0: BF16 -> FP32 input conversion (skipped when inlined for small M <= 8)
        uint32_t bar_step = 0;
        if (!job_.phase0_done) {
            const int n_x_rows = job_.mul_on_input ? job_.n_pairs : job_.n_toks;
            for (int r = my_rank; r < n_x_rows; r += stride) {
                if (job_.mul_on_input) {
                    const ColdPairMeta& m = job_.sorted_pairs[r];
                    cvt_bf16_row_to_fp32_scaled(
                        S.cold_x + size_t(m.tok_compact) * size_t(K),
                        job_.x_fp32.data() + size_t(r) * size_t(K),
                        K,
                        m.weight
                    );
                } else {
                    cvt_bf16_row_to_fp32(
                        S.cold_x + size_t(r) * size_t(K),
                        job_.x_fp32.data() + size_t(r) * size_t(K),
                        K
                    );
                }
            }
            barrier(w, release_base_ + (++bar_step));
        }

        // ---- Phase 1: Gate + Up GEMM1 + AVX2 BF16-rounded SiLU-and-mul -> mid_fp32
        const int bands_p1 = job_.bands_p1;
        const int total_p1 = job_.total_units_p1;
        const size_t w1_rb_stride = size_t(G1) * 512;
        const size_t s1_rb_stride = size_t(G1) * 8;

        // Thread-local persistent scratch (zero heap allocations on hot path).
        thread_local std::vector<const float*> x_ptrs;
        thread_local std::vector<float> g_buf, u_buf;
        thread_local std::vector<float*> g_ptrs, u_ptrs;

        for (int u = my_rank; u < total_p1; u += stride) {
            const int gi = u / bands_p1;
            const int b = u % bands_p1;
            const ActiveExpertGroup& grp = job_.groups[gi];
            const int e = grp.local_expert;
            const int p0 = grp.pair_start;
            const int m_e = grp.pair_count;

            const int nb0 = b * 2;
            const int rows = std::min(16, (nb_n - nb0) * 8);
            const int col0 = nb0 * 8;

            if (int(x_ptrs.size()) < m_e || int(u_ptrs.size()) < m_e) {
                x_ptrs.resize(m_e);
                g_ptrs.resize(m_e);
                u_ptrs.resize(m_e);
                g_buf.resize(size_t(m_e) * 16);
                u_buf.resize(size_t(m_e) * 16);
            }
            for (int i = 0; i < m_e; ++i) {
                if (job_.mul_on_input) {
                    x_ptrs[i] = job_.x_fp32.data() + size_t(p0 + i) * size_t(K);
                } else {
                    x_ptrs[i] = job_.x_fp32.data() + size_t(job_.sorted_pairs[p0 + i].tok_compact) * size_t(K);
                }
            }

            const uint8_t* we = L.w13_ptr + size_t(e) * L.w13_expert_bytes;
            const uint16_t* se = L.s13_ptr + size_t(e) * L.s13_expert_elems;

            if (m_e <= 5) {
                // Decode fast path: fused Gate+Up+AVX2-SiLU reads x ONCE per 8-row block.
                const int n_rb = rows / 8;
                for (int j = 0; j < n_rb; ++j) {
                    const int nb = nb0 + j;
                    for (int i = 0; i < m_e; ++i) {
                        g_ptrs[i] = job_.mid_fp32.data() + size_t(p0 + i) * size_t(N) + col0 + j * 8;
                    }
                    w4a16_dispatch_gate_up_silu(
                        m_e,
                        we + size_t(nb) * w1_rb_stride,
                        se + size_t(nb) * s1_rb_stride,
                        we + size_t(nb_n + nb) * w1_rb_stride,
                        se + size_t(nb_n + nb) * s1_rb_stride,
                        G1,
                        x_ptrs.data(),
                        g_ptrs.data()
                    );
                }
            } else {
                for (int i = 0; i < m_e; ++i) {
                    g_ptrs[i] = g_buf.data() + size_t(i) * 16;
                    u_ptrs[i] = u_buf.data() + size_t(i) * 16;
                }
                w4a16_band_gemm(
                    we + size_t(nb0) * w1_rb_stride,
                    se + size_t(nb0) * s1_rb_stride,
                    G1, rows, x_ptrs.data(), g_ptrs.data(), m_e
                );
                w4a16_band_gemm(
                    we + size_t(nb_n + nb0) * w1_rb_stride,
                    se + size_t(nb_n + nb0) * s1_rb_stride,
                    G1, rows, x_ptrs.data(), u_ptrs.data(), m_e
                );
                // Vectorized AVX2 BF16-rounded SiLU(gate) * up -> mid_fp32
                for (int i = 0; i < m_e; ++i) {
                    float* dst = job_.mid_fp32.data() + size_t(p0 + i) * size_t(N) + col0;
                    const float* gp = g_ptrs[i];
                    const float* up = u_ptrs[i];
                    _mm256_storeu_ps(dst, silu_mul_bf16_avx2(_mm256_loadu_ps(gp), _mm256_loadu_ps(up)));
                    if (rows == 16) {
                        _mm256_storeu_ps(dst + 8, silu_mul_bf16_avx2(_mm256_loadu_ps(gp + 8), _mm256_loadu_ps(up + 8)));
                    }
                }
            }
        }
        barrier(w, release_base_ + (++bar_step));

        // ---- Phase 2: Down GEMM2 + topk_weight scaling + BF16 RNE store -> staging->cold_out
        // Each band covers 32 output rows = 64 bytes (exact 1 cache line) to prevent cross-CCD false sharing.
        const int bands_p2 = job_.bands_p2;
        const int total_p2 = job_.total_units_p2;
        const size_t w2_rb_stride = size_t(G2) * 512;
        const size_t s2_rb_stride = size_t(G2) * 8;
        const bool do_mul_w = job_.mul_in_gemm2 && !job_.mul_on_input;

        for (int u = my_rank; u < total_p2; u += stride) {
            const int gi = u / bands_p2;
            const int b = u % bands_p2;
            const ActiveExpertGroup& grp = job_.groups[gi];
            const int e = grp.local_expert;
            const int p0 = grp.pair_start;
            const int m_e = grp.pair_count;

            const int nb0_base = b * 4;
            const int total_rows = std::min(32, (nb_k - nb0_base) * 8);

            if (int(x_ptrs.size()) < m_e || int(u_ptrs.size()) < m_e) {
                x_ptrs.resize(m_e);
                g_ptrs.resize(m_e);
                u_ptrs.resize(m_e);
                g_buf.resize(size_t(m_e) * 16);
                u_buf.resize(size_t(m_e) * 16);
            }
            for (int i = 0; i < m_e; ++i) {
                x_ptrs[i] = job_.mid_fp32.data() + size_t(p0 + i) * size_t(N);
                g_ptrs[i] = g_buf.data() + size_t(i) * 16;
            }

            const uint8_t* we = L.w2_ptr + size_t(e) * L.w2_expert_bytes;
            const uint16_t* se = L.s2_ptr + size_t(e) * L.s2_expert_elems;

            for (int half = 0; half < total_rows; half += 16) {
                const int rows = std::min(16, total_rows - half);
                const int nb0 = nb0_base + (half / 8);
                const int col0 = nb0 * 8;

                w4a16_band_gemm(
                    we + size_t(nb0) * w2_rb_stride,
                    se + size_t(nb0) * s2_rb_stride,
                    G2, rows, x_ptrs.data(), g_ptrs.data(), m_e
                );

                for (int i = 0; i < m_e; ++i) {
                    const ColdPairMeta& m = job_.sorted_pairs[p0 + i];
                    const int orig_p = orig_idx_[p0 + i];
                    uint16_t* dst = S.cold_out + size_t(orig_p) * size_t(K) + col0;
                    const float* yp = g_ptrs[i];
                    if (do_mul_w) {
                        const __m256 wv = _mm256_set1_ps(m.weight);
                        const __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(yp), wv);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), fp32_to_bf16_rne(v0));
                        if (rows == 16) {
                            const __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(yp + 8), wv);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), fp32_to_bf16_rne(v1));
                        }
                    } else {
                        const __m256 v0 = _mm256_loadu_ps(yp);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), fp32_to_bf16_rne(v0));
                        if (rows == 16) {
                            const __m256 v1 = _mm256_loadu_ps(yp + 8);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), fp32_to_bf16_rne(v1));
                        }
                    }
                }
            }
        }
    }

    void worker_loop(int w) {
        pin_to_cpu(cpus_[w]);
        _mm_setcsr(0x1f80);  // Standard round-to-nearest, no FTZ/DAZ
        uint32_t seen = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            const uint32_t g = w_wake_[w].seq.load(std::memory_order_acquire);
            if (g == seen) {
                idle_wait(w, seen);
                continue;
            }
            seen = g;
            if (stop_.load(std::memory_order_relaxed)) break;
            const int my_rank = active_rank_[w];
            if (my_rank < 0) continue;
            run_job_worker(w, my_rank);
            if (done_cnt_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_active_) {
                done_seq_.store(seq_, std::memory_order_seq_cst);
                if (caller_sleeping_.load(std::memory_order_seq_cst)) {
                    sys_futex(&done_seq_, FUTEX_WAKE_PRIVATE, 1);
                }
            }
        }
    }

    struct alignas(64) WorkerWake {
        std::atomic<uint32_t> seq{0};
        std::atomic<int> sleeping{0};
    };

    std::mutex init_mu_;
    std::mutex exec_mu_;
    bool initialized_ = false;
    int rank_ = 0;
    int world_size_ = 1;
    int N_ = 0;
    int max_phys_ccd_ = 0;
    std::vector<int> cpus_;
    std::vector<int> phys_ccd_;
    std::vector<std::thread> threads_;

    scl_region* lease_ = nullptr;
    int lease_slot_ = -1;

    std::atomic<bool> stop_{false};
    WorkerWake w_wake_[kMaxWorkers];
    alignas(64) std::atomic<uint32_t> done_seq_{0};
    alignas(64) std::atomic<int> done_cnt_{0};
    alignas(64) std::atomic<int> caller_sleeping_{0};

    uint32_t seq_ = 0;
    uint32_t release_base_ = 0;
    int n_active_ = 0;
    int active_rank_[kMaxWorkers] = {};
    int ngroups_ = 1;
    int grp_of_[kMaxWorkers] = {};
    int grp_n_[kMaxGroups] = {};
    PadU32 grp_ctr_[kMaxGroups];
    PadU32 glob_ctr_;
    PadU32 release_;

    ColdJob job_;
    std::vector<int32_t> orig_idx_;

    std::atomic<uint64_t> stat_calls_{0};
    std::atomic<uint64_t> stat_pairs_{0};
    std::atomic<uint64_t> stat_experts_{0};
    std::atomic<uint64_t> stat_compute_ns_{0};
    std::atomic<uint64_t> stat_bytes_read_{0};
};

}  // namespace

// ------------------------------------------------------------------ C ABI entry for cudaLaunchHostFunc
extern "C" void stargate_cpu_cold_exec(void* layer_ptr, const ColdStagingView* staging) {
    if (!layer_ptr || !staging || !staging->header) return;
    const auto* layer = static_cast<const CpuColdLayer*>(layer_ptr);
    ColdWorkerPool::instance().execute(layer, staging);
}

// ------------------------------------------------------------------ PyTorch / PyBind11 API
void py_init_pool(int rank, int world_size, const std::string& cores_spec, bool use_lease) {
    ColdWorkerPool::instance().init(rank, world_size, cores_spec, use_lease);
}

std::tuple<int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> py_pack_layer(
    int layer_idx,
    torch::Tensor w13_nfirst,
    torch::Tensor w2_nfirst,
    torch::Tensor s13_nfirst,
    torch::Tensor s2_nfirst
) {
    TORCH_CHECK(w13_nfirst.device().is_cpu() && w13_nfirst.dtype() == torch::kInt32 && w13_nfirst.is_contiguous(),
                "w13_nfirst must be contiguous CPU int32 [E, 2N, K/8]");
    TORCH_CHECK(w2_nfirst.device().is_cpu() && w2_nfirst.dtype() == torch::kInt32 && w2_nfirst.is_contiguous(),
                "w2_nfirst must be contiguous CPU int32 [E, K, N/8]");
    TORCH_CHECK(s13_nfirst.device().is_cpu() && s13_nfirst.dtype() == torch::kBFloat16 && s13_nfirst.is_contiguous(),
                "s13_nfirst must be contiguous CPU bfloat16 [E, 2N, K/128]");
    TORCH_CHECK(s2_nfirst.device().is_cpu() && s2_nfirst.dtype() == torch::kBFloat16 && s2_nfirst.is_contiguous(),
                "s2_nfirst must be contiguous CPU bfloat16 [E, K, N/128]");

    const int E = int(w13_nfirst.size(0));
    const int w13_n = int(w13_nfirst.size(1));
    const int K = int(w13_nfirst.size(2)) * 8;
    TORCH_CHECK(w13_n % 16 == 0, "2N must be divisible by 16");
    const int N = w13_n / 2;
    TORCH_CHECK(N % 8 == 0 && K % 128 == 0 && N % 128 == 0, "N and K must be divisible by 128 (N%8, K%128)");
    TORCH_CHECK(w2_nfirst.size(0) == E && w2_nfirst.size(1) == K && w2_nfirst.size(2) * 8 == N,
                "w2_nfirst shape mismatch");
    const int G1 = K / 128;
    const int G2 = N / 128;
    TORCH_CHECK(s13_nfirst.size(0) == E && s13_nfirst.size(1) == w13_n && s13_nfirst.size(2) == G1,
                "s13_nfirst shape mismatch");
    TORCH_CHECK(s2_nfirst.size(0) == E && s2_nfirst.size(1) == K && s2_nfirst.size(2) == G2,
                "s2_nfirst shape mismatch");

    // Allocate 2 MiB-aligned anonymous buffers WITHOUT pre-fault MADV_HUGEPAGE:
    // under Linux transparent_hugepage/defrag=madvise, pre-fault MADV_HUGEPAGE
    // makes all 56 worker threads contend on synchronous direct compaction
    // whenever page cache is fragmented (multi-minute boot stall + PSI spike).
    // Calling MADV_HUGEPAGE right after parallel packing lets khugepaged
    // collapse cleanly into 2 MiB hugepages in the background with zero stall.
    auto w13_zen3 = alloc_huge_tensor({E, w13_n / 8, G1, 32, 16}, torch::kUInt8, /*advise_before_fault=*/false);
    auto w2_zen3 = alloc_huge_tensor({E, K / 8, G2, 32, 16}, torch::kUInt8, /*advise_before_fault=*/false);
    auto s13_zen3 = alloc_huge_tensor({E, w13_n / 8, G1, 8}, torch::kBFloat16, /*advise_before_fault=*/false);
    auto s2_zen3 = alloc_huge_tensor({E, K / 8, G2, 8}, torch::kBFloat16, /*advise_before_fault=*/false);

    ColdWorkerPool::instance().pack_nfirst_parallel(
        w13_nfirst.data_ptr<int32_t>(), w13_zen3.data_ptr<uint8_t>(), E, w13_n, K
    );
    ColdWorkerPool::instance().pack_nfirst_parallel(
        w2_nfirst.data_ptr<int32_t>(), w2_zen3.data_ptr<uint8_t>(), E, K, N
    );
    advise_huge_tensor(w13_zen3);
    advise_huge_tensor(w2_zen3);

    // Pack scales [E, N_out, G] -> [E, N_out/8, G, 8]
    auto pack_scales = [](const uint16_t* src, uint16_t* dst, int E_, int N_out, int G_) {
        const int nb_tot = N_out / 8;
        for (int e = 0; e < E_; ++e) {
            const uint16_t* se = src + size_t(e) * size_t(N_out) * size_t(G_);
            uint16_t* de = dst + size_t(e) * size_t(nb_tot) * size_t(G_) * 8;
            for (int nb = 0; nb < nb_tot; ++nb) {
                for (int g = 0; g < G_; ++g) {
                    uint16_t* dg = de + (size_t(nb) * size_t(G_) + size_t(g)) * 8;
                    for (int r = 0; r < 8; ++r) {
                        dg[r] = se[size_t(nb * 8 + r) * size_t(G_) + size_t(g)];
                    }
                }
            }
        }
    };
    pack_scales(
        reinterpret_cast<const uint16_t*>(s13_nfirst.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(s13_zen3.data_ptr<at::BFloat16>()),
        E, w13_n, G1
    );
    pack_scales(
        reinterpret_cast<const uint16_t*>(s2_nfirst.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(s2_zen3.data_ptr<at::BFloat16>()),
        E, K, G2
    );
    advise_huge_tensor(s13_zen3);
    advise_huge_tensor(s2_zen3);

    auto* layer = new CpuColdLayer();
    layer->layer_idx = layer_idx;
    layer->E_local = E;
    layer->K = K;
    layer->N = N;
    layer->G_w13 = G1;
    layer->G_w2 = G2;
    layer->w13_buf = w13_zen3;
    layer->w2_buf = w2_zen3;
    layer->s13_buf = s13_zen3;
    layer->s2_buf = s2_zen3;
    layer->w13_ptr = w13_zen3.data_ptr<uint8_t>();
    layer->w2_ptr = w2_zen3.data_ptr<uint8_t>();
    layer->s13_ptr = reinterpret_cast<const uint16_t*>(s13_zen3.data_ptr<at::BFloat16>());
    layer->s2_ptr = reinterpret_cast<const uint16_t*>(s2_zen3.data_ptr<at::BFloat16>());
    layer->w13_expert_bytes = size_t(w13_n / 8) * size_t(G1) * 512;
    layer->w2_expert_bytes = size_t(K / 8) * size_t(G2) * 512;
    layer->s13_expert_elems = size_t(w13_n / 8) * size_t(G1) * 8;
    layer->s2_expert_elems = size_t(K / 8) * size_t(G2) * 8;

    return std::make_tuple(
        reinterpret_cast<int64_t>(layer),
        w13_zen3,
        w2_zen3,
        s13_zen3,
        s2_zen3
    );
}

void py_destroy_layer(int64_t handle) {
    if (handle == 0) return;
    delete reinterpret_cast<CpuColdLayer*>(handle);
}

std::tuple<torch::Tensor, torch::Tensor> py_unpack_experts(
    int64_t handle,
    torch::Tensor local_ids
) {
    TORCH_CHECK(handle != 0, "null CpuColdLayer handle");
    const auto* L = reinterpret_cast<const CpuColdLayer*>(handle);
    auto ids = local_ids.to(torch::kCPU, torch::kInt64).contiguous();
    const int k = int(ids.numel());
    const int w13_n = 2 * L->N;
    auto w13_out = torch::empty({k, w13_n, L->K / 8}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
    auto w2_out = torch::empty({k, L->K, L->N / 8}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));

    auto unpack_one = [](const uint8_t* src_e, uint8_t* dst_e, int N_out, int K_in) {
        const int nb_tot = N_out / 8;
        const int G = K_in / 128;
        const size_t dst_row_bytes = size_t(K_in / 2);
        for (int nb = 0; nb < nb_tot; ++nb) {
            const uint8_t* sb = src_e + size_t(nb) * size_t(G) * 512;
            for (int g = 0; g < G; ++g) {
                const uint8_t* sg = sb + size_t(g) * 512;
                const size_t kb0 = size_t(g) * 64;
                for (int q = 0; q < 32; ++q) {
                    const uint8_t* sq = sg + size_t(q) * 16;
                    const size_t kb = kb0 + size_t(q) * 2;
                    for (int r = 0; r < 8; ++r) {
                        uint8_t* dr = dst_e + size_t(nb * 8 + r) * dst_row_bytes + kb;
                        dr[0] = sq[r];
                        dr[1] = sq[8 + r];
                    }
                }
            }
        }
    };

    const int64_t* idp = ids.data_ptr<int64_t>();
    uint8_t* w13_dst_base = reinterpret_cast<uint8_t*>(w13_out.data_ptr<int32_t>());
    uint8_t* w2_dst_base = reinterpret_cast<uint8_t*>(w2_out.data_ptr<int32_t>());
    const size_t w13_nfirst_exp_bytes = size_t(w13_n) * size_t(L->K / 2);
    const size_t w2_nfirst_exp_bytes = size_t(L->K) * size_t(L->N / 2);

    for (int i = 0; i < k; ++i) {
        const int e = int(idp[i]);
        TORCH_CHECK(e >= 0 && e < L->E_local, "local_id out of range");
        unpack_one(
            L->w13_ptr + size_t(e) * L->w13_expert_bytes,
            w13_dst_base + size_t(i) * w13_nfirst_exp_bytes,
            w13_n, L->K
        );
        unpack_one(
            L->w2_ptr + size_t(e) * L->w2_expert_bytes,
            w2_dst_base + size_t(i) * w2_nfirst_exp_bytes,
            L->K, L->N
        );
    }
    return std::make_tuple(w13_out, w2_out);
}

int64_t py_exec_fn_ptr() {
    return reinterpret_cast<int64_t>(&stargate_cpu_cold_exec);
}

// Direct CPU-only entry for unit tests & 5995WX microbenchmarks (no CUDA required).
torch::Tensor py_forward_cpu_direct(
    int64_t handle,
    torch::Tensor hidden_states,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor cold_map,
    bool mul_topk_weights_in_gemm2,
    bool apply_router_weight_on_input
) {
    TORCH_CHECK(handle != 0, "null CpuColdLayer handle");
    const auto* L = reinterpret_cast<const CpuColdLayer*>(handle);
    auto hs = hidden_states.to(torch::kCPU, torch::kBFloat16).contiguous();
    auto ids = topk_ids.to(torch::kCPU, torch::kInt64).contiguous();
    auto wts = topk_weights.to(torch::kCPU, torch::kFloat32).contiguous();
    auto cmap = cold_map.to(torch::kCPU, torch::kInt32).contiguous();

    const int M = int(hs.size(0));
    const int K = int(hs.size(1));
    const int topk = int(ids.size(1));
    const int G_exp = int(cmap.numel());
    TORCH_CHECK(K == L->K, "K mismatch");

    auto out_rows = torch::zeros({M * topk, K}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU));

    std::vector<ColdPairMeta> metas;
    std::vector<int> tok_to_c(M, -1);
    std::vector<int> c_to_tok;
    const int64_t* idp = ids.data_ptr<int64_t>();
    const float* wtp = wts.data_ptr<float>();
    const int32_t* cmp = cmap.data_ptr<int32_t>();

    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < topk; ++k) {
            const int64_t g = idp[t * topk + k];
            if (g >= 0 && g < G_exp) {
                const int32_t le = cmp[g];
                if (le >= 0) {
                    if (tok_to_c[t] < 0) {
                        tok_to_c[t] = int(c_to_tok.size());
                        c_to_tok.push_back(t);
                    }
                    metas.push_back({tok_to_c[t], t * topk + k, le, wtp[t * topk + k]});
                }
            }
        }
    }
    if (metas.empty()) return out_rows;

    const int n_toks = int(c_to_tok.size());
    const int n_pairs = int(metas.size());
    std::vector<uint16_t> cold_x(size_t(n_toks) * size_t(K));
    std::vector<uint16_t> cold_out(size_t(n_pairs) * size_t(K));
    const uint16_t* hs_u16 = reinterpret_cast<const uint16_t*>(hs.data_ptr<at::BFloat16>());
    for (int c = 0; c < n_toks; ++c) {
        std::memcpy(cold_x.data() + size_t(c) * size_t(K), hs_u16 + size_t(c_to_tok[c]) * size_t(K), size_t(K) * 2);
    }

    ColdHeader hdr{};
    hdr.n_cold_pairs = uint32_t(n_pairs);
    hdr.n_cold_toks = uint32_t(n_toks);
    hdr.M = uint32_t(M);
    hdr.topk = uint32_t(topk);
    hdr.K = uint32_t(K);
    hdr.N = uint32_t(L->N);
    hdr.mul_topk_weights_in_gemm2 = mul_topk_weights_in_gemm2 ? 1u : 0u;
    hdr.apply_router_weight_on_input = apply_router_weight_on_input ? 1u : 0u;

    ColdStagingView view{};
    view.header = &hdr;
    view.meta = metas.data();
    view.cold_x = cold_x.data();
    view.cold_out = cold_out.data();
    view.max_tokens = uint32_t(n_toks);
    view.max_pairs = uint32_t(n_pairs);
    view.K = uint32_t(K);

    ColdWorkerPool::instance().execute(L, &view);

    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_rows.data_ptr<at::BFloat16>());
    for (int p = 0; p < n_pairs; ++p) {
        std::memcpy(out_u16 + size_t(metas[p].out_row) * size_t(K), cold_out.data() + size_t(p) * size_t(K), size_t(K) * 2);
    }
    return out_rows;
}

py::dict py_pool_stats() {
    auto& P = ColdWorkerPool::instance();
    py::dict d;
    d["num_workers"] = P.num_workers();
    d["lease_active"] = P.lease_active();
    d["calls"] = P.stat_calls();
    d["total_pairs"] = P.stat_pairs();
    d["total_experts"] = P.stat_experts();
    d["total_compute_us"] = double(P.stat_compute_ns()) * 1e-3;
    d["total_bytes_read"] = P.stat_bytes_read();
    return d;
}

void py_reset_stats() {
    ColdWorkerPool::instance().reset_stats();
}

// ------------------------------------------------------------------ GPU-polled pinned-memory doorbell watcher
// Dedicated host-CCD watcher thread: eliminates 48x/step cudaLaunchHostFunc driver
// overhead (~15-35 us/layer -> <2 us/layer). Runs on host cores (0..7) so it never
// contends with the 56 leased compute workers (8..63).
struct DoorbellWatcher {
    ColdDoorbell* db = nullptr;
    const ColdStagingView* view = nullptr;
    std::atomic<bool> stop{false};
    std::thread thread;
};

std::mutex g_doorbell_mu;
std::map<uint64_t, std::unique_ptr<DoorbellWatcher>> g_doorbells;

void doorbell_watcher_loop(DoorbellWatcher* w) {
    // Pin to host CCD 0 (cores 0..7) if system has >=16 CPUs so we never touch worker cores 8..63.
    const int ncpu = int(sysconf(_SC_NPROCESSORS_ONLN));
    if (ncpu >= 16) {
        cpu_set_t s;
        CPU_ZERO(&s);
        for (int c = 0; c < 8; ++c) CPU_SET(c, &s);
        pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    }
    ColdDoorbell* db = w->db;
    const ColdStagingView* view = w->view;
    uint64_t seen = __atomic_load_n(&db->req_seq, __ATOMIC_ACQUIRE);
    uint64_t idle_t0 = now_ns();
    while (!w->stop.load(std::memory_order_acquire)) {
        const uint64_t req = __atomic_load_n(&db->req_seq, __ATOMIC_ACQUIRE);
        if (req != seen) {
            const uint64_t lptr = __atomic_load_n(&db->layer_ptr, __ATOMIC_RELAXED);
            if (lptr != 0 && view && view->header) {
                const auto* layer = reinterpret_cast<const CpuColdLayer*>(lptr);
                ColdWorkerPool::instance().execute(layer, view);
            }
            __atomic_store_n(&db->ack_seq, req, __ATOMIC_RELEASE);
            seen = req;
            idle_t0 = now_ns();
            continue;
        }
        const uint64_t idle_ns = now_ns() - idle_t0;
        if (idle_ns < 5000000ull) {  // 5 ms active spin between consecutive layers/steps
            _mm_pause();
        } else if (idle_ns < 50000000ull) {  // 50 ms MONITORX/MWAITX low-power watch
            if (g_has_mwaitx) {
                monitorx(const_cast<const uint64_t*>(reinterpret_cast<const volatile uint64_t*>(&db->req_seq)));
                if (__atomic_load_n(&db->req_seq, __ATOMIC_ACQUIRE) != seen) continue;
                mwaitx(40000);
            } else {
                _mm_pause();
            }
        } else {
            struct timespec ts{0, 50000};  // 50 us polite sleep when truly idle (~0% CPU)
            nanosleep(&ts, nullptr);
        }
    }
}

void py_start_doorbell(int64_t h_doorbell_ptr, int64_t h_view_ptr) {
    TORCH_CHECK(h_doorbell_ptr != 0 && h_view_ptr != 0, "start_doorbell: null pointer");
    ColdWorkerPool::instance().ensure_initialized();
    std::lock_guard<std::mutex> lk(g_doorbell_mu);
    const uint64_t key = static_cast<uint64_t>(h_doorbell_ptr);
    if (g_doorbells.count(key)) return;
    auto w = std::make_unique<DoorbellWatcher>();
    w->db = reinterpret_cast<ColdDoorbell*>(h_doorbell_ptr);
    w->view = reinterpret_cast<const ColdStagingView*>(h_view_ptr);
    w->thread = std::thread(doorbell_watcher_loop, w.get());
    g_doorbells.emplace(key, std::move(w));
}

void py_stop_doorbell(int64_t h_doorbell_ptr) {
    std::unique_ptr<DoorbellWatcher> w;
    {
        std::lock_guard<std::mutex> lk(g_doorbell_mu);
        auto it = g_doorbells.find(static_cast<uint64_t>(h_doorbell_ptr));
        if (it == g_doorbells.end()) return;
        w = std::move(it->second);
        g_doorbells.erase(it);
    }
    if (w) {
        w->stop.store(true, std::memory_order_release);
        if (w->thread.joinable()) w->thread.join();
    }
}

// Fast AVX2 non-temporal copy (32-byte aligned dst) avoiding L3 cache pollution.
static void nt_memcpy_bytes(uint8_t* dst, const uint8_t* src, size_t nbytes) {
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) != 0 || nbytes < 256) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    size_t i = 0;
    for (; i + 128 <= nbytes; i += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
    }
    if (i < nbytes) {
        std::memcpy(dst + i, src + i, nbytes - i);
    }
}

// Persistent 4-thread host-CCD gather pool (runs on cores 0..7 so it never contends
// with the 56 leased compute workers on cores 8..63).
class HostGatherPool {
public:
    static HostGatherPool& instance() {
        static HostGatherPool p;
        return p;
    }

    void gather(
        const uint8_t* src13, const uint8_t* src2,
        uint8_t* dst13, uint8_t* dst2,
        size_t b13, size_t b2,
        const int64_t* ids, size_t B
    ) {
        if (B < 8) {
            for (size_t i = 0; i < B; ++i) {
                const size_t e = size_t(ids[i]);
                nt_memcpy_bytes(dst13 + i * b13, src13 + e * b13, b13);
                nt_memcpy_bytes(dst2 + i * b2, src2 + e * b2, b2);
            }
            _mm_sfence();
            return;
        }
        ensure_started();
        std::lock_guard<std::mutex> lk(mu_);
        src13_ = src13; src2_ = src2;
        dst13_ = dst13; dst2_ = dst2;
        b13_ = b13; b2_ = b2;
        ids_ = ids; B_ = B;
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        // Caller acts as worker 0; 3 helper threads handle workers 1..3.
        run_slice(0);
        while (done_.load(std::memory_order_acquire) < kHelpers) {
            _mm_pause();
        }
        _mm_sfence();
    }

    ~HostGatherPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

private:
    static constexpr int kHelpers = 3;  // 4 total threads (caller + 3 helpers) on host CCD 0

    void ensure_started() {
        if (started_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(init_mu_);
        if (started_.load(std::memory_order_relaxed)) return;
        for (int h = 0; h < kHelpers; ++h) {
            threads_.emplace_back([this, h] {
                const int ncpu = int(sysconf(_SC_NPROCESSORS_ONLN));
                if (ncpu >= 16) {
                    cpu_set_t s;
                    CPU_ZERO(&s);
                    for (int c = 0; c < 8; ++c) CPU_SET(c, &s);
                    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
                }
                uint64_t seen = 0;
                uint64_t idle_t0 = now_ns();
                while (!stop_.load(std::memory_order_acquire)) {
                    const uint64_t g = gen_.load(std::memory_order_acquire);
                    if (g != seen) {
                        seen = g;
                        if (stop_.load(std::memory_order_acquire)) break;
                        run_slice(h + 1);
                        _mm_sfence();
                        done_.fetch_add(1, std::memory_order_release);
                        idle_t0 = now_ns();
                    } else if (now_ns() - idle_t0 < 2000000ull) {
                        _mm_pause();
                    } else {
                        struct timespec ts{0, 50000};
                        nanosleep(&ts, nullptr);
                    }
                }
            });
        }
        started_.store(true, std::memory_order_release);
    }

    void run_slice(int tid) {
        constexpr int kTotal = kHelpers + 1;
        const size_t lo = (B_ * size_t(tid)) / size_t(kTotal);
        const size_t hi = (B_ * size_t(tid + 1)) / size_t(kTotal);
        for (size_t i = lo; i < hi; ++i) {
            const size_t e = size_t(ids_[i]);
            nt_memcpy_bytes(dst13_ + i * b13_, src13_ + e * b13_, b13_);
            nt_memcpy_bytes(dst2_ + i * b2_, src2_ + e * b2_, b2_);
        }
    }

    std::mutex init_mu_;
    std::mutex mu_;
    std::atomic<bool> started_{false};
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::vector<std::thread> threads_;
    const uint8_t* src13_ = nullptr;
    const uint8_t* src2_ = nullptr;
    uint8_t* dst13_ = nullptr;
    uint8_t* dst2_ = nullptr;
    size_t b13_ = 0;
    size_t b2_ = 0;
    const int64_t* ids_ = nullptr;
    size_t B_ = 0;
};

// Fast C++ gather of B selected experts from hugepage Zen-3 host bank into
// contiguous pinned staging tensors (releases GIL; 4 host-CCD threads with AVX2
// non-temporal streaming stores so it runs at ~60-80 GB/s without L3 pollution
// or contending with the 56 leased compute workers).
void py_gather_experts_to_pinned(
    int64_t handle,
    const std::vector<int64_t>& local_ids,
    torch::Tensor dst_w13_u8,
    torch::Tensor dst_w2_u8
) {
    TORCH_CHECK(handle != 0, "null CpuColdLayer handle");
    const auto* L = reinterpret_cast<const CpuColdLayer*>(handle);
    TORCH_CHECK(dst_w13_u8.device().is_cpu() && dst_w13_u8.dtype() == torch::kUInt8 && dst_w13_u8.is_contiguous());
    TORCH_CHECK(dst_w2_u8.device().is_cpu() && dst_w2_u8.dtype() == torch::kUInt8 && dst_w2_u8.is_contiguous());
    const size_t B = local_ids.size();
    if (B == 0) return;
    TORCH_CHECK(dst_w13_u8.numel() >= int64_t(B * L->w13_expert_bytes), "dst_w13_u8 too small");
    TORCH_CHECK(dst_w2_u8.numel() >= int64_t(B * L->w2_expert_bytes), "dst_w2_u8 too small");
    uint8_t* dst13 = dst_w13_u8.data_ptr<uint8_t>();
    uint8_t* dst2 = dst_w2_u8.data_ptr<uint8_t>();
    const size_t b13 = L->w13_expert_bytes;
    const size_t b2 = L->w2_expert_bytes;
    const uint8_t* src13 = L->w13_ptr;
    const uint8_t* src2 = L->w2_ptr;
    const int E = L->E_local;
    for (size_t i = 0; i < B; ++i) {
        TORCH_CHECK(local_ids[i] >= 0 && local_ids[i] < E, "local_id out of range");
    }
    py::gil_scoped_release release;
    HostGatherPool::instance().gather(src13, src2, dst13, dst2, b13, b2, local_ids.data(), B);
}

}  // namespace stargate::cold

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_pool", &stargate::cold::py_init_pool,
          "Initialize persistent Zen-3 worker pool and stargate-cpu-lease");
    m.def("pack_layer", &stargate::cold::py_pack_layer,
          "Pack N-first INT4 weights + BF16 g128 scales into hugepage Zen-3 AVX2 layout");
    m.def("destroy_layer", &stargate::cold::py_destroy_layer,
          "Release a CpuColdLayer handle");
    m.def("unpack_experts", &stargate::cold::py_unpack_experts,
          "Unpack selected local experts from Zen-3 layout back to N-first int32 for GPU Marlin repack");
    m.def("exec_fn_ptr", &stargate::cold::py_exec_fn_ptr,
          "Return C ABI ColdExecFn pointer for cudaLaunchHostFunc");
    m.def("start_doorbell", &stargate::cold::py_start_doorbell,
          "Start persistent host-CCD pinned-memory doorbell watcher for a ColdStaging");
    m.def("stop_doorbell", &stargate::cold::py_stop_doorbell,
          "Stop pinned-memory doorbell watcher before destroying ColdStaging");
    m.def("forward_cpu_direct", &stargate::cold::py_forward_cpu_direct,
          "Direct CPU-only W4A16 cold MoE forward (unit tests and microbenchmarks)");
    m.def("pool_stats", &stargate::cold::py_pool_stats,
          "Return live Zen-3 cold-expert pool counters");
    m.def("reset_stats", &stargate::cold::py_reset_stats,
          "Reset Zen-3 cold-expert pool counters");
    m.def("gather_experts_to_pinned", &stargate::cold::py_gather_experts_to_pinned,
          "Gather selected experts from hugepage Zen-3 bank into pinned host staging buffers");
}
