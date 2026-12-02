# SPDX-License-Identifier: Apache-2.0
"""Stage 2: 5995WX Zen-3 AVX2 W4A16 CPU cold-expert MoE orchestrator.

Replaces PCIe Gen3 UVA Marlin reads for cold experts with exact W4A16
(uint4b8 g128, BF16 scales/activations, FP32 accumulation) on Terra's 5995WX
cores arbitrated through `/dev/shm/stargate-cpu-lease`.

Env switches:
  * STARGATE_CPU_COLD_EXPERTS=1      : Enable Stage-2 CPU cold-expert path (default 0)
  * STARGATE_CPU_COLD_OVERLAP=1      : Overlap CPU cold experts on a side CUDA stream
                                       with Hot GPU Marlin (default 1; 0 = inline)
  * STARGATE_CPU_LEASE=1             : Arbitrate cores via /dev/shm/stargate-cpu-lease
                                       with tce and peer ranks (default 1)
  * STARGATE_CPU_COLD_CORES=<spec>   : Optional explicit CPU core list (e.g. "8-63")
  * STARGATE_CPU_COLD_MAX_TOKENS=2048: Staging capacity in tokens (allocated pre-capture)
  * STARGATE_PREFILL_GPU_STREAM=1    : Stage-3 hybrid prefill (stream heavy-hit cold
                                       experts over PCIe into GPU Marlin, overlapped
                                       with Zen-3 AVX2 on light-hit cold experts; eager
                                       prefill only, never inside CUDA graphs)
  * STARGATE_PREFILL_GPU_MIN_TOKENS=128 : Minimum batch size M to engage Stage-3 prefill
  * STARGATE_PREFILL_HYBRID_CPU=1    : Water-fill lightest cold experts onto Zen-3 CPU
                                       in parallel with PCIe GPU streaming (default 1)
  * STARGATE_PREFILL_BATCH_EXPERTS=32: Experts per ping-pong PCIe mini-batch
"""

from __future__ import annotations

import atexit
import logging
import os
from typing import Any

import torch

from vllm.stargate import env_flag

logger = logging.getLogger("vllm.stargate.cpu_cold_moe")

_CPU_OPS: Any = None
_CUDA_OPS: Any = None
_POOL_INITIALIZED = False
_STAGING_BY_KEY: dict[tuple[int, int], tuple[int, int, int]] = {}  # (dev_idx, K) -> (handle, max_tok, max_pairs)
_PREFILL_STREAMERS: dict[tuple[int, int, int, int], "_PrefillStreamer"] = {}  # (dev_idx, K, N, G)
_ATEXIT_REGISTERED = False


def prefill_gpu_stream_enabled() -> bool:
    return env_flag("STARGATE_PREFILL_GPU_STREAM", default=True)


def _prefill_min_tokens() -> int:
    return max(33, int(os.environ.get("STARGATE_PREFILL_GPU_MIN_TOKENS", "128")))


def _prefill_hybrid_cpu_enabled() -> bool:
    return env_flag("STARGATE_PREFILL_HYBRID_CPU", default=True)


def _prefill_pcie_ms() -> float:
    return float(os.environ.get("STARGATE_PREFILL_PCIE_MS", "0.28"))


def _prefill_cpu_pair_ms() -> float:
    return float(os.environ.get("STARGATE_PREFILL_CPU_PAIR_MS", "0.011"))


def _prefill_batch_experts() -> int:
    return max(8, int(os.environ.get("STARGATE_PREFILL_BATCH_EXPERTS", "32")))


def _get_cpu_ops() -> Any:
    global _CPU_OPS
    if _CPU_OPS is None:
        from vllm.stargate import _stargate_cpu_cold_moe as ops

        _CPU_OPS = ops
    return _CPU_OPS


def _get_cuda_ops() -> Any:
    global _CUDA_OPS
    if _CUDA_OPS is None:
        from vllm.stargate import _stargate_merlin_ops as ops

        _CUDA_OPS = ops
    return _CUDA_OPS


def overlap_enabled() -> bool:
    return env_flag("STARGATE_CPU_COLD_OVERLAP", default=True)


def _rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            from vllm.distributed.parallel_state import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            return int(get_tensor_model_parallel_rank()), int(get_tensor_model_parallel_world_size())
        except Exception:
            return int(torch.distributed.get_rank()), int(torch.distributed.get_world_size())
    rank = int(os.environ.get("STARGATE_CPU_COLD_RANK", "0"))
    ws = max(1, int(os.environ.get("STARGATE_CPU_COLD_WORLD_SIZE", "1")))
    return rank, ws


def ensure_pool_initialized() -> None:
    global _POOL_INITIALIZED
    if _POOL_INITIALIZED:
        return
    ops = _get_cpu_ops()
    rank, ws = _rank_world()
    cores = os.environ.get("STARGATE_CPU_COLD_CORES", "").strip()
    use_lease = env_flag("STARGATE_CPU_LEASE", default=True)
    ops.init_pool(rank, ws, cores, use_lease)
    st = ops.pool_stats()
    logger.info(
        "cpu_cold_moe: Zen-3 pool ready (rank=%d/%d, workers=%d, lease=%s, overlap=%s)",
        rank,
        ws,
        st["num_workers"],
        st["lease_active"],
        overlap_enabled(),
    )
    _POOL_INITIALIZED = True


def _cleanup_staging() -> None:
    if not _STAGING_BY_KEY:
        return
    try:
        cuda_ops = _get_cuda_ops()
    except Exception:
        return
    for handle, _, _ in list(_STAGING_BY_KEY.values()):
        try:
            cuda_ops.cold_staging_destroy(handle)
        except Exception:
            pass
    _STAGING_BY_KEY.clear()


def _get_or_create_staging(device: torch.device, K: int, min_tokens: int = 2048) -> tuple[int, int, int]:
    global _ATEXIT_REGISTERED
    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
    key = (dev_idx, K)
    entry = _STAGING_BY_KEY.get(key)
    if entry is not None:
        return entry
    env_max = int(os.environ.get("STARGATE_CPU_COLD_MAX_TOKENS", "2048"))
    try:
        from vllm.merlin import cold_experts as CE

        hint = max(CE._STATE.get("hint_tokens", 0), CE._hint_tokens())
    except Exception:
        hint = 0
    max_tokens = max(min_tokens, env_max, hint)
    max_pairs = max_tokens * 16  # covers up to top_k=16
    cuda_ops = _get_cuda_ops()
    with torch.cuda.device(device):
        handle = int(cuda_ops.cold_staging_create(max_tokens, max_pairs, K))
    entry = (handle, max_tokens, max_pairs)
    _STAGING_BY_KEY[key] = entry
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_staging)
        _ATEXIT_REGISTERED = True
    logger.info(
        "cpu_cold_moe: allocated pinned UVA ColdStaging on cuda:%d (max_tokens=%d, max_pairs=%d, K=%d)",
        dev_idx,
        max_tokens,
        max_pairs,
        K,
    )
    return entry


class CpuColdLayer:
    """Owns one MoE layer's Zen-3 AVX2 INT4 host bank and its CUDA callback ctx."""

    def __init__(
        self,
        layer_idx: int,
        E_local: int,
        K: int,
        N: int,
        handle: int,
        w13_zen3: torch.Tensor,
        w2_zen3: torch.Tensor,
        s13_zen3: torch.Tensor,
        s2_zen3: torch.Tensor,
    ) -> None:
        self.layer_idx = layer_idx
        self.E_local = E_local
        self.K = K
        self.N = N
        self.handle = handle
        self.w13_zen3 = w13_zen3
        self.w2_zen3 = w2_zen3
        self.s13_zen3 = s13_zen3
        self.s2_zen3 = s2_zen3
        self._cb_by_dev: dict[int, tuple[int, int]] = {}  # dev_idx -> (cb_ctx_handle, staging_handle)

    def w13_marlin_shape_view(self) -> torch.Tensor:
        """Zero-copy int32 view matching Marlin shape (E, K // 16, 2*N * 2)."""
        return self.w13_zen3.view(torch.int32).view(self.E_local, self.K // 16, self.N * 4)

    def w2_marlin_shape_view(self) -> torch.Tensor:
        """Zero-copy int32 view matching Marlin shape (E, N // 16, K * 2)."""
        return self.w2_zen3.view(torch.int32).view(self.E_local, self.N // 16, self.K * 2)

    def ensure_cuda_ctx(self, device: torch.device) -> tuple[int, int]:
        dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
        entry = self._cb_by_dev.get(dev_idx)
        if entry is not None:
            return entry
        staging_handle, _, _ = _get_or_create_staging(device, self.K)
        cpu_ops = _get_cpu_ops()
        cuda_ops = _get_cuda_ops()
        cb_ctx = int(cuda_ops.cold_callback_ctx_create(self.handle, staging_handle, int(cpu_ops.exec_fn_ptr())))
        entry = (cb_ctx, staging_handle)
        self._cb_by_dev[dev_idx] = entry
        return entry

    def unpack_experts_to_nfirst(self, local_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _get_cpu_ops().unpack_experts(self.handle, local_ids)

    def forward_cpu_direct(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        cold_map: torch.Tensor,
        mul_topk_weights_in_gemm2: bool = True,
        apply_router_weight_on_input: bool = False,
    ) -> torch.Tensor:
        ensure_pool_initialized()
        return _get_cpu_ops().forward_cpu_direct(
            self.handle,
            hidden_states,
            topk_ids,
            topk_weights,
            cold_map,
            mul_topk_weights_in_gemm2,
            apply_router_weight_on_input,
        )

    def close(self) -> None:
        if self._cb_by_dev:
            try:
                cuda_ops = _get_cuda_ops()
                for cb_ctx, _ in self._cb_by_dev.values():
                    cuda_ops.cold_callback_ctx_destroy(cb_ctx)
            except Exception:
                pass
            self._cb_by_dev.clear()
        if self.handle:
            try:
                _get_cpu_ops().destroy_layer(self.handle)
            except Exception:
                pass
            self.handle = 0

    def __del__(self) -> None:
        self.close()


def create_layer(
    layer_idx: int,
    w13_nfirst: torch.Tensor,
    w2_nfirst: torch.Tensor,
    s13_nfirst: torch.Tensor,
    s2_nfirst: torch.Tensor,
    group_size: int = 128,
) -> CpuColdLayer:
    """Pack one layer's N-first INT4 weights and BF16 g128 scales into a
    hugepage-backed Zen-3 AVX2 host bank."""
    if group_size != 128:
        raise ValueError(f"cpu_cold_moe requires group_size=128, got {group_size}")
    ensure_pool_initialized()
    ops = _get_cpu_ops()
    E_local = int(w13_nfirst.size(0))
    N = int(w13_nfirst.size(1)) // 2
    K = int(w13_nfirst.size(2)) * 8
    handle, w13_zen3, w2_zen3, s13_zen3, s2_zen3 = ops.pack_layer(
        layer_idx,
        w13_nfirst.contiguous(),
        w2_nfirst.contiguous(),
        s13_nfirst.contiguous(),
        s2_nfirst.contiguous(),
    )
    return CpuColdLayer(
        layer_idx=layer_idx,
        E_local=E_local,
        K=K,
        N=N,
        handle=int(handle),
        w13_zen3=w13_zen3,
        w2_zen3=w2_zen3,
        s13_zen3=s13_zen3,
        s2_zen3=s2_zen3,
    )


class _PrefillStreamer:
    """Double-buffered ping-pong PCIe streamer for Stage-3 hybrid prefill.

    Streams heavy-hit cold experts from the existing hugepage Zen-3 host bank
    through a 2-slot pinned host ring (150 MiB) into 2 GPU raw slots (150 MiB),
    converts Zen-3 -> K-first on GPU (`zen3_to_kfirst_u4`, ~0.16 ms @ 936 GB/s),
    repacks to Marlin (`gptq_marlin_moe_repack`, ~0.25 ms), and executes
    `_fused_marlin_moe` on RTX 3090 Tensor Cores while 5995WX Zen-3 AVX2
    computes the lightest cold experts in parallel on `cold_stream`.

    Only engaged on eager prefill (`M >= STARGATE_PREFILL_GPU_MIN_TOKENS`,
    never during CUDA graph capture or decode). Zero duplicate host bank RAM.
    """

    def __init__(self, device: torch.device, K: int, N: int, G: int, batch_experts: int) -> None:
        self.device = device
        self.K = K
        self.N = N
        self.G = G
        self.B = batch_experts
        g1 = K // 128
        g2 = N // 128
        nb13 = (2 * N) // 8
        nb2 = K // 8
        self.h2d_stream = torch.cuda.Stream(device=device)
        self.pin_w13 = [
            torch.empty((batch_experts, nb13, g1, 32, 16), dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
        self.pin_w2 = [
            torch.empty((batch_experts, nb2, g2, 32, 16), dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
        self.dev_w13 = [
            torch.empty((batch_experts, nb13, g1, 32, 16), dtype=torch.uint8, device=device)
            for _ in range(2)
        ]
        self.dev_w2 = [
            torch.empty((batch_experts, nb2, g2, 32, 16), dtype=torch.uint8, device=device)
            for _ in range(2)
        ]
        # Shared K-first int32 scratch: max(B * (K/8) * 2N, B * (N/8) * K) = B * (K/8) * 2N (50 MiB for B=32).
        kfirst_elems = max(batch_experts * (K // 8) * (2 * N), batch_experts * (N // 8) * K)
        self.kfirst_buf = torch.empty((kfirst_elems,), dtype=torch.int32, device=device)

        self.counts_g = torch.empty((G,), dtype=torch.int32, device=device)
        self.counts_pair_host = torch.empty((2, G), dtype=torch.int32, pin_memory=True)
        self.ev_counts = torch.cuda.Event()

        self.cpu_map_host = torch.empty((G,), dtype=torch.int32, pin_memory=True)
        self.cpu_map_dev = torch.empty((G,), dtype=torch.int32, device=device)

        self.batch_map_host = [torch.empty((G,), dtype=torch.int32, pin_memory=True) for _ in range(2)]
        self.batch_map_dev = [torch.empty((G,), dtype=torch.int32, device=device) for _ in range(2)]
        self.batch_lids_host = [torch.empty((batch_experts,), dtype=torch.int64, pin_memory=True) for _ in range(2)]
        self.batch_lids_dev = [torch.empty((batch_experts,), dtype=torch.int64, device=device) for _ in range(2)]

        self.h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
        self.consume_done = [torch.cuda.Event(), torch.cuda.Event()]
        self.h2d_used = [False, False]
        self.consume_used = [False, False]

        # Optional 2-slot ping-pong buffers when STARGATE_HOST_COLD_SCALES=1
        # parks full Marlin scales in pinned host RAM (~4.8 MiB VRAM total).
        self.pin_s1: list[torch.Tensor] | None = None
        self.pin_s2: list[torch.Tensor] | None = None
        self.dev_s1: list[torch.Tensor] | None = None
        self.dev_s2: list[torch.Tensor] | None = None
        self._scale_spec: tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.dtype] | None = None

    def ensure_scale_buffers(
        self,
        s1_tail: tuple[int, ...],
        s2_tail: tuple[int, ...],
        s1_dtype: torch.dtype,
        s2_dtype: torch.dtype,
    ) -> None:
        spec = (s1_tail, s2_tail, s1_dtype, s2_dtype)
        if self._scale_spec == spec and self.pin_s1 is not None:
            return
        with torch.cuda.device(self.device):
            self.pin_s1 = [
                torch.empty((self.B, *s1_tail), dtype=s1_dtype, pin_memory=True)
                for _ in range(2)
            ]
            self.pin_s2 = [
                torch.empty((self.B, *s2_tail), dtype=s2_dtype, pin_memory=True)
                for _ in range(2)
            ]
            self.dev_s1 = [
                torch.empty((self.B, *s1_tail), dtype=s1_dtype, device=self.device)
                for _ in range(2)
            ]
            self.dev_s2 = [
                torch.empty((self.B, *s2_tail), dtype=s2_dtype, device=self.device)
                for _ in range(2)
            ]
        self._scale_spec = spec


def _get_or_create_prefill_streamer(
    device: torch.device, K: int, N: int, G: int
) -> _PrefillStreamer:
    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
    key = (dev_idx, K, N, G)
    st = _PREFILL_STREAMERS.get(key)
    if st is not None:
        return st
    B = _prefill_batch_experts()
    with torch.cuda.device(device):
        st = _PrefillStreamer(device, K, N, G, B)
    _PREFILL_STREAMERS[key] = st
    logger.info(
        "cpu_cold_moe: allocated Stage-3 hybrid prefill streamer on cuda:%d "
        "(B=%d, K=%d, N=%d, G=%d, hybrid_cpu=%s, min_tok=%d)",
        dev_idx,
        B,
        K,
        N,
        G,
        _prefill_hybrid_cpu_enabled(),
        _prefill_min_tokens(),
    )
    return st


def _partition_cold_experts(
    active: list[tuple[int, int, int]],
    hybrid_cpu: bool,
    max_cpu_pairs: int,
    t_pcie_ms: float,
    t_cpu_pair_ms: float,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Roofline water-filling partition of active cold experts (sorted descending by count).

    Returns ``(gpu_list, cpu_list)`` where heavy-hit experts stream to GPU Marlin
    (constant PCIe cost per expert) and light-hit experts run in parallel on
    5995WX Zen-3 AVX2 (linear FLOP cost in token-pair count).
    """
    if not active:
        return [], []
    if not hybrid_cpu or max_cpu_pairs <= 0:
        return active, []
    gpu_n = len(active)
    cpu_pairs = 0
    cpu_list: list[tuple[int, int, int]] = []
    split_idx = len(active)
    for idx in range(len(active) - 1, -1, -1):
        c, g, le = active[idx]
        if cpu_pairs + c > max_cpu_pairs:
            break
        t_cpu_new = (cpu_pairs + c) * t_cpu_pair_ms
        t_gpu_new = (gpu_n - 1) * t_pcie_ms
        if t_cpu_new <= t_gpu_new + t_pcie_ms * 0.5:
            cpu_list.append((c, g, le))
            cpu_pairs += c
            gpu_n -= 1
            split_idx = idx
        else:
            break
    return active[:split_idx], cpu_list


def _run_split_prefill_hybrid(
    split: Any,
    gemms: Any,
    kw: dict[str, Any],
    split_align: Any,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Stage-3 eager hybrid prefill: overlapped Hot GPU + Zen-3 CPU (light cold) + PCIe GPU Marlin (heavy cold)."""
    import vllm._custom_ops as vllm_ops

    hs: torch.Tensor = kw["hidden_states"]
    topk_ids: torch.Tensor = kw["topk_ids"]
    topk_weights: torch.Tensor = kw["topk_weights"]
    mul_in_gemm2 = bool(kw.get("mul_topk_weights_in_gemm2", True))
    mul_on_input = bool(kw.get("apply_router_weight_on_input", False))

    cpu_layer: CpuColdLayer = split.cpu_layer
    cuda_ops = _get_cuda_ops()
    cpu_ops = _get_cpu_ops()
    K = cpu_layer.K
    N = cpu_layer.N
    G = int(split.cold_map.numel())
    M = int(hs.size(0))
    topk = int(topk_ids.size(1))

    streamer = _get_or_create_prefill_streamer(hs.device, K, N, G)
    main_stream = torch.cuda.current_stream(hs.device)

    # 1. Count active cold experts on GPU (~5 us) and pull [counts, cold_map] (4 KiB) to pinned host.
    cuda_ops.cold_count_experts(topk_ids, split.cold_map, streamer.counts_g)
    streamer.counts_pair_host[0].copy_(streamer.counts_g, non_blocking=True)
    streamer.counts_pair_host[1].copy_(split.cold_map, non_blocking=True)
    streamer.ev_counts.record(main_stream)
    streamer.ev_counts.synchronize()

    counts_list = streamer.counts_pair_host[0].tolist()
    cmap_list = streamer.counts_pair_host[1].tolist()
    active = [
        (c, g, le)
        for g, (c, le) in enumerate(zip(counts_list, cmap_list))
        if c > 0 and le >= 0
    ]
    active.sort(key=lambda item: item[0], reverse=True)

    # Check ColdStaging capacity for the CPU half.
    cb_ctx, staging = cpu_layer.ensure_cuda_ctx(hs.device)
    dev_idx = int(hs.device.index if hs.device.index is not None else torch.cuda.current_device())
    _, st_max_tok, st_max_pairs = _STAGING_BY_KEY[(dev_idx, K)]
    can_use_cpu = _prefill_hybrid_cpu_enabled() and (M <= st_max_tok) and (M * topk <= st_max_pairs)
    gpu_list, cpu_list = _partition_cold_experts(
        active,
        hybrid_cpu=can_use_cpu,
        max_cpu_pairs=st_max_pairs if can_use_cpu else 0,
        t_pcie_ms=_prefill_pcie_ms(),
        t_cpu_pair_ms=_prefill_cpu_pair_ms(),
    )

    # 2. Launch CPU Zen-3 AVX2 on cold_stream FIRST so all 56 cores overlap with Hot GPU + PCIe streaming.
    has_cpu = len(cpu_list) > 0
    if has_cpu:
        streamer.cpu_map_host.fill_(-1)
        for _, g, le in cpu_list:
            streamer.cpu_map_host[g] = le
        streamer.cpu_map_dev.copy_(streamer.cpu_map_host, non_blocking=True)
        cuda_ops.cold_pack_inputs(
            hs,
            topk_ids,
            topk_weights,
            streamer.cpu_map_dev,
            staging,
            mul_in_gemm2,
            mul_on_input,
        )
        cuda_ops.cold_launch_host(cb_ctx, staging, True)

    # 3. Execute Hot GPU Marlin on main_stream into shared `rows`.
    common = dict(kw)
    common["output"] = rows
    if split_align.hot is not None:
        gemms(
            **{
                **common,
                "w1": split.hot_w1,
                "w2": split.hot_w2,
                "w1_scale": split.hot_s1,
                "w2_scale": split.hot_s2,
                "expert_map": split.hot_map,
                "sorted_token_ids": split_align.hot[0],
                "expert_ids": split_align.hot[1],
                "num_tokens_post_padded": split_align.hot[2],
            }
        )

    # 4. Double-buffered ping-pong PCIe streaming of heavy-hit cold experts -> GPU Marlin.
    if gpu_list:
        B = streamer.B
        batches = [gpu_list[i : i + B] for i in range(0, len(gpu_list), B)]
        n_batches = len(batches)
        h2d = streamer.h2d_stream
        host_scales = split.scale1.device.type == "cpu" or split.scale2.device.type == "cpu"
        if host_scales:
            streamer.ensure_scale_buffers(
                tuple(split.scale1.shape[1:]),
                tuple(split.scale2.shape[1:]),
                split.scale1.dtype,
                split.scale2.dtype,
            )

        def enqueue_h2d(bi: int) -> None:
            slot = bi & 1
            batch = batches[bi]
            cur_b = len(batch)
            lids = [le for _, _, le in batch]
            if streamer.h2d_used[slot]:
                streamer.h2d_done[slot].synchronize()
            cpu_ops.gather_experts_to_pinned(
                cpu_layer.handle,
                lids,
                streamer.pin_w13[slot],
                streamer.pin_w2[slot],
            )
            b_map_h = streamer.batch_map_host[slot]
            b_map_h.fill_(-1)
            for local_slot, (_, g, _) in enumerate(batch):
                b_map_h[g] = local_slot
            b_lids_h = streamer.batch_lids_host[slot]
            for local_slot, le in enumerate(lids):
                b_lids_h[local_slot] = le
            if host_scales:
                lids_cpu = b_lids_h[:cur_b]
                if split.scale1.device.type == "cpu":
                    torch.index_select(split.scale1, 0, lids_cpu, out=streamer.pin_s1[slot][:cur_b])
                if split.scale2.device.type == "cpu":
                    torch.index_select(split.scale2, 0, lids_cpu, out=streamer.pin_s2[slot][:cur_b])
            with torch.cuda.stream(h2d):
                if streamer.consume_used[slot]:
                    h2d.wait_event(streamer.consume_done[slot])
                streamer.dev_w13[slot][:cur_b].copy_(streamer.pin_w13[slot][:cur_b], non_blocking=True)
                streamer.dev_w2[slot][:cur_b].copy_(streamer.pin_w2[slot][:cur_b], non_blocking=True)
                streamer.batch_map_dev[slot].copy_(b_map_h, non_blocking=True)
                if host_scales:
                    if split.scale1.device.type == "cpu":
                        streamer.dev_s1[slot][:cur_b].copy_(streamer.pin_s1[slot][:cur_b], non_blocking=True)
                    if split.scale2.device.type == "cpu":
                        streamer.dev_s2[slot][:cur_b].copy_(streamer.pin_s2[slot][:cur_b], non_blocking=True)
                if split.scale1.device.type != "cpu" or split.scale2.device.type != "cpu":
                    streamer.batch_lids_dev[slot][:cur_b].copy_(b_lids_h[:cur_b], non_blocking=True)
                streamer.h2d_done[slot].record(h2d)
                streamer.h2d_used[slot] = True

        # Prime ping-pong pipeline while Hot GPU Marlin executes on main_stream.
        enqueue_h2d(0)
        if n_batches > 1:
            enqueue_h2d(1)

        k_words_13 = K // 8
        n_words_2 = N // 8
        for bi in range(n_batches):
            slot = bi & 1
            cur_b = len(batches[bi])
            main_stream.wait_event(streamer.h2d_done[slot])

            kf13 = streamer.kfirst_buf[: cur_b * k_words_13 * (2 * N)].view(cur_b, k_words_13, 2 * N)
            cuda_ops.zen3_to_kfirst_u4(streamer.dev_w13[slot][:cur_b], kf13)
            w1_marlin = vllm_ops.gptq_marlin_moe_repack(kf13, K, 2 * N, 4, is_a_8bit=False)

            kf2 = streamer.kfirst_buf[: cur_b * n_words_2 * K].view(cur_b, n_words_2, K)
            cuda_ops.zen3_to_kfirst_u4(streamer.dev_w2[slot][:cur_b], kf2)
            w2_marlin = vllm_ops.gptq_marlin_moe_repack(kf2, N, K, 4, is_a_8bit=False)

            if split.scale1.device.type == "cpu":
                s1_batch = streamer.dev_s1[slot][:cur_b]
            else:
                s1_batch = split.scale1.index_select(0, streamer.batch_lids_dev[slot][:cur_b])
            if split.scale2.device.type == "cpu":
                s2_batch = streamer.dev_s2[slot][:cur_b]
            else:
                s2_batch = split.scale2.index_select(0, streamer.batch_lids_dev[slot][:cur_b])
            b_map = streamer.batch_map_dev[slot]

            b_align = split_align.align(
                topk_ids,
                split_align.block_size,
                split_align.num_experts,
                b_map,
                *split_align.align_args,
                **split_align.align_kwargs,
            )
            gemms(
                **{
                    **common,
                    "w1": w1_marlin,
                    "w2": w2_marlin,
                    "w1_scale": s1_batch,
                    "w2_scale": s2_batch,
                    "expert_map": b_map,
                    "sorted_token_ids": b_align[0],
                    "expert_ids": b_align[1],
                    "num_tokens_post_padded": b_align[2],
                }
            )
            streamer.consume_done[slot].record(main_stream)
            streamer.consume_used[slot] = True

            if bi + 2 < n_batches:
                enqueue_h2d(bi + 2)

    # 5. Join overlapped Zen-3 CPU cold outputs and scatter into shared `rows`.
    if has_cpu:
        cuda_ops.cold_join_and_scatter(rows, staging, True)
    return rows


def run_split(
    split: Any,
    gemms: Any,
    kw: dict[str, Any],
    split_align: Any,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Execute hot experts on GPU Marlin overlapped with cold experts on 5995WX AVX2
    (decode / CUDA graphs) or Stage-3 hybrid PCIe GPU Marlin + Zen-3 AVX2 (eager prefill)."""
    hs: torch.Tensor = kw["hidden_states"]
    if (
        prefill_gpu_stream_enabled()
        and hs.size(0) >= _prefill_min_tokens()
        and split_align.align is not None
        and not torch.cuda.is_current_stream_capturing()
    ):
        return _run_split_prefill_hybrid(split, gemms, kw, split_align, rows)

    topk_ids: torch.Tensor = kw["topk_ids"]
    topk_weights: torch.Tensor = kw["topk_weights"]
    mul_in_gemm2 = bool(kw.get("mul_topk_weights_in_gemm2", True))
    mul_on_input = bool(kw.get("apply_router_weight_on_input", False))

    cpu_layer: CpuColdLayer = split.cpu_layer
    cuda_ops = _get_cuda_ops()
    cb_ctx, staging = cpu_layer.ensure_cuda_ctx(hs.device)
    use_overlap = overlap_enabled() and (split_align.hot is not None)

    # 1. Pack cold routing metadata + unique cold token activations to pinned UVA staging.
    cuda_ops.cold_pack_inputs(
        hs,
        topk_ids,
        topk_weights,
        split.cold_map,
        staging,
        mul_in_gemm2,
        mul_on_input,
    )

    # 2. If overlapping: fork cold_stream & enqueue Zen-3 CPU callback before Hot GPU Marlin.
    if use_overlap:
        cuda_ops.cold_launch_host(cb_ctx, staging, True)

    # 3. Execute Hot GPU Marlin on main_stream into `rows`.
    if split_align.hot is not None:
        common = dict(kw)
        common["output"] = rows
        gemms(
            **{
                **common,
                "w1": split.hot_w1,
                "w2": split.hot_w2,
                "w1_scale": split.hot_s1,
                "w2_scale": split.hot_s2,
                "expert_map": split.hot_map,
                "sorted_token_ids": split_align.hot[0],
                "expert_ids": split_align.hot[1],
                "num_tokens_post_padded": split_align.hot[2],
            }
        )

    # 4. If not overlapping: enqueue Zen-3 CPU callback inline on main_stream.
    if not use_overlap:
        cuda_ops.cold_launch_host(cb_ctx, staging, False)

    # 5. Join cold_stream (if overlapped) and scatter compact cold rows into `rows`.
    cuda_ops.cold_join_and_scatter(rows, staging, use_overlap)
    return rows


def adaptive_copy_hot_weights(
    split: Any,
    cand_l: torch.Tensor,
    vic_r: torch.Tensor,
    swap: torch.Tensor,
) -> None:
    """Promote swapped cold experts from the Zen-3 CPU bank into GPU Marlin hot slots.

    Called between steps (outside CUDA graphs) by ``cold_experts.swap_round``.
    Unpacks only the ``<= SWAPS`` (typically 0..4) active candidates back to
    N-first on CPU, uploads them to GPU, and Marlin-repacks them in place.
    """
    # Single stacked D2H sync for both swap flags and candidate local IDs.
    meta_cpu = torch.stack((swap.to(torch.int64), cand_l.to(torch.int64)), dim=0).detach().to("cpu")
    swap_list = meta_cpu[0].tolist()
    active_pos = [i for i, flag in enumerate(swap_list) if flag]
    if not active_pos:
        return

    from vllm.merlin import moe_repack_chunk

    dev = split.hot_w1.device
    cand_active = meta_cpu[1][active_pos]
    vic_active = vic_r[active_pos]

    cpu_layer: CpuColdLayer = split.cpu_layer
    w13_nf_cpu, w2_nf_cpu = cpu_layer.unpack_experts_to_nfirst(cand_active)

    repack_chunk = moe_repack_chunk.chunk_bytes() or (64 << 20)
    w13_marlin = moe_repack_chunk.repack_qweight(
        w13_nf_cpu.to(dev, non_blocking=False).contiguous(),
        num_bits=4,
        pack_factor=8,
        is_a_8bit=False,
        fp8_preprocess=False,
        max_chunk_bytes=repack_chunk,
    )
    w2_marlin = moe_repack_chunk.repack_qweight(
        w2_nf_cpu.to(dev, non_blocking=False).contiguous(),
        num_bits=4,
        pack_factor=8,
        is_a_8bit=False,
        fp8_preprocess=False,
        max_chunk_bytes=repack_chunk,
    )
    split.hot_w1.index_copy_(0, vic_active, w13_marlin)
    split.hot_w2.index_copy_(0, vic_active, w2_marlin)
    if split.scale1.device.type == "cpu" and split.hot_s1 is not None:
        split.hot_s1.index_copy_(
            0, vic_active, split.scale1.index_select(0, cand_active).to(dev, non_blocking=False)
        )
    if split.scale2.device.type == "cpu" and split.hot_s2 is not None:
        split.hot_s2.index_copy_(
            0, vic_active, split.scale2.index_select(0, cand_active).to(dev, non_blocking=False)
        )


def pool_stats() -> dict[str, Any]:
    return dict(_get_cpu_ops().pool_stats())
