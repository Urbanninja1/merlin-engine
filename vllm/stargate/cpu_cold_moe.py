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
_ATEXIT_REGISTERED = False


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


def run_split(
    split: Any,
    gemms: Any,
    kw: dict[str, Any],
    split_align: Any,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Execute hot experts on GPU Marlin overlapped with cold experts on 5995WX AVX2."""
    hs: torch.Tensor = kw["hidden_states"]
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


def pool_stats() -> dict[str, Any]:
    return dict(_get_cpu_ops().pool_stats())
