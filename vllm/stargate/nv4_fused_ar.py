"""Phase 4B / Stargate 3.0.2.3: Deterministic FP32 NV4 P2P AllReduce + ResidualAdd
+ RMSNorm / Qwen3.5 Zero-Centered GemmaRMSNorm.

Supports:
  * TP=2 (single NVLink pair, or each NVLink pair inside TP2 x PP2 on 4 cards)
  * TP=4 across 2 NVLink pairs (hierarchical Stage-1 NV4 P2P inside each pair +
    Stage-2 pinned UVA host-ring exchange between the two pairs — cuts PCIe
    writes in half and guarantees 100% deterministic FP32 reduction order).

Env switches:
  * STARGATE_NV4_FUSED_AR=1 (default 0): Enable fused NV4 AR + ResidualAdd + norm.
  * STARGATE_NV4_MAX_TOKENS=64 (default 64): Max M for NV4 ring (larger M falls
    back to stock AR + single-kernel fused_add_*_rmsnorm_bf16).
"""
from __future__ import annotations

import atexit
import ctypes
from multiprocessing import shared_memory
import os
import uuid
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.stargate import env_flag

logger = init_logger(__name__)

NV4_MAX_TOKENS = int(os.environ.get("STARGATE_NV4_MAX_TOKENS", "64"))


def nv4_fused_ar_enabled() -> bool:
    return env_flag("STARGATE_NV4_FUSED_AR", default=False)


_NV4_OPS: Any = None
_NV4_INIT_ATTEMPTED = False
_NV4_AVAILABLE = False
_NV4_TP_SIZE = 1
_NV4_SHM: shared_memory.SharedMemory | None = None


def _cleanup_shm(shm: shared_memory.SharedMemory, unlink: bool) -> None:
    try:
        shm.close()
    except Exception:  # noqa: BLE001
        pass
    if unlink:
        try:
            shm.unlink()
        except Exception:  # noqa: BLE001
            pass


def _discover_nvlink_pairs(devs: list[int], local_rank: int, cpu_group: Any) -> list[tuple[int, int]] | None:
    """Partition 4 TP ranks into two direct-P2P NVLink pairs, deterministically."""
    n = len(devs)
    my_dev = devs[local_rank]
    my_peers = [
        r for r in range(n)
        if r != local_rank and devs[r] != my_dev and torch.cuda.can_device_access_peer(my_dev, devs[r])
    ]
    all_peers: list[list[int]] = [[] for _ in range(n)]
    dist.all_gather_object(all_peers, my_peers, group=cpu_group)

    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for r in range(n):
        if r in used:
            continue
        partner = None
        for cand in sorted(all_peers[r]):
            if cand not in used and r in all_peers[cand]:
                partner = cand
                break
        if partner is None:
            return None
        pairs.append((r, partner))
        used.add(r)
        used.add(partner)
    return pairs if len(pairs) == n // 2 else None


def ensure_nv4_ipc_initialized(hidden_size: int = 5120) -> bool:
    """Connect 2-rank NV4 IPC ring (or hierarchical 2xNV4 TP=4 ring) once per process."""
    global _NV4_OPS, _NV4_INIT_ATTEMPTED, _NV4_AVAILABLE, _NV4_TP_SIZE, _NV4_SHM
    if _NV4_INIT_ATTEMPTED:
        return _NV4_AVAILABLE
    _NV4_INIT_ATTEMPTED = True
    try:
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            get_tp_group,
        )
        from vllm.stargate import _stargate_merlin_ops as ops

        tp_size = get_tensor_model_parallel_world_size()
        if tp_size not in (2, 4):
            logger.info("nv4_fused_ar: tp_size=%d not in (2, 4); disabled", tp_size)
            return False
        tp_rank = get_tensor_model_parallel_rank()
        tp_group = get_tp_group()
        cpu_group = tp_group.cpu_group

        local_dev = int(torch.cuda.current_device())
        devs: list[int] = [0] * tp_size
        dist.all_gather_object(devs, local_dev, group=cpu_group)

        if tp_size == 2:
            peer_dev = devs[1 - tp_rank]
            if local_dev == peer_dev or not torch.cuda.can_device_access_peer(local_dev, peer_dev):
                logger.warning("nv4_fused_ar: CUDA P2P unavailable (%d <-> %d); disabled", local_dev, peer_dev)
                return False
            bh, fh = ops.nv4_ipc_alloc(NV4_MAX_TOKENS, hidden_size, tp_rank)
            my_handles = (bh.numpy().tobytes(), fh.numpy().tobytes())
            all_handles: list[Any] = [None, None]
            dist.all_gather_object(all_handles, my_handles, group=cpu_group)
            peer_bh_b, peer_fh_b = all_handles[1 - tp_rank]
            ops.nv4_ipc_connect(
                torch.frombuffer(bytearray(peer_bh_b), dtype=torch.uint8),
                torch.frombuffer(bytearray(peer_fh_b), dtype=torch.uint8),
            )
            dist.barrier(group=cpu_group)
            _NV4_OPS = ops
            _NV4_TP_SIZE = 2
            _NV4_AVAILABLE = True
            logger.info(
                "nv4_fused_ar: connected 2-rank NV4 IPC ring (rank=%d dev=%d<->%d, max_tokens=%d, hidden=%d)",
                tp_rank, local_dev, peer_dev, NV4_MAX_TOKENS, hidden_size,
            )
            return True

        # tp_size == 4: hierarchical 2 x NV4 pairs + pinned UVA host cross-pair ring.
        if not hasattr(ops, "nv4_tp4_host_connect"):
            logger.info("nv4_fused_ar: tp_size=4 op unavailable; disabled")
            return False
        pairs = _discover_nvlink_pairs(devs, tp_rank, cpu_group)
        if not pairs:
            logger.warning("nv4_fused_ar: tp_size=4 could not partition devices %s into 2 P2P pairs; disabled", devs)
            return False
        pair_id = -1
        local_pair_rank = -1
        peer_tp_rank = -1
        for pid, (r0, r1) in enumerate(pairs):
            if tp_rank == r0:
                pair_id, local_pair_rank, peer_tp_rank = pid, 0, r1
            elif tp_rank == r1:
                pair_id, local_pair_rank, peer_tp_rank = pid, 1, r0
        assert pair_id in (0, 1) and local_pair_rank in (0, 1) and peer_tp_rank >= 0

        # Stage 1: connect each NVLink pair's direct NV4 IPC ring.
        bh, fh = ops.nv4_ipc_alloc(NV4_MAX_TOKENS, hidden_size, local_pair_rank)
        my_handles = (bh.numpy().tobytes(), fh.numpy().tobytes())
        all_handles4: list[Any] = [None] * 4
        dist.all_gather_object(all_handles4, my_handles, group=cpu_group)
        peer_bh_b, peer_fh_b = all_handles4[peer_tp_rank]
        ops.nv4_ipc_connect(
            torch.frombuffer(bytearray(peer_bh_b), dtype=torch.uint8),
            torch.frombuffer(bytearray(peer_fh_b), dtype=torch.uint8),
        )

        # Stage 2: allocate and register shared pinned UVA cross-pair host ring.
        shm_bytes = int(ops.nv4_tp4_required_shm_bytes(NV4_MAX_TOKENS, hidden_size))
        shm_name_box: list[str | None] = [None]
        if tp_rank == 0:
            shm_name = f"sg_nv4_tp4_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            shm = shared_memory.SharedMemory(name=shm_name, create=True, size=shm_bytes)
            shm.buf[:shm_bytes] = b"\x00" * shm_bytes
            shm_name_box[0] = shm_name
            _NV4_SHM = shm
            atexit.register(_cleanup_shm, shm, True)
        dist.broadcast_object_list(shm_name_box, src=0, group=cpu_group)
        if tp_rank != 0:
            shm = shared_memory.SharedMemory(name=str(shm_name_box[0]), create=False)
            _NV4_SHM = shm
            atexit.register(_cleanup_shm, shm, False)

        assert _NV4_SHM is not None
        host_ptr = ctypes.addressof(ctypes.c_char.from_buffer(_NV4_SHM.buf))
        ops.nv4_tp4_host_connect(int(host_ptr), shm_bytes, int(pair_id))
        dist.barrier(group=cpu_group)

        _NV4_OPS = ops
        _NV4_TP_SIZE = 4
        _NV4_AVAILABLE = True
        logger.info(
            "nv4_fused_ar: connected hierarchical 2xNV4 TP=4 ring "
            "(tp_rank=%d pair=%d local_rank=%d dev=%d<->%d pairs=%s shm=%.1f MiB, max_tokens=%d, hidden=%d)",
            tp_rank, pair_id, local_pair_rank, local_dev, devs[peer_tp_rank],
            pairs, shm_bytes / (1024**2), NV4_MAX_TOKENS, hidden_size,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("nv4_fused_ar: init failed (%s); falling back to stock AR", exc)
        return False


def _run_nv4_ar_add_rmsnorm(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    is_gemma: bool,
) -> torch.Tensor:
    m, h = inp.shape[0], inp.shape[-1]
    if (
        _NV4_AVAILABLE
        and inp.is_cuda
        and inp.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and m <= NV4_MAX_TOKENS
        and inp.ndim == 2
        and residual.ndim == 2
        and residual.is_contiguous()
        and h % 8 == 0
    ):
        out = torch.empty_like(inp)
        fn = _NV4_OPS.nv4_ar_add_rmsnorm_qwen35 if is_gemma else _NV4_OPS.nv4_ar_add_rmsnorm_std
        fn(inp.contiguous(), residual, weight.contiguous(), out, eps)
        return out

    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce

    reduced = tensor_model_parallel_all_reduce(inp)
    if (
        _NV4_OPS is not None
        and reduced.is_cuda
        and reduced.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and reduced.ndim == 2
        and residual.ndim == 2
        and residual.is_contiguous()
        and h % 8 == 0
    ):
        out = torch.empty_like(reduced)
        fn = _NV4_OPS.fused_add_gemma_rmsnorm_bf16 if is_gemma else _NV4_OPS.fused_add_rmsnorm_bf16
        fn(reduced.contiguous(), residual, weight.contiguous(), out, eps)
        return out

    from vllm import ir

    w_eff = (weight.float() + 1.0) if is_gemma else weight
    out, new_res = ir.ops.fused_add_rms_norm(reduced, residual, w_eff, eps)
    if new_res.data_ptr() != residual.data_ptr():
        residual.copy_(new_res)
    return out


@torch.library.custom_op("stargate_merlin::nv4_ar_add_rmsnorm", mutates_args=("residual",))
def nv4_ar_add_rmsnorm_op(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return _run_nv4_ar_add_rmsnorm(inp, residual, weight, eps, is_gemma=True)


@nv4_ar_add_rmsnorm_op.register_fake
def _nv4_ar_add_rmsnorm_fake(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(inp)


@torch.library.custom_op("stargate_merlin::nv4_ar_add_std_rmsnorm", mutates_args=("residual",))
def nv4_ar_add_std_rmsnorm_op(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return _run_nv4_ar_add_rmsnorm(inp, residual, weight, eps, is_gemma=False)


@nv4_ar_add_std_rmsnorm_op.register_fake
def _nv4_ar_add_std_rmsnorm_fake(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(inp)


class StargateNV4FusedGemmaRMSNorm(GemmaRMSNorm):
    """Drop-in `GemmaRMSNorm` / `Qwen3_5RMSNorm` subclass fusing preceding TP all-reduce."""

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return super().forward(x, None)
        out = torch.ops.stargate_merlin.nv4_ar_add_rmsnorm(
            x, residual, self.weight, float(self.variance_epsilon)
        )
        return out, residual


class StargateNV4FusedRMSNorm(RMSNorm):
    """Drop-in standard `RMSNorm` subclass fusing preceding TP all-reduce."""

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return super().forward(x, None)
        out = torch.ops.stargate_merlin.nv4_ar_add_std_rmsnorm(
            x, residual, self.weight, float(self.variance_epsilon)
        )
        return out, residual


def _wrap_norm(old: Any, hidden_size: int) -> Any | None:
    if isinstance(old, GemmaRMSNorm):
        fused = StargateNV4FusedGemmaRMSNorm(hidden_size, eps=old.variance_epsilon)
        fused.weight = old.weight
        return fused
    if isinstance(old, RMSNorm):
        fused = StargateNV4FusedRMSNorm(hidden_size, eps=old.variance_epsilon)
        fused.weight = old.weight
        return fused
    return None


def maybe_enable_nv4_fused_layer(layer: Any, *, fuse_input_norm: bool, fuse_post_attn_norm: bool) -> bool:
    """Convert a decoder layer's attention/MLP all-reduces to NV4 fused norms."""
    if not nv4_fused_ar_enabled():
        return False
    hidden_size = int(layer.input_layernorm.weight.shape[0])
    if not ensure_nv4_ipc_initialized(hidden_size):
        return False

    if fuse_post_attn_norm:
        proj = None
        if getattr(layer, "layer_type", None) == "linear_attention":
            proj = getattr(getattr(layer, "linear_attn", None), "out_proj", None)
        elif hasattr(layer, "self_attn"):
            proj = getattr(layer.self_attn, "o_proj", None)
        if proj is None or not hasattr(proj, "reduce_results"):
            return False
        fused = _wrap_norm(layer.post_attention_layernorm, hidden_size)
        if fused is None:
            return False
        proj.reduce_results = False
        layer.post_attention_layernorm = fused

    if fuse_input_norm:
        fused = _wrap_norm(layer.input_layernorm, hidden_size)
        if fused is None:
            return False
        layer.input_layernorm = fused
    return True


def maybe_enable_nv4_fused_model(model: Any, *, skip_mlp_layers: set[int] | None = None) -> int:
    """Fuse attention + MLP all-reduces into downstream RMSNorm/GemmaRMSNorm sites."""
    if not nv4_fused_ar_enabled():
        return 0
    hidden_size = int(model.config.hidden_size)
    if not ensure_nv4_ipc_initialized(hidden_size):
        return 0
    skip = skip_mlp_layers or set()
    n_fused = 0
    layers = model.layers
    n_layers = len(layers)
    start_layer = int(getattr(model, "start_layer", 0))
    end_layer = int(getattr(model, "end_layer", n_layers))
    for idx in range(start_layer, end_layer):
        lyr = layers[idx]
        if getattr(lyr, "layer_scale", False) or getattr(lyr, "use_attn_reduce_scatter_for_moe", False):
            continue
        if maybe_enable_nv4_fused_layer(lyr, fuse_input_norm=False, fuse_post_attn_norm=True):
            n_fused += 1
        if idx in skip:
            continue
        mlp = getattr(lyr, "mlp", None)
        down_proj = getattr(mlp, "down_proj", None)
        if down_proj is None or not hasattr(down_proj, "reduce_results"):
            continue
        if idx + 1 < end_layer:
            next_lyr = layers[idx + 1]
            if not getattr(next_lyr, "use_attn_reduce_scatter_for_moe", False):
                if maybe_enable_nv4_fused_layer(next_lyr, fuse_input_norm=True, fuse_post_attn_norm=False):
                    down_proj.reduce_results = False
                    n_fused += 1
        elif idx + 1 == n_layers:
            fused_norm = _wrap_norm(getattr(model, "norm", None), hidden_size)
            if fused_norm is not None:
                down_proj.reduce_results = False
                model.norm = fused_norm
                n_fused += 1
    logger.info("nv4_fused_ar: fused %d TP=%d AR+ResidualAdd+RMSNorm sites", n_fused, _NV4_TP_SIZE)
    return n_fused
