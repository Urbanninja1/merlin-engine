"""Phase 4B: Deterministic FP32-accumulated 1-stage NV4 P2P AllReduce + ResidualAdd
+ Qwen3.5 Zero-Centered GemmaRMSNorm.

Env switch:
  * STARGATE_NV4_FUSED_AR=1 (default 0): Replace unfused TP=2 all-reduce +
    GemmaRMSNorm with a single sm_86 CUDA-graph-capturable NV4 P2P kernel for
    M <= 256 (eliminating FlashInfer/NCCL fallbacks & fusing residual+norm).
"""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.stargate import env_flag

logger = init_logger(__name__)

NV4_MAX_TOKENS = int(os.environ.get("STARGATE_NV4_MAX_TOKENS", "64"))


def nv4_fused_ar_enabled() -> bool:
    return env_flag("STARGATE_NV4_FUSED_AR", default=False)


_NV4_OPS: Any = None
_NV4_INIT_ATTEMPTED = False
_NV4_AVAILABLE = False


def ensure_nv4_ipc_initialized(hidden_size: int = 5120) -> bool:
    """Connect 2-rank CUDA IPC ring buffers over NV4 NVLink once per process."""
    global _NV4_OPS, _NV4_INIT_ATTEMPTED, _NV4_AVAILABLE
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
        if tp_size != 2:
            logger.info("nv4_fused_ar: tp_size=%d != 2; disabled", tp_size)
            return False
        tp_rank = get_tensor_model_parallel_rank()
        tp_group = get_tp_group()
        cpu_group = tp_group.cpu_group

        # Verify direct P2P access between the two TP cards.
        local_dev = torch.cuda.current_device()
        devs: list[int] = [0, 0]
        dist.all_gather_object(devs, int(local_dev), group=cpu_group)
        peer_dev = devs[1 - tp_rank]
        if local_dev == peer_dev or not torch.cuda.can_device_access_peer(local_dev, peer_dev):
            logger.warning("nv4_fused_ar: CUDA P2P unavailable (%d <-> %d); disabled", local_dev, peer_dev)
            return False

        bh, fh = ops.nv4_ipc_alloc(NV4_MAX_TOKENS, hidden_size, tp_rank)
        my_handles = (bh.numpy().tobytes(), fh.numpy().tobytes())
        all_handles: list[Any] = [None, None]
        dist.all_gather_object(all_handles, my_handles, group=cpu_group)
        peer_bh_b, peer_fh_b = all_handles[1 - tp_rank]
        peer_bh = torch.frombuffer(bytearray(peer_bh_b), dtype=torch.uint8)
        peer_fh = torch.frombuffer(bytearray(peer_fh_b), dtype=torch.uint8)
        ops.nv4_ipc_connect(peer_bh, peer_fh)
        dist.barrier(group=cpu_group)

        _NV4_OPS = ops
        _NV4_AVAILABLE = True
        logger.info(
            "nv4_fused_ar: connected 2-rank NV4 IPC ring (rank=%d dev=%d<->%d, max_tokens=%d, hidden=%d)",
            tp_rank, local_dev, peer_dev, NV4_MAX_TOKENS, hidden_size,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("nv4_fused_ar: init failed (%s); falling back to stock AR", exc)
        return False


@torch.library.custom_op("stargate_merlin::nv4_ar_add_rmsnorm", mutates_args=("residual",))
def nv4_ar_add_rmsnorm_op(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused TP=2 deterministic FP32 AllReduce + ResidualAdd + GemmaRMSNorm.

    Mutates `residual` in-place with the exact reduced residual (`ar + residual`)
    and returns the normalized `out` tensor. Falls back cleanly for `M > 256`
    (long prefill chunks) or non-BF16 tensors.
    """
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
        _NV4_OPS.nv4_ar_add_rmsnorm_qwen35(
            inp.contiguous(), residual, weight.contiguous(), out, eps
        )
        return out

    # Long prefill (>NV4_MAX_TOKENS) or fallback path: stock TP all-reduce + single-kernel GemmaRMSNorm.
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
        _NV4_OPS.fused_add_gemma_rmsnorm_bf16(
            reduced.contiguous(), residual, weight.contiguous(), out, eps
        )
        return out

    from vllm import ir

    w_eff = weight.float() + 1.0
    out, new_res = ir.ops.fused_add_rms_norm(reduced, residual, w_eff, eps)
    if new_res.data_ptr() != residual.data_ptr():
        residual.copy_(new_res)
    return out


@nv4_ar_add_rmsnorm_op.register_fake
def _nv4_ar_add_rmsnorm_fake(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(inp)


class StargateNV4FusedGemmaRMSNorm(GemmaRMSNorm):
    """Drop-in `Qwen3_5RMSNorm` subclass that fuses the preceding TP=2 all-reduce."""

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


def maybe_enable_nv4_fused_layer(layer: Any, *, fuse_input_norm: bool, fuse_post_attn_norm: bool) -> bool:
    """Convert a Qwen3_5DecoderLayer's attention/MLP all-reduces to NV4 fused norms."""
    if not nv4_fused_ar_enabled():
        return False
    hidden_size = int(layer.input_layernorm.weight.shape[0])
    if not ensure_nv4_ipc_initialized(hidden_size):
        return False

    if fuse_post_attn_norm:
        # Disable internal AR in attention's output RowParallelLinear so
        # post_attention_layernorm fuses AR + residual + GemmaRMSNorm.
        if layer.layer_type == "linear_attention":
            layer.linear_attn.out_proj.reduce_results = False
        elif layer.layer_type == "full_attention":
            layer.self_attn.o_proj.reduce_results = False
        old = layer.post_attention_layernorm
        fused = StargateNV4FusedGemmaRMSNorm(hidden_size, eps=old.variance_epsilon)
        fused.weight = old.weight
        layer.post_attention_layernorm = fused

    if fuse_input_norm:
        old = layer.input_layernorm
        fused = StargateNV4FusedGemmaRMSNorm(hidden_size, eps=old.variance_epsilon)
        fused.weight = old.weight
        layer.input_layernorm = fused
    return True


def maybe_enable_nv4_fused_model(model: Any, *, skip_mlp_layers: set[int] | None = None) -> int:
    """Fuse MLP down_proj AR into the next layer's input_layernorm (and final norm)."""
    if not nv4_fused_ar_enabled():
        return 0
    hidden_size = int(model.config.hidden_size)
    if not ensure_nv4_ipc_initialized(hidden_size):
        return 0
    skip = skip_mlp_layers or set()
    n_fused = 0
    layers = model.layers
    n_layers = len(layers)
    for idx in range(model.start_layer, model.end_layer):
        lyr = layers[idx]
        if getattr(lyr, "layer_scale", False) or getattr(lyr, "use_attn_reduce_scatter_for_moe", False):
            continue
        # 1. Fuse attention out_proj/o_proj AR -> post_attention_layernorm
        maybe_enable_nv4_fused_layer(lyr, fuse_input_norm=False, fuse_post_attn_norm=True)
        n_fused += 1
        # 2. Fuse this layer's MLP down_proj AR -> next layer's input_layernorm (or model.norm)
        if idx in skip:
            continue
        mlp = getattr(lyr, "mlp", None)
        down_proj = getattr(mlp, "down_proj", None)
        if down_proj is None or not hasattr(down_proj, "reduce_results"):
            continue
        if idx + 1 < model.end_layer:
            next_lyr = layers[idx + 1]
            if not getattr(next_lyr, "use_attn_reduce_scatter_for_moe", False):
                down_proj.reduce_results = False
                maybe_enable_nv4_fused_layer(next_lyr, fuse_input_norm=True, fuse_post_attn_norm=False)
                n_fused += 1
        elif idx + 1 == n_layers and isinstance(model.norm, GemmaRMSNorm):
            down_proj.reduce_results = False
            old_norm = model.norm
            fused_norm = StargateNV4FusedGemmaRMSNorm(hidden_size, eps=old_norm.variance_epsilon)
            fused_norm.weight = old_norm.weight
            model.norm = fused_norm
            n_fused += 1
    logger.info("nv4_fused_ar: fused %d Qwen3.5 AR+ResidualAdd+GemmaRMSNorm sites", n_fused)
    return n_fused
