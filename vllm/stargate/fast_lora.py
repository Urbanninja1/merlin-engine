"""Phase 4C: Fast sm_86 rank-aware skip-zero LoRA shrink + expand (torch.compile safe).

Env switch:
  * STARGATE_FAST_LORA=1 (default 1 when `_stargate_merlin_ops.so` is available):
    Replaces stock Triton Punica `add_lora_linear` (BF16, `add_inputs=True`)
    with one `torch.library.custom_op` (`stargate_merlin::lora_linear_fast`):
      - `no_lora_flag_cpu[0] == True`: 0 GPU kernel launches (0% idle tax)
      - `M <= 64` (decode / spec verify, CUDA-graphed): standalone sm_86 CUDA
        shrink+expand skipping untargeted slices and reading only each slot's
        actual rank (`r=3/16/32/48/96` instead of padded `max_lora_rank=96`)
      - `M > 64` (prefill): cuBLAS Tensor Core grouped GEMM per active slot.
"""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.stargate import env_flag

logger = init_logger(__name__)

FAST_LORA_MAX_M = int(os.environ.get("STARGATE_FAST_LORA_MAX_M", "64"))

try:
    from vllm.stargate import _stargate_merlin_ops as _OPS
except Exception:  # noqa: BLE001
    _OPS = None

_LAYER_REGISTRY: dict[int, "FastLoRALayerMeta"] = {}
_NEXT_LAYER_ID = 1


def fast_lora_enabled() -> bool:
    if _OPS is None:
        return False
    return env_flag("STARGATE_FAST_LORA", default=True)


class FastLoRALayerMeta:
    """Static GPU metadata attached to one `BaseLinearLayerWithLoRA` instance.

    All tensor addresses stay fixed across LoRA hot-swaps so CUDA graphs
    captured with `stargate_merlin::lora_linear_fast` remain 100% valid.
    """

    def __init__(
        self,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
    ) -> None:
        global _NEXT_LAYER_ID
        self.layer_id = _NEXT_LAYER_ID
        _NEXT_LAYER_ID += 1

        device = lora_a_stacked[0].device
        self.lora_a_stacked = lora_a_stacked
        self.lora_b_stacked = lora_b_stacked
        self.num_slices = len(lora_a_stacked)
        self.max_loras = int(lora_a_stacked[0].shape[0])
        self.max_rank = int(lora_a_stacked[0].shape[2])
        offsets: list[int] = []
        acc = 0
        for w in output_slices:
            offsets.append(acc)
            acc += int(w)
        self.offsets_cpu = tuple(offsets)
        self.widths_cpu = tuple(int(w) for w in output_slices)
        # Allocate metadata as normal tensors (NOT inference tensors) so runtime
        # /v1/load_lora_adapter hot-swaps outside torch.inference_mode() can update
        # slot_ranks in-place while preserving fixed CUDA-graph addresses.
        with torch.inference_mode(False):
            self.a_ptrs = torch.tensor(
                [t.data_ptr() for t in lora_a_stacked], dtype=torch.int64, device=device
            )
            self.b_ptrs = torch.tensor(
                [t.data_ptr() for t in lora_b_stacked], dtype=torch.int64, device=device
            )
            self.offsets = torch.tensor(offsets, dtype=torch.int32, device=device)
            self.widths = torch.tensor(self.widths_cpu, dtype=torch.int32, device=device)
            # [S * max_loras] int32: exact active rank per (slice, slot); 0 = untargeted!
            self.slot_ranks = torch.zeros(
                self.num_slices * self.max_loras, dtype=torch.int32, device=device
            )
        self._slot_ranks_cpu = [0] * (self.num_slices * self.max_loras)
        _LAYER_REGISTRY[self.layer_id] = self

    def reset_slot(self, slot: int) -> None:
        if slot < 0 or slot >= self.max_loras:
            return
        for s in range(self.num_slices):
            self._slot_ranks_cpu[s * self.max_loras + slot] = 0
        with torch.inference_mode(False), torch.no_grad():
            self.slot_ranks.copy_(
                torch.tensor(self._slot_ranks_cpu, dtype=torch.int32), non_blocking=True
            )

    def set_slot_ranks(self, slot: int, ranks_per_slice: list[int]) -> None:
        if slot < 0 or slot >= self.max_loras:
            return
        for s in range(self.num_slices):
            r = int(ranks_per_slice[s]) if s < len(ranks_per_slice) else 0
            self._slot_ranks_cpu[s * self.max_loras + slot] = max(
                0, min(r, self.max_rank)
            )
        with torch.inference_mode(False), torch.no_grad():
            self.slot_ranks.copy_(
                torch.tensor(self._slot_ranks_cpu, dtype=torch.int32), non_blocking=True
            )


@torch.library.custom_op(
    "stargate_merlin::lora_linear_fast", mutates_args=("y", "mid_buf")
)
def _lora_linear_fast_op(
    y: torch.Tensor,
    x: torch.Tensor,
    token_lora_indices: torch.Tensor,
    mid_buf: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    scale: float,
    layer_id: int,
) -> None:
    if bool(no_lora_flag_cpu[0]):
        return
    meta = _LAYER_REGISTRY[layer_id]
    m = int(x.shape[0])
    if m <= 0:
        return
    if m <= FAST_LORA_MAX_M and _OPS is not None:
        mid = mid_buf[: meta.num_slices * m * meta.max_rank].view(
            meta.num_slices, m, meta.max_rank
        )
        _OPS.lora_shrink_expand_bf16(
            y,
            x,
            meta.a_ptrs,
            meta.b_ptrs,
            meta.offsets,
            meta.widths,
            meta.slot_ranks,
            token_lora_indices,
            mid,
            scale,
            meta.max_loras,
            meta.max_rank,
        )
        return

    # Prefill path (M > FAST_LORA_MAX_M): Tensor Core cuBLAS grouped per active slot.
    # Avoids Triton overhead and never runs inside decode CUDA graphs.
    idx = token_lora_indices[:m]
    for slot in range(meta.max_loras):
        # Fast CPU check: skip slot if all slices have rank 0 on this layer!
        active_slices = [
            (s, meta._slot_ranks_cpu[s * meta.max_loras + slot])
            for s in range(meta.num_slices)
            if meta._slot_ranks_cpu[s * meta.max_loras + slot] > 0
        ]
        if not active_slices:
            continue
        pos = torch.nonzero(idx == slot, as_tuple=True)[0]
        if pos.numel() == 0:
            continue
        x_sub = x.index_select(0, pos)
        for s, eff_r in active_slices:
            off = meta.offsets_cpu[s]
            w_s = meta.widths_cpu[s]
            a_w = meta.lora_a_stacked[s][slot, 0, :eff_r, :]  # [eff_r, K]
            b_w = meta.lora_b_stacked[s][slot, 0, :, :eff_r]  # [w_s, eff_r]
            mid_s = F.linear(x_sub, a_w)
            if scale != 1.0:
                mid_s = mid_s * scale
            delta = F.linear(mid_s, b_w)
            y_slice = y[:, off : off + w_s]
            y_slice.index_add_(0, pos, delta.to(y.dtype))


@_lora_linear_fast_op.register_fake
def _lora_linear_fast_fake(
    y: torch.Tensor,
    x: torch.Tensor,
    token_lora_indices: torch.Tensor,
    mid_buf: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    scale: float,
    layer_id: int,
) -> None:
    return None


def ensure_fast_lora_meta(layer: Any) -> FastLoRALayerMeta | None:
    meta = getattr(layer, "_stargate_fast_lora_meta", None)
    if meta is not None:
        return meta
    if torch.compiler.is_compiling():
        return None
    la = getattr(layer, "lora_a_stacked", None)
    lb = getattr(layer, "lora_b_stacked", None)
    slices = getattr(layer, "output_slices", None)
    if not la or not lb or not slices:
        return None
    if not la[0].is_cuda or la[0].dtype != torch.bfloat16:
        return None
    meta = FastLoRALayerMeta(la, lb, slices)
    layer._stargate_fast_lora_meta = meta
    return meta


def preinit_fast_lora_model(model: Any) -> int:
    """Eagerly create FastLoRALayerMeta & mid_buf BEFORE torch.compile traces the model."""
    if not fast_lora_enabled():
        return 0
    count = 0
    for mod in model.modules():
        if hasattr(mod, "lora_a_stacked") and hasattr(mod, "output_slices"):
            meta = ensure_fast_lora_meta(mod)
            if meta is not None:
                count += 1
                pw = getattr(mod, "punica_wrapper", None)
                if pw is not None:
                    _get_mid_buf(pw, meta.num_slices, meta.max_rank, meta.a_ptrs.device)
    if count:
        logger.info("fast_lora: pre-initialized %d rank-aware sm_86 LoRA layers", count)
    return count


def record_reset_lora(layer: Any, slot: int) -> None:
    meta = getattr(layer, "_stargate_fast_lora_meta", None)
    if meta is not None:
        meta.reset_slot(slot)


def record_set_lora(layer: Any, slot: int, lora_a: Any) -> None:
    meta = ensure_fast_lora_meta(layer)
    if meta is None:
        return
    if isinstance(lora_a, torch.Tensor):
        r = int(lora_a.shape[0]) if bool(lora_a.any().item()) else 0
        ranks = [r] * meta.num_slices
    elif isinstance(lora_a, (list, tuple)):
        ranks = [
            int(t.shape[0]) if (isinstance(t, torch.Tensor) and bool(t.any().item())) else 0
            for t in lora_a
        ]
    else:
        ranks = [meta.max_rank] * meta.num_slices
    meta.set_slot_ranks(slot, ranks)


def _get_mid_buf(
    wrapper: Any, num_slices: int, max_rank: int, device: torch.device
) -> torch.Tensor:
    buf = getattr(wrapper, "_stargate_lora_mid_buf", None)
    needed = max(4, num_slices) * FAST_LORA_MAX_M * max_rank
    if buf is None or buf.numel() < needed or buf.device != device:
        with torch.inference_mode(False):
            buf = torch.empty((needed,), dtype=torch.float32, device=device)
        wrapper._stargate_lora_mid_buf = buf
    return buf


def maybe_add_lora_linear_fast(
    wrapper: Any,
    y: torch.Tensor,
    x: torch.Tensor,
    scale: float,
    add_inputs: bool = True,
    layer_meta: FastLoRALayerMeta | None = None,
) -> bool:
    """Dispatch `stargate_merlin::lora_linear_fast` if eligible. Returns True if handled."""
    if not fast_lora_enabled() or not add_inputs or layer_meta is None:
        return False
    if not y.is_cuda or y.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        return False
    x2d = x.view(-1, x.shape[-1])
    y2d = y.view(-1, y.shape[-1])
    mid_buf = _get_mid_buf(wrapper, layer_meta.num_slices, layer_meta.max_rank, y.device)
    torch.ops.stargate_merlin.lora_linear_fast(
        y2d,
        x2d,
        wrapper.token_lora_indices,
        mid_buf,
        wrapper.token_mapping_meta.no_lora_flag_cpu,
        float(scale),
        layer_meta.layer_id,
    )
    return True
