"""Exact-sized single-arena pinned host storage for CPU LoRA adapters.

Eliminates PyTorch CachingHostAllocator power-of-2 slab bloat and thousands of
per-tensor `pin_memory()` slabs by packing all CPU tensors of one `LoRAModel`
into a single 256-byte-aligned `cudaHostAllocMapped` byte buffer freed cleanly
via `cudaFreeHost` when the adapter is evicted.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.stargate import env_flag

logger = init_logger(__name__)

_ALIGN_BYTES = 256


def packed_pinned_lora_enabled() -> bool:
    return env_flag("STARGATE_PACKED_PINNED_LORA", default=True)


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def _collect_lora_cpu_tensors(
    lora_model: Any,
) -> list[tuple[Callable[[torch.Tensor], None], torch.Tensor]]:
    entries: list[tuple[Callable[[torch.Tensor], None], torch.Tensor]] = []
    for lora in lora_model.loras.values():
        if isinstance(lora.lora_a, list):
            for idx in range(len(lora.lora_a)):
                t_a = lora.lora_a[idx]
                if t_a is not None and not t_a.is_cuda:
                    entries.append(
                        (lambda v, arr=lora.lora_a, i=idx: arr.__setitem__(i, v), t_a)
                    )
                t_b = lora.lora_b[idx]
                if t_b is not None and not t_b.is_cuda:
                    entries.append(
                        (lambda v, arr=lora.lora_b, i=idx: arr.__setitem__(i, v), t_b)
                    )
        else:
            if lora.lora_a is not None and not lora.lora_a.is_cuda:
                entries.append((lambda v, obj=lora: setattr(obj, "lora_a", v), lora.lora_a))
            if lora.lora_b is not None and not lora.lora_b.is_cuda:
                entries.append((lambda v, obj=lora: setattr(obj, "lora_b", v), lora.lora_b))

    if getattr(lora_model, "modules_to_save", None):
        for full_module in lora_model.modules_to_save.values():
            if full_module.weight is not None and not full_module.weight.is_cuda:
                entries.append(
                    (lambda v, obj=full_module: setattr(obj, "weight", v), full_module.weight)
                )
            if full_module.bias is not None and not full_module.bias.is_cuda:
                entries.append(
                    (lambda v, obj=full_module: setattr(obj, "bias", v), full_module.bias)
                )
    return entries


def pack_lora_model_pinned_exact(
    lora_model: Any,
    alloc_fn: Callable[[int], torch.Tensor] | None = None,
) -> bool:
    """Pack every CPU tensor of `lora_model` into one exact-sized pinned arena.

    Returns True when packed into an exact arena, False if caller should fall
    back to stock per-tensor `.pin_memory()`.
    """
    if not packed_pinned_lora_enabled():
        return False
    if alloc_fn is None:
        if not torch.cuda.is_available():
            return False
        try:
            from vllm.stargate import _stargate_merlin_ops as ops

            alloc_fn = getattr(ops, "alloc_pinned_exact", None)
        except Exception:
            alloc_fn = None
    if alloc_fn is None:
        return False

    entries = _collect_lora_cpu_tensors(lora_model)
    if not entries:
        return True

    plan: list[tuple[Callable[[torch.Tensor], None], torch.Tensor, int, int]] = []
    offset = 0
    for setter, src in entries:
        nbytes = src.numel() * src.element_size()
        plan.append((setter, src, offset, nbytes))
        offset = _align_up(offset + max(nbytes, 1))

    arena = alloc_fn(offset)
    if arena.dtype != torch.uint8 or arena.dim() != 1 or arena.numel() < offset:
        raise RuntimeError(
            f"alloc_pinned_exact returned unexpected arena shape={tuple(arena.shape)} dtype={arena.dtype}"
        )

    for setter, src, off, nbytes in plan:
        if nbytes == 0:
            setter(torch.empty(src.shape, dtype=src.dtype, device="cpu"))
            continue
        src_c = src.contiguous()
        view = arena[off : off + nbytes].view(src_c.dtype).view(src_c.shape)
        view.copy_(src_c)
        setter(view)

    lora_model._stargate_pinned_arena = arena
    logger.debug(
        "stargate.pinned_arena: packed LoRA id=%s (%d tensors) into 1 exact pinned arena (%.2f MiB)",
        getattr(lora_model, "id", "?"),
        len(plan),
        offset / (1024 * 1024),
    )
    return True
