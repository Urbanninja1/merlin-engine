"""Exact-sized single-arena pinned host storage for CPU LoRA adapters.

Eliminates PyTorch CachingHostAllocator power-of-2 slab bloat and thousands of
per-tensor `pin_memory()` slabs by packing all CPU tensors of one `LoRAModel`
into a single 256-byte-aligned `cudaHostAllocMapped` byte buffer freed cleanly
via `cudaFreeHost` when the adapter is evicted.
"""
from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.stargate import env_flag

logger = init_logger(__name__)

_ALIGN_BYTES = 256
_LIBC_MALLOC_TRIM: Any = None
_LIBC_PROBED = False


def trim_glibc_heap() -> None:
    """Ask glibc to release unused top-of-heap/arena pages back to Linux."""
    global _LIBC_MALLOC_TRIM, _LIBC_PROBED
    if not _LIBC_PROBED:
        _LIBC_PROBED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            fn = libc.malloc_trim
            fn.argtypes = [ctypes.c_size_t]
            fn.restype = ctypes.c_int
            _LIBC_MALLOC_TRIM = fn
        except Exception:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


def pin_tensor_uva_exact(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy a CPU or CUDA tensor into an exact-sized `cudaHostAllocMapped` buffer
    and return `(pinned_cpu_tensor, uva_cuda_view)`.

    Bypasses PyTorch CachingHostAllocator power-of-2 slab rounding (which turns a
    1.184 GiB embedding or lm_head table into a 2.00 GiB slab) and avoids an
    intermediate pageable CPU copy when `tensor` lives on CUDA.
    Falls back cleanly to stock `.pin_memory()` when `_stargate_merlin_ops` is
    not available.
    """
    src = tensor.detach()
    if not src.is_contiguous():
        src = src.contiguous()
    try:
        from vllm.stargate import _stargate_merlin_ops as ops

        alloc_exact = getattr(ops, "alloc_pinned_exact", None)
        uva_view = getattr(ops, "uva_view_of_pinned", None)
    except Exception:
        alloc_exact = None
        uva_view = None

    if alloc_exact is not None and uva_view is not None:
        nbytes = src.numel() * src.element_size()
        arena = alloc_exact(max(nbytes, 1))
        if nbytes == 0:
            pinned = arena[:0].view(src.dtype).view(src.shape)
        else:
            pinned = arena[:nbytes].view(src.dtype).view(src.shape)
            pinned.copy_(src)
        return pinned, uva_view(pinned)

    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    cpu_data = src.to(device="cpu").pin_memory()
    return cpu_data, get_accelerator_view_from_cpu_tensor(cpu_data)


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
    del entries, plan
    trim_glibc_heap()
    logger.debug(
        "stargate.pinned_arena: packed LoRA id=%s (%d tensors) into 1 exact pinned arena (%.2f MiB)",
        getattr(lora_model, "id", "?"),
        len(lora_model.loras),
        offset / (1024 * 1024),
    )
    return True
