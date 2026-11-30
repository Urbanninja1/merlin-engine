# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Multi-LoRA correctness and latency patches for Qwen 3.8 27B on Merlin.

Contains:
1. Exact prompt_lora_mapping expansion for speculative verification (fixes
   lm_head LoRA under MTP / Suffix verify).
2. Zero-sync CPU metadata builder for PunicaWrapperGPU (eliminates per-step
   GPU->CPU stalls in LoRAKernelMeta.prepare_tensors while staying bit-identical).
3. in_proj_ba split-K preservation under LoRA wrapping (keeps ba_splitk fast
   path while applying LoRA deltas for adapters targeting in_proj_a/in_proj_b).
4. Packed LoRA group expansion handling leading None groups (fixes in_proj_z-only
   adapters on Qwen3.5 4-slice in_proj_qkvz).
5. Host-pinned embed_tokens LoRA unwrapping helper.
"""

from __future__ import annotations

import bisect
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.stargate import env_flag

if TYPE_CHECKING:
    from vllm.lora.layers import LoRAMapping
    from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU


def expand_prompt_lora_mapping(
    lora_ids: np.ndarray,
    cu_num_logits_np: np.ndarray | None = None,
) -> tuple[int, ...]:
    """Expand per-request LoRA IDs to match every row in `logits_indices`.

    During normal prefill/decode `cu_num_logits_np` has diff 1 per request.
    During speculative verification it has diff `1 + num_draft_tokens` per
    request so `LogitsProcessorWithLoRA` applies the exact adapter to every
    verify row (essential for adapters targeting `lm_head` such as
    AutoTrust-Decider-Pro-Vision-27B).
    """
    if cu_num_logits_np is None:
        return tuple(int(x) for x in lora_ids)
    num_logits_per_req = np.diff(cu_num_logits_np)
    if num_logits_per_req.shape[0] != lora_ids.shape[0]:
        raise ValueError(
            f"cu_num_logits_np length ({cu_num_logits_np.shape[0]}) does not "
            f"match lora_ids length ({lora_ids.shape[0]} + 1)"
        )
    return tuple(int(x) for x in np.repeat(lora_ids, num_logits_per_req))


def unwrap_lora_base_layer(mod: Any) -> Any:
    """Return the underlying base module when `mod` is a LoRA wrapper."""
    return getattr(mod, "base_layer", mod)


def lm_head_dtype_and_device(
    lm_head: Any, lora_config: Any | None = None
) -> tuple[torch.dtype, torch.device]:
    """Return `(dtype, device)` for a plain or quantized `ParallelLMHead`.

    Quantized Marlin/compressed-tensors `lm_head` layers replace `.weight` with
    `.weight_packed`/`.weight_scale`, so reading `lm_head.weight` raises
    `AttributeError` during `LogitsProcessorWithLoRA` initialization.
    """
    weight = getattr(lm_head, "weight", None)
    if isinstance(weight, torch.Tensor):
        return weight.dtype, weight.device

    dtype = getattr(lm_head, "params_dtype", None)
    if dtype is None:
        dtype = getattr(lora_config, "lora_dtype", None) or torch.bfloat16
        if dtype == "auto":
            dtype = torch.bfloat16

    device: torch.device | None = None
    for attr in ("weight_scale", "weight_packed", "qweight", "scales"):
        t = getattr(lm_head, attr, None)
        if isinstance(t, torch.Tensor):
            device = t.device
            break
    if device is None and hasattr(lm_head, "parameters"):
        p = next(lm_head.parameters(), None)
        if p is not None:
            device = p.device
    if device is None and hasattr(lm_head, "buffers"):
        b = next(lm_head.buffers(), None)
        if b is not None:
            device = b.device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dtype, device


def _can_use_ba_splitk_base(use_ba_splitk: bool, base: torch.nn.Module) -> bool:
    return (
        use_ba_splitk
        and type(getattr(base, "quant_method", None)).__name__
        == "UnquantizedLinearMethod"
        and getattr(base, "bias", None) is None
    )


def apply_in_proj_ba_splitk_with_lora(
    proj: torch.nn.Module,
    hidden_states: torch.Tensor,
    use_ba_splitk: bool,
) -> torch.Tensor:
    """Run GDN `in_proj_ba` using the fast sm_86 split-K kernel even when wrapped
    by LoRA, then add the LoRA delta in-place.

    When no LoRA is active for the step, Punica's `lora_shrink`/`lora_expand`
    early-exit on `no_lora_flag_cpu` with zero GPU kernel launches, preserving
    100% of the split-K speedup on base requests while keeping full accuracy
    for adapters targeting `in_proj_a`/`in_proj_b` (e.g. NY-Podcast, antislop,
    BusinessRewriter).
    """
    base = unwrap_lora_base_layer(proj)
    if not _can_use_ba_splitk_base(use_ba_splitk, base):
        ba, _ = proj(hidden_states)
        return ba

    ba = torch.ops.vllm.gdn_ba_splitk(hidden_states, base.weight)
    if base is not proj:
        from vllm.stargate.fast_lora import ensure_fast_lora_meta

        original_shape = ba.shape if ba.ndim == 3 else None
        x_2d = hidden_states.flatten(0, 1) if hidden_states.ndim == 3 else hidden_states
        ba_2d = ba.flatten(0, 1) if ba.ndim == 3 else ba
        lora_out = proj.punica_wrapper.add_lora_linear(
            ba_2d,
            x_2d,
            proj.lora_a_stacked,
            proj.lora_b_stacked,
            1.0,
            proj.output_slices,
            stargate_layer_meta=ensure_fast_lora_meta(proj),
        )
        if lora_out is not None and lora_out is not ba_2d:
            ba_2d = lora_out
        if original_shape is not None:
            ba = ba_2d.reshape(original_shape)
        else:
            ba = ba_2d
    return ba


def expand_packed_lora_groups(
    output_sizes: list[int] | tuple[int, ...],
    lora_a: list[torch.Tensor | None],
    lora_b: list[torch.Tensor | None],
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
    """Expand packed adapter groups when `len(lora_b) != len(output_sizes)`.

    Fixes stock `MergedColumnParallelLinearWithLoRA.expand_packed_lora` when a
    leading packed group is `None` (e.g. an adapter targeting only `in_proj_z`
    on Qwen3.5's 4-slice `in_proj_qkvz = [k, k, v, z]`).
    """
    n_slices = len(output_sizes)
    n_groups = len(lora_b)
    if len(lora_a) != n_groups:
        raise ValueError(
            f"lora_a ({len(lora_a)}) and lora_b ({n_groups}) length mismatch"
        )

    # First locate slice spans for every non-None group in order; if a None
    # precedes a non-None group, match subsequent non-None groups from the
    # remaining suffix so we know exactly how many slices the None skipped.
    # For each group g, find contiguous slice span [s_g, e_g) matching b_g.shape[0].
    spans: list[tuple[int, int] | None] = [None] * n_groups

    def _solve(g_idx: int, slice_idx: int) -> bool:
        if g_idx == n_groups:
            return slice_idx == n_slices
        b_i = lora_b[g_idx]
        if b_i is None:
            # A None group covers >= 1 slice (leaving at least 1 slice per
            # remaining group).
            max_end = n_slices - (n_groups - 1 - g_idx)
            for end_idx in range(slice_idx + 1, max_end + 1):
                spans[g_idx] = (slice_idx, end_idx)
                if _solve(g_idx + 1, end_idx):
                    return True
            spans[g_idx] = None
            return False

        b_rows = b_i.shape[0]
        cu_rows = 0
        for end_idx in range(slice_idx + 1, n_slices + 1):
            cu_rows += output_sizes[end_idx - 1]
            if cu_rows == b_rows:
                spans[g_idx] = (slice_idx, end_idx)
                if _solve(g_idx + 1, end_idx):
                    return True
                spans[g_idx] = None
                return False
            if cu_rows > b_rows:
                return False
        return False

    if not _solve(0, 0):
        shapes = [None if b is None else int(b.shape[0]) for b in lora_b]
        raise ValueError(
            f"Cannot map packed lora_b row counts {shapes} onto "
            f"{n_slices} slices with output_sizes {list(output_sizes)}."
        )

    expanded_a: list[torch.Tensor | None] = []
    expanded_b: list[torch.Tensor | None] = []
    for g_idx, (a_i, b_i) in enumerate(zip(lora_a, lora_b)):
        s_idx, e_idx = spans[g_idx]  # type: ignore[misc]
        if b_i is None:
            for _ in range(s_idx, e_idx):
                expanded_a.append(None)
                expanded_b.append(None)
        else:
            row_off = 0
            for sl in range(s_idx, e_idx):
                sz = output_sizes[sl]
                expanded_b.append(b_i[row_off : row_off + sz, :])
                expanded_a.append(a_i)
                row_off += sz
    return expanded_a, expanded_b


_STAGING_RING_SIZE = 4


class _MetaCPUStagingSlot:
    """One pinned CPU staging slot for `LoRAKernelMeta`."""

    def __init__(self, max_loras: int, max_num_tokens: int, pin_memory: bool) -> None:
        kw = {"dtype": torch.int32, "device": "cpu", "pin_memory": pin_memory}
        self.token_lora_mapping = torch.empty(max_num_tokens, **kw)
        self.sorted_indices = torch.empty(max_num_tokens, **kw)
        self.active_lora_ids = torch.empty(max_loras + 1, **kw)
        self.num_tokens_per_lora = torch.empty(max_loras + 1, **kw)
        self.lora_token_start_loc = torch.empty(max_loras + 2, **kw)

        # Pre-bound NumPy views for zero-allocation CPU population.
        self.token_lora_mapping_np = self.token_lora_mapping.numpy()
        self.sorted_indices_np = self.sorted_indices.numpy()
        self.active_lora_ids_np = self.active_lora_ids.numpy()
        self.num_tokens_per_lora_np = self.num_tokens_per_lora.numpy()
        self.lora_token_start_loc_np = self.lora_token_start_loc.numpy()
        self.dma_done: torch.cuda.Event | None = (
            torch.cuda.Event() if pin_memory else None
        )
        self.in_flight = False


class _MetaCPUStagingRing:
    """Ring of pinned CPU staging slots for race-free async H2D copies."""

    def __init__(
        self,
        max_loras: int,
        max_num_tokens: int,
        pin_memory: bool,
        ring_size: int = _STAGING_RING_SIZE,
    ) -> None:
        self.slots = [
            _MetaCPUStagingSlot(max_loras, max_num_tokens, pin_memory=pin_memory)
            for _ in range(ring_size)
        ]
        self.cursor = 0

    def acquire(self) -> _MetaCPUStagingSlot:
        slot = self.slots[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.slots)
        if slot.in_flight and slot.dma_done is not None:
            if not slot.dma_done.query():
                slot.dma_done.synchronize()
            slot.in_flight = False
        return slot

    def release_after_h2d(self, slot: _MetaCPUStagingSlot) -> None:
        if slot.dma_done is not None:
            slot.dma_done.record()
            slot.in_flight = True


def _get_meta_staging(meta: "LoRAKernelMeta") -> _MetaCPUStagingRing:
    staging = getattr(meta, "_stargate_cpu_staging", None)
    if staging is None:
        max_loras = meta.active_lora_ids.size(0) - 1
        max_num_tokens = meta.token_lora_mapping.size(0)
        pin = meta.token_lora_mapping.device.type == "cuda"
        staging = _MetaCPUStagingRing(max_loras, max_num_tokens, pin_memory=pin)
        meta._stargate_cpu_staging = staging  # type: ignore[attr-defined]
    return staging


def prepare_lora_kernel_meta_cpu(
    meta: "LoRAKernelMeta",
    indices_np: np.ndarray,
) -> None:
    """Zero-sync CPU drop-in for `LoRAKernelMeta.prepare_tensors`.

    Computes the exact same tensors as `LoRAKernelMeta.prepare_tensors` on CPU
    from `indices_np` (int32/int64 array of slot indices in `[-1, max_loras-1]`)
    and copies them asynchronously into `meta`'s pre-allocated device tensors.
    """
    n = int(indices_np.shape[0])
    ring = _get_meta_staging(meta)
    staging = ring.acquire()
    non_blocking = meta.token_lora_mapping.device.type == "cuda"

    # Match `meta._reset()` defaults in pinned CPU buffers first, then copy once.
    staging.active_lora_ids_np.fill(-1)
    staging.num_tokens_per_lora_np.fill(0)
    staging.lora_token_start_loc_np.fill(0)

    if n == 0 or bool(np.all(indices_np == -1)):
        meta.active_lora_ids.copy_(staging.active_lora_ids, non_blocking=non_blocking)
        meta.num_tokens_per_lora.copy_(
            staging.num_tokens_per_lora, non_blocking=non_blocking
        )
        meta.lora_token_start_loc.copy_(
            staging.lora_token_start_loc, non_blocking=non_blocking
        )
        ring.release_after_h2d(staging)
        meta.no_lora_flag_cpu[0] = True
        meta.num_active_loras_cpu[0] = 0
        return

    meta.no_lora_flag_cpu[0] = False

    idx_i32 = np.asarray(indices_np, dtype=np.int32)
    staging.token_lora_mapping_np[:n] = idx_i32
    staging.sorted_indices_np[:n] = np.argsort(idx_i32, kind="stable").astype(np.int32)

    unique_ids, counts = np.unique(idx_i32, return_counts=True)
    k = int(unique_ids.shape[0])
    staging.active_lora_ids_np[:k] = unique_ids.astype(np.int32, copy=False)
    staging.num_tokens_per_lora_np[:k] = counts.astype(np.int32, copy=False)
    np.cumsum(
        staging.num_tokens_per_lora_np[:k],
        dtype=np.int32,
        out=staging.lora_token_start_loc_np[1 : 1 + k],
    )

    num_active_loras = k
    if meta.captured_lora_counts and num_active_loras > 0:
        pos = bisect.bisect_left(meta.captured_lora_counts, num_active_loras)
        if pos < len(meta.captured_lora_counts):
            num_active_loras = meta.captured_lora_counts[pos]
    meta.num_active_loras_cpu[0] = num_active_loras

    # Async H2D transfers into meta's static device buffers (CUDA-graph safe).
    meta.token_lora_mapping[:n].copy_(
        staging.token_lora_mapping[:n], non_blocking=non_blocking
    )
    meta.token_indices_sorted_by_lora_ids[:n].copy_(
        staging.sorted_indices[:n], non_blocking=non_blocking
    )
    meta.active_lora_ids.copy_(staging.active_lora_ids, non_blocking=non_blocking)
    meta.num_tokens_per_lora.copy_(
        staging.num_tokens_per_lora, non_blocking=non_blocking
    )
    meta.lora_token_start_loc.copy_(
        staging.lora_token_start_loc, non_blocking=non_blocking
    )
    ring.release_after_h2d(staging)


def zero_sync_punica_enabled() -> bool:
    return env_flag("STARGATE_ZERO_SYNC_PUNICA", default=True)


class _BaseCPUStagingSlot:
    """One pinned CPU staging slot for PunicaWrapperBase static index buffers."""

    def __init__(self, max_tokens: int, pin_memory: bool) -> None:
        kw = {"dtype": torch.long, "device": "cpu", "pin_memory": pin_memory}
        self.tok = torch.empty(max_tokens, **kw)
        self.emb = torch.empty(max_tokens, **kw)
        self.prm = torch.empty(max_tokens, **kw)
        self.pad = torch.empty(max_tokens, **kw)
        self.tok_np = self.tok.numpy()
        self.emb_np = self.emb.numpy()
        self.prm_np = self.prm.numpy()
        self.pad_np = self.pad.numpy()
        self.dma_done: torch.cuda.Event | None = (
            torch.cuda.Event() if pin_memory else None
        )
        self.in_flight = False


class _BaseCPUStagingRing:
    def __init__(
        self,
        max_tokens: int,
        pin_memory: bool,
        ring_size: int = _STAGING_RING_SIZE,
    ) -> None:
        self.slots = [
            _BaseCPUStagingSlot(max_tokens, pin_memory=pin_memory)
            for _ in range(ring_size)
        ]
        self.cursor = 0

    def acquire(self) -> _BaseCPUStagingSlot:
        slot = self.slots[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.slots)
        if slot.in_flight and slot.dma_done is not None:
            if not slot.dma_done.query():
                slot.dma_done.synchronize()
            slot.in_flight = False
        return slot

    def release_after_h2d(self, slot: _BaseCPUStagingSlot) -> None:
        if slot.dma_done is not None:
            slot.dma_done.record()
            slot.in_flight = True


def _get_base_staging(wrapper: "PunicaWrapperGPU") -> _BaseCPUStagingRing:
    staging = getattr(wrapper, "_stargate_base_staging", None)
    if staging is None:
        max_tokens = wrapper._token_lora_indices.size(0)
        pin = wrapper.device.type == "cuda"
        staging = _BaseCPUStagingRing(max_tokens, pin_memory=pin)
        wrapper._stargate_base_staging = staging  # type: ignore[attr-defined]
    return staging


def update_punica_gpu_metadata_zero_sync(
    wrapper: "PunicaWrapperGPU",
    mapping: "LoRAMapping",
    lora_index_to_id: list[int | None],
    max_loras: int,
    vocab_size: int,
) -> None:
    """Zero-sync, zero-cudaHostAlloc replacement for `PunicaWrapperGPU.update_metadata`."""
    wrapper.is_prefill = mapping.is_prefill

    lora_id_to_index = {
        lora_id: index
        for index, lora_id in enumerate(lora_index_to_id)
        if lora_id is not None
    }

    token_ids = mapping.index_mapping
    prompt_ids = mapping.prompt_mapping

    n_tok = len(token_ids)
    n_prompt = len(prompt_ids)
    ring = _get_base_staging(wrapper)
    staging = ring.acquire()
    non_blocking = wrapper.device.type == "cuda"

    if n_tok:
        tok_view = staging.tok_np[:n_tok]
        tok_view[:] = [lora_id_to_index[x] if x > 0 else -1 for x in token_ids]
        emb_view = staging.emb_np[:n_tok]
        np.maximum(tok_view, 0, out=emb_view)
        emb_view *= vocab_size
        wrapper._token_lora_indices[:n_tok].copy_(
            staging.tok[:n_tok], non_blocking=non_blocking
        )
        wrapper._embeddings_indices[:n_tok].copy_(
            staging.emb[:n_tok], non_blocking=non_blocking
        )
    else:
        tok_view = staging.tok_np[:0]

    if n_prompt:
        prm_view = staging.prm_np[:n_prompt]
        prm_view[:] = [lora_id_to_index[x] if x > 0 else -1 for x in prompt_ids]
        pad_view = staging.pad_np[:n_prompt]
        pad_view[:] = prm_view
        pad_view[prm_view == -1] = max_loras - 1
        pad_view *= n_prompt
        pad_view += np.arange(n_prompt, dtype=np.int64)
        wrapper._sampler_indices[:n_prompt].copy_(
            staging.prm[:n_prompt], non_blocking=non_blocking
        )
        wrapper._sampler_indices_padded[:n_prompt].copy_(
            staging.pad[:n_prompt], non_blocking=non_blocking
        )
    else:
        prm_view = staging.prm_np[:0]

    ring.release_after_h2d(staging)
    wrapper.indices_len[:] = [n_tok, n_prompt, n_prompt, n_tok]

    # Populate LoRAKernelMeta directly on CPU -> async H2D (zero GPU->CPU syncs!).
    prepare_lora_kernel_meta_cpu(wrapper.token_mapping_meta, tok_view)
    prepare_lora_kernel_meta_cpu(wrapper.prompt_mapping_meta, prm_view)
