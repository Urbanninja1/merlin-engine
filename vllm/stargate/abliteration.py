# SPDX-License-Identifier: Apache-2.0
"""Per-request CUDA-graph-safe rank-1 abliteration epilogue for Stargate Merlin.

Applies ``y <- y - s * (r . y) * r`` in-place at residual-writing sites for
active LoRA slots carrying an ``abliteration.json`` sidecar:
  - ``SITE_EMBED``  (1 << 0): text token embeddings (before multimodal merge)
  - ``SITE_PLE_V``  (1 << 1): PLE ``value_proj`` output
  - ``SITE_ATTN``   (1 << 2): attention / GDN ``o_proj`` / ``out_proj`` output
  - ``SITE_SHARED`` (1 << 3): MoE ``shared_expert`` output
  - ``SITE_ROUTED`` (1 << 4): MoE routed ``experts`` output

Design invariants:
  * Controlled by ``STARGATE_ABLITERATION_EPILOGUE=1`` (default 0 unless enabled
    explicitly via env so non-abliteration lanes incur zero graph changes).
  * When ``no_lora_flag_cpu[0] == True`` (base-only steps & base CUDA graphs),
    launches 0 GPU kernels (0% base-request tax).
  * Fixed-address per-slot GPU tables (``slot_dirs``, ``slot_strengths``,
    ``slot_site_masks``) updated in-place on ``activate_adapter`` /
    ``_deactivate_adapter`` so captured CUDA graphs stay 100% valid across
    LRU adapter evictions and runtime hot-swaps.
  * Deterministic FP32 warp+tree dot reduction in ``_stargate_merlin_ops.so``
    (exact batch invariance C1 == C8 == C16).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.stargate import env_flag

logger = init_logger(__name__)

SITE_EMBED = 1 << 0
SITE_PLE_V = 1 << 1
SITE_ATTN = 1 << 2
SITE_SHARED = 1 << 3
SITE_ROUTED = 1 << 4

SITE_NAME_TO_BIT: dict[str, int] = {
    "embed": SITE_EMBED,
    "ple_v": SITE_PLE_V,
    "attn": SITE_ATTN,
    "shared": SITE_SHARED,
    "routed": SITE_ROUTED,
}

try:
    from vllm.stargate import _stargate_merlin_ops as _OPS
except Exception:  # noqa: BLE001
    _OPS = None


def abliteration_enabled() -> bool:
    return env_flag("STARGATE_ABLITERATION_EPILOGUE", default=False)


@dataclass(frozen=True)
class AbliterationSpec:
    name: str
    direction: torch.Tensor  # [H] float32 unit vector on CPU
    strength: float
    site_mask: int


def load_abliteration_sidecar(lora_dir: str) -> AbliterationSpec | None:
    """Load optional ``abliteration.json`` from a PEFT adapter directory."""
    path = os.path.join(lora_dir, "abliteration.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    vec = data.get("refusal_direction")
    if not isinstance(vec, list) or not vec:
        raise ValueError(f"{path}: missing or empty refusal_direction")
    direction = torch.tensor(vec, dtype=torch.float32)
    norm = float(direction.norm().item())
    if norm <= 0.0:
        raise ValueError(f"{path}: zero-norm refusal_direction")
    direction = (direction / norm).contiguous()

    strength = float(data.get("strength", 1.0))
    sites = data.get("sites")
    if not isinstance(sites, list) or not sites:
        raise ValueError(f"{path}: missing or empty sites list")
    site_mask = 0
    for s in sites:
        if s not in SITE_NAME_TO_BIT:
            raise ValueError(f"{path}: unknown abliteration site {s!r}")
        site_mask |= SITE_NAME_TO_BIT[s]
    name = str(data.get("name") or os.path.basename(lora_dir))
    logger.info(
        "stargate.abliteration: loaded sidecar %s (dim=%d, s=%.4f, sites=%s)",
        name,
        int(direction.numel()),
        strength,
        ",".join(sites),
    )
    return AbliterationSpec(
        name=name,
        direction=direction,
        strength=strength,
        site_mask=site_mask,
    )


class AbliterationRuntime:
    """Fixed-address per-slot GPU abliteration table bound to one worker."""

    def __init__(
        self,
        punica_wrapper: Any,
        max_loras: int,
        hidden_size: int,
        device: torch.device,
    ) -> None:
        self.punica_wrapper = punica_wrapper
        self.max_loras = int(max_loras)
        self.hidden_size = int(hidden_size)
        self.device = device
        with torch.inference_mode(False):
            self.slot_dirs = torch.zeros(
                (self.max_loras, self.hidden_size), dtype=torch.float32, device=device
            )
            self.slot_strengths = torch.zeros(
                (self.max_loras,), dtype=torch.float32, device=device
            )
            self.slot_site_masks = torch.zeros(
                (self.max_loras,), dtype=torch.int32, device=device
            )
        self._slot_strengths_cpu = [0.0] * self.max_loras
        self._slot_site_masks_cpu = [0] * self.max_loras

    def set_slot(self, slot: int, spec: AbliterationSpec | None) -> None:
        if slot < 0 or slot >= self.max_loras:
            return
        if spec is None:
            self.reset_slot(slot)
            return
        if int(spec.direction.numel()) != self.hidden_size:
            raise ValueError(
                f"abliteration sidecar {spec.name!r} dim {spec.direction.numel()} "
                f"!= model hidden_size {self.hidden_size}"
            )
        self._slot_strengths_cpu[slot] = float(spec.strength)
        self._slot_site_masks_cpu[slot] = int(spec.site_mask)
        with torch.inference_mode(False), torch.no_grad():
            self.slot_dirs[slot].copy_(spec.direction, non_blocking=True)
            self.slot_strengths.copy_(
                torch.tensor(self._slot_strengths_cpu, dtype=torch.float32),
                non_blocking=True,
            )
            self.slot_site_masks.copy_(
                torch.tensor(self._slot_site_masks_cpu, dtype=torch.int32),
                non_blocking=True,
            )

    def reset_slot(self, slot: int) -> None:
        if slot < 0 or slot >= self.max_loras:
            return
        self._slot_strengths_cpu[slot] = 0.0
        self._slot_site_masks_cpu[slot] = 0
        with torch.inference_mode(False), torch.no_grad():
            self.slot_dirs[slot].zero_()
            self.slot_strengths.copy_(
                torch.tensor(self._slot_strengths_cpu, dtype=torch.float32),
                non_blocking=True,
            )
            self.slot_site_masks.copy_(
                torch.tensor(self._slot_site_masks_cpu, dtype=torch.int32),
                non_blocking=True,
            )


_RUNTIME: AbliterationRuntime | None = None


def _find_language_punica_wrapper(model: Any) -> Any | None:
    """Locate the language-model PunicaWrapperGPU attached to any LoRA layer."""
    lm = getattr(model, "language_model", model)
    for mod in lm.modules():
        pw = getattr(mod, "punica_wrapper", None)
        if pw is not None:
            return pw
    for mod in model.modules():
        pw = getattr(mod, "punica_wrapper", None)
        if pw is not None:
            return pw
    return None


def _get_text_hidden_size(model: Any) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        tcfg = getattr(cfg, "text_config", cfg)
        h = getattr(tcfg, "hidden_size", None)
        if h is not None:
            return int(h)
    raise ValueError("Unable to determine text hidden_size for abliteration runtime")


def preinit_abliteration(
    model: Any,
    lora_config: Any,
    device: torch.device,
) -> AbliterationRuntime | None:
    """Initialize per-worker GPU abliteration buffers BEFORE torch.compile."""
    global _RUNTIME
    if not abliteration_enabled() or lora_config is None:
        _RUNTIME = None
        return None
    pw = _find_language_punica_wrapper(model)
    if pw is None:
        logger.warning(
            "stargate.abliteration: STARGATE_ABLITERATION_EPILOGUE=1 but no "
            "punica_wrapper found on model; epilogue stays disabled"
        )
        _RUNTIME = None
        return None
    hidden_size = _get_text_hidden_size(model)
    _RUNTIME = AbliterationRuntime(
        punica_wrapper=pw,
        max_loras=int(lora_config.max_loras),
        hidden_size=hidden_size,
        device=device,
    )
    logger.info(
        "stargate.abliteration: initialized epilogue runtime (max_loras=%d, H=%d, device=%s)",
        _RUNTIME.max_loras,
        hidden_size,
        device,
    )
    return _RUNTIME


def get_abliteration_runtime() -> AbliterationRuntime | None:
    return _RUNTIME


def abliteration_active() -> bool:
    return _RUNTIME is not None


def set_abliteration_slot(slot: int, spec: AbliterationSpec | None) -> None:
    if _RUNTIME is not None:
        _RUNTIME.set_slot(slot, spec)


def reset_abliteration_slot(slot: int) -> None:
    if _RUNTIME is not None:
        _RUNTIME.reset_slot(slot)


def _rank1_abliterate_fallback(
    y: torch.Tensor,
    token_lora_indices: torch.Tensor,
    rt: AbliterationRuntime,
    site_bit: int,
) -> None:
    m = int(y.shape[0])
    idx = token_lora_indices[:m]
    for slot in range(rt.max_loras):
        if not (rt._slot_site_masks_cpu[slot] & site_bit):
            continue
        s = rt._slot_strengths_cpu[slot]
        if s == 0.0:
            continue
        pos = torch.nonzero(idx == slot, as_tuple=True)[0]
        if pos.numel() == 0:
            continue
        r = rt.slot_dirs[slot]  # [H] float32
        rows = y.index_select(0, pos).float()
        dots = rows @ r  # [k]
        updated = (rows - (s * dots).unsqueeze(1) * r.unsqueeze(0)).to(y.dtype)
        y.index_copy_(0, pos, updated)


@torch.library.custom_op(
    "stargate_merlin::rank1_abliterate_inplace", mutates_args=("y",)
)
def _rank1_abliterate_op(
    y: torch.Tensor,
    token_lora_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    site_bit: int,
) -> None:
    if bool(no_lora_flag_cpu[0]):
        return
    rt = _RUNTIME
    if rt is None:
        return
    m = int(y.shape[0])
    if m <= 0:
        return
    if y.is_cuda and y.dtype == torch.bfloat16 and _OPS is not None:
        _OPS.rank1_abliterate_bf16(
            y,
            token_lora_indices,
            rt.slot_dirs,
            rt.slot_strengths,
            rt.slot_site_masks,
            int(site_bit),
        )
        return
    _rank1_abliterate_fallback(y, token_lora_indices, rt, int(site_bit))


@_rank1_abliterate_op.register_fake
def _rank1_abliterate_fake(
    y: torch.Tensor,
    token_lora_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    site_bit: int,
) -> None:
    return None


def maybe_apply_abliteration(y: torch.Tensor | None, site_bit: int) -> None:
    """In-place rank-1 abliteration hook (CUDA-graph & torch.compile safe)."""
    rt = _RUNTIME
    if rt is None or y is None:
        return
    if y.ndim < 2 or int(y.shape[-1]) != rt.hidden_size:
        return
    y2d = y if y.ndim == 2 else y.view(-1, y.shape[-1])
    pw = rt.punica_wrapper
    torch.ops.stargate_merlin.rank1_abliterate_inplace(
        y2d,
        pw.token_lora_indices,
        pw.token_mapping_meta.no_lora_flag_cpu,
        int(site_bit),
    )
