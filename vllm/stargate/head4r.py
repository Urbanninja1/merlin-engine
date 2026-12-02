"""Phase 4A: `head4r` exact BF16 lm_head rescoring from pinned host RAM (0 GPU VRAM).

Env switches:
  * STARGATE_HEAD4R=1              : Enable top-K + verbalizer BF16 rescoring (default 0)
  * STARGATE_HEAD4R_K=128          : Number of top-K candidates to rescore (default 128)
  * STARGATE_HEAD4R_WEIGHT_PATH    : Safetensors file containing BF16 `lm_head.weight`
                                     (default: /models/hf/qwen38-club-frozenlock-b4c61732/model-00007-of-00007.safetensors)
  * STARGATE_HEAD4R_FORCE_TOKENS   : Comma-separated token IDs always rescored when lm_head
                                     LoRA is active (defaults to AutoTrust's 24 verbalizers).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.stargate import env_flag

logger = init_logger(__name__)

DEFAULT_BF16_HEAD_PATH = (
    "/models/hf/qwen38-club-frozenlock-b4c61732/model-00007-of-00007.safetensors"
)
# Exact 24 verbalizers from AutoTrust-Decider-Pro-Vision-27B decision_head.json
DEFAULT_AUTOTRUST_VERBALIZERS = (
    3721, 1802, 15, 16, 17, 18, 19, 20,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
)


def head4r_enabled() -> bool:
    return env_flag("STARGATE_HEAD4R", default=False)


def target_lm_head_quant_mode() -> str | None:
    """Return 'int4' or 'int8' when STARGATE_TARGET_LM_HEAD_INT4 is enabled, else None."""
    raw = (os.environ.get("STARGATE_TARGET_LM_HEAD_INT4", "") or "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return None
    if raw in ("1", "true", "yes", "on", "int4"):
        return "int4"
    if raw == "int8":
        return "int8"
    raise ValueError(f"STARGATE_TARGET_LM_HEAD_INT4 must be 0/1/int4/int8 (got {raw!r})")


class _Head4RState:
    def __init__(self) -> None:
        self.loaded = False
        self.disabled = False
        self.weight_cpu_pinned: torch.Tensor | None = None
        self.weight_uva: torch.Tensor | None = None
        self.h_start: int = 0
        self.h_end: int = 0
        self.tp_size: int = 1
        self.vocab_size: int = 0
        self.k: int = int(os.environ.get("STARGATE_HEAD4R_K", "128"))
        self.force_tokens_gpu: torch.Tensor | None = None
        self.ops: Any = None

    def register_weight(
        self,
        weight: torch.Tensor,
        device: torch.device,
        org_vocab_size: int | None = None,
    ) -> bool:
        """Pin an already-loaded TP=1 BF16 lm_head weight directly into UVA host RAM.

        Avoids hardcoding a safetensors shard path when quantizing the target
        lm_head in-place (e.g. STARGATE_TARGET_LM_HEAD_INT4=1 + STARGATE_HEAD4R=1).
        """
        if weight.ndim != 2:
            return False
        w = weight.detach()
        if org_vocab_size is not None and 0 < org_vocab_size < w.shape[0]:
            w = w[:org_vocab_size]
        vocab_size, hidden_size = int(w.shape[0]), int(w.shape[1])
        w_cpu = w.to(device="cpu", dtype=torch.bfloat16).contiguous()
        del w
        try:
            if device.type == "cuda":
                from vllm.stargate import _stargate_merlin_ops as ops
                from vllm.stargate.pinned_arena import (
                    pin_tensor_uva_exact,
                    trim_glibc_heap,
                )

                self.ops = ops
                self.weight_cpu_pinned, self.weight_uva = pin_tensor_uva_exact(w_cpu)
                del w_cpu
                trim_glibc_heap()
            else:
                self.ops = None
                self.weight_cpu_pinned = w_cpu
                self.weight_uva = w_cpu

            self.h_start = 0
            self.h_end = hidden_size
            self.tp_size = 1
            self.vocab_size = vocab_size
            self.k = int(os.environ.get("STARGATE_HEAD4R_K", "128"))

            raw_force = os.environ.get("STARGATE_HEAD4R_FORCE_TOKENS", "").strip()
            if raw_force:
                force_ids = [int(x) for x in raw_force.split(",") if x.strip()]
            else:
                force_ids = list(DEFAULT_AUTOTRUST_VERBALIZERS)
            force_ids = [tid for tid in force_ids if 0 <= tid < vocab_size]
            self.force_tokens_gpu = torch.tensor(force_ids, dtype=torch.int64, device=device)
            self.disabled = False
            self.loaded = True
            logger.info(
                "head4r: registered live BF16 lm_head weight [%d, %d] in pinned UVA host RAM "
                "(%.2f GiB host RAM, 0 GiB VRAM, K=%d)",
                vocab_size,
                hidden_size,
                self.weight_cpu_pinned.nbytes / (1024**3),
                self.k,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("head4r: register_weight failed (%s); falling back", exc)
            return False

    def ensure_loaded(self, device: torch.device, hidden_size: int, vocab_size: int) -> bool:
        if self.disabled:
            return False
        if self.loaded:
            return self.vocab_size == vocab_size
        path_str = os.environ.get("STARGATE_HEAD4R_WEIGHT_PATH", DEFAULT_BF16_HEAD_PATH)
        path = Path(path_str)
        if not path.is_file():
            logger.warning_once("head4r: BF16 lm_head weight not found at %s; disabled", path)
            self.disabled = True
            return False
        try:
            from safetensors.torch import safe_open
            from vllm.distributed.parallel_state import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )
            from vllm.stargate import _stargate_merlin_ops as ops

            self.ops = ops
            try:
                tp_rank = get_tensor_model_parallel_rank()
                tp_size = get_tensor_model_parallel_world_size()
            except Exception:
                tp_rank, tp_size = 0, 1

            assert hidden_size % tp_size == 0
            shard = hidden_size // tp_size
            self.h_start = tp_rank * shard
            self.h_end = self.h_start + shard
            self.tp_size = tp_size

            with safe_open(str(path), framework="pt", device="cpu") as f:
                key = "lm_head.weight"
                if key not in f.keys():
                    key = next(k for k in f.keys() if k.endswith("lm_head.weight"))
                # Slice only this rank's hidden-dim columns via safetensors get_slice
                # so we never materialize the full 2.37 GiB weight tensor on CPU.
                sl = f.get_slice(key)
                shape = tuple(sl.get_shape())
                if len(shape) != 2 or shape[0] != vocab_size or shape[1] != hidden_size:
                    logger.warning(
                        "head4r: shape mismatch %s vs expected (%d, %d); disabled",
                        shape, vocab_size, hidden_size,
                    )
                    self.disabled = True
                    return False
                shard_cpu = sl[:, self.h_start : self.h_end].to(torch.bfloat16).contiguous()

            from vllm.stargate.pinned_arena import pin_tensor_uva_exact, trim_glibc_heap

            self.weight_cpu_pinned, self.weight_uva = pin_tensor_uva_exact(shard_cpu)
            del shard_cpu
            trim_glibc_heap()
            self.vocab_size = vocab_size

            raw_force = os.environ.get("STARGATE_HEAD4R_FORCE_TOKENS", "").strip()
            if raw_force:
                force_ids = [int(x) for x in raw_force.split(",") if x.strip()]
            else:
                force_ids = list(DEFAULT_AUTOTRUST_VERBALIZERS)
            force_ids = [tid for tid in force_ids if 0 <= tid < vocab_size]
            self.force_tokens_gpu = torch.tensor(force_ids, dtype=torch.int64, device=device)

            self.loaded = True
            logger.info(
                "head4r: loaded pinned UVA BF16 lm_head shard [%d, %d:%d] (%.2f GiB host RAM, 0 GiB VRAM, K=%d, force=%d)",
                vocab_size,
                self.h_start,
                self.h_end,
                self.weight_cpu_pinned.nbytes / (1024**3),
                self.k,
                len(force_ids),
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("head4r: initialization failed (%s); falling back to base head", exc)
            self.disabled = True
            return False


_STATE = _Head4RState()


def register_head4r_weight(
    weight: torch.Tensor,
    device: torch.device,
    org_vocab_size: int | None = None,
) -> bool:
    return _STATE.register_weight(weight, device, org_vocab_size=org_vocab_size)


def maybe_quantize_target_lm_head(target_model: torch.nn.Module) -> bool:
    """Optionally quantize the target model's BF16 lm_head to Marlin INT4/INT8
    in-place (opt-in via STARGATE_TARGET_LM_HEAD_INT4=1) and pin its exact BF16
    weight into head4r host UVA RAM so target logits keep exact top-K BF16/FP32
    accuracy while target + MTP drafter share one single 0.31 GiB INT4 head.

    Runs after load_lora_model() and before speculator.load_model().
    """
    mode = target_lm_head_quant_mode()
    if mode is None:
        return False

    import gc

    from vllm.model_executor.layers.draft_lm_head_quant import QuantizedDraftLMHead
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    owner = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    head = getattr(owner, "lm_head", None)
    if head is None and owner is not target_model:
        owner = target_model
        head = getattr(owner, "lm_head", None)
    if head is None or isinstance(head, QuantizedDraftLMHead):
        return False
    if (
        type(head) is not ParallelLMHead
        or not isinstance(head.quant_method, UnquantizedEmbeddingMethod)
        or not head.weight.is_floating_point()
    ):
        logger.warning(
            "target_lm_head_quant: skipping unsupported lm_head type %s",
            type(head).__name__,
        )
        return False
    inner = getattr(owner, "model", None)
    if inner is not None and getattr(inner, "embed_tokens", None) is head:
        logger.warning("target_lm_head_quant: skipping tied embed_tokens/lm_head")
        return False

    weight = head.weight
    device = weight.device
    old_bytes = weight.numel() * weight.element_size()

    if head4r_enabled():
        if head.tp_size == 1:
            ok = register_head4r_weight(
                weight,
                device=device,
                org_vocab_size=getattr(head, "org_vocab_size", None),
            )
            if not ok:
                logger.warning(
                    "target_lm_head_quant: head4r weight registration failed; keeping BF16 target lm_head"
                )
                return False
        else:
            logger.info(
                "target_lm_head_quant: TP=%d > 1; head4r will load hidden-sharded BF16 weight from STARGATE_HEAD4R_WEIGHT_PATH",
                head.tp_size,
            )

    q_head = QuantizedDraftLMHead(head, mode)
    new_bytes = (
        q_head.qweight.numel() * q_head.qweight.element_size()
        + q_head.scales.numel() * q_head.scales.element_size()
    )
    owner.lm_head = q_head

    # Break Parameter.weight_loader -> bound method refcycle so CUDA frees the BF16 weight immediately.
    del weight
    head._parameters.clear()
    head._buffers.clear()
    del head
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    logger.info(
        "target_lm_head_quant: replaced target BF16 lm_head (%.1f MiB) with shared %s Marlin head "
        "(%.1f MiB, net VRAM saved %.1f MiB, head4r=%s)",
        old_bytes / (1024**2),
        mode.upper(),
        new_bytes / (1024**2),
        (old_bytes - new_bytes) / (1024**2),
        head4r_enabled(),
    )
    return True


def maybe_apply_head4r(
    logits: torch.Tensor | None,
    hidden_states: torch.Tensor,
    *,
    pre_lora_logits: torch.Tensor | None = None,
    include_force_tokens: bool = False,
) -> torch.Tensor | None:
    """Rescore top-K (+ optional AutoTrust verbalizers) logits in exact BF16/FP32."""
    if logits is None or not head4r_enabled() or not logits.is_cuda:
        return logits
    if logits.ndim != 2 or hidden_states.ndim != 2:
        return logits
    n_rows, vocab_size = logits.shape
    hidden_size = hidden_states.shape[1]
    if n_rows == 0 or not _STATE.ensure_loaded(logits.device, hidden_size, vocab_size):
        return logits

    k = min(_STATE.k, vocab_size)
    try:
        from vllm.model_executor.layers.logits_processor import _topk

        topk_ids = _topk(logits, k)[1].to(torch.int64)  # [N, K] int64 (FlashInfer radix top-k)
    except Exception:  # noqa: BLE001
        topk_ids = torch.topk(logits, k, dim=-1).indices  # [N, K] int64

    if include_force_tokens and _STATE.force_tokens_gpu is not None and _STATE.force_tokens_gpu.numel() > 0:
        force_rep = _STATE.force_tokens_gpu.unsqueeze(0).expand(n_rows, -1)
        cand_ids = torch.cat([topk_ids, force_rep], dim=-1).contiguous()
    else:
        cand_ids = topk_ids.contiguous()

    h_shard = hidden_states[:, _STATE.h_start : _STATE.h_end].to(torch.bfloat16).contiguous()
    exact_fp32 = torch.empty(cand_ids.shape, dtype=torch.float32, device=logits.device)
    _STATE.ops.head4r_rescore_bf16(h_shard, _STATE.weight_uva, cand_ids, exact_fp32)

    if _STATE.tp_size > 1:
        from vllm.stargate import nv4_fused_ar

        if (
            nv4_fused_ar._NV4_AVAILABLE
            and _STATE.tp_size in (2, 4)
            and n_rows <= nv4_fused_ar.NV4_MAX_TOKENS
            and cand_ids.shape[1] <= 2560
            and hasattr(_STATE.ops, "nv4_allreduce_fp32")
        ):
            reduced = torch.empty_like(exact_fp32)
            _STATE.ops.nv4_allreduce_fp32(exact_fp32, reduced)
            exact_fp32 = reduced
        else:
            from vllm.distributed.communication_op import tensor_model_parallel_all_reduce

            exact_fp32 = tensor_model_parallel_all_reduce(exact_fp32)

    if pre_lora_logits is not None:
        # Preserve exact lm_head LoRA delta computed by Punica on top of exact BF16 base logit.
        lora_delta = logits.gather(1, cand_ids).float() - pre_lora_logits.gather(1, cand_ids).float()
        exact_fp32 = exact_fp32 + lora_delta

    logits.scatter_(1, cand_ids, exact_fp32.to(logits.dtype))
    return logits
