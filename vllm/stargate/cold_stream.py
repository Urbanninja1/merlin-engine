# SPDX-License-Identifier: Apache-2.0
"""Per-layer streaming cold-expert offload (Stage 1 UVA & Stage 2 Zen-3 CPU).

Default OFF (``STARGATE_COLD_EXPERTS_STREAM_LOAD`` unset or ``0``): zero change
to stock Merlin loading and ``cold_experts.attach()``.

Why streaming load is required on 2 x 24 GiB (``nvlink_pair``)
--------------------------------------------------------------
Stock Merlin allocates every MoE layer's packed weights on CUDA during
``create_model()`` and only splits them in ``cold_experts.attach()`` AFTER all
48 layers have been loaded and Marlin-repacked. On TP=2 + EP for
Qwen3.8-Flash-Next (60.4 GB routed INT4 experts -> 30.2 GB/card), both initial
allocation and post-load repack OOM a 24 GiB card before ``attach()`` runs.

With ``STARGATE_COLD_EXPERTS_STREAM_LOAD=1`` and ``MERLIN_COLD_EXPERTS`` set:

1. ``create_weights()`` allocates ``w13_weight_packed`` / ``w2_weight_packed``
   on CPU for targeted non-MTP layers (scales stay on GPU: ~0.94 GB/card).
2. ``load_weights()`` reads safetensors directly into those CPU tensors.
3. ``process_weights_after_loading()`` processes ONE layer at a time:
   - **Stage 1 (``STARGATE_CPU_COLD_EXPERTS=0``):** moves one layer (629 MB) to
     CUDA, runs chunked Marlin repack, immediately runs ``cold_experts.split_layer()``
     (keeping ``hot_frac`` in VRAM and pinning the Marlin master to host UVA),
     and frees the full GPU tensor before moving to the next layer.
   - **Stage 2 (``STARGATE_CPU_COLD_EXPERTS=1``):** packs the pristine CPU
     N-first INT4 weights + BF16 scales directly into the Zen-3 AVX2 host bank
     (one single 56.3 GiB host copy, zero duplicate Marlin host master), moves
     ONLY the ``hot_frac`` rows to CUDA for Marlin repack, rebinds the layer's
     packed parameters to zero-copy views of the Zen-3 bank, and registers a
     ``ColdSplit`` with ``cpu_layer`` attached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from typing import Any

import torch

from vllm.merlin import cold_experts as CE
from vllm.merlin import cold_experts_plan as P
from vllm.stargate import env_flag

logger = logging.getLogger("vllm.stargate.cold_stream")

ENV_STREAM_LOAD = "STARGATE_COLD_EXPERTS_STREAM_LOAD"
ENV_CPU_COLD = "STARGATE_CPU_COLD_EXPERTS"
ENV_HOST_COLD_SCALES = "STARGATE_HOST_COLD_SCALES"
ENV_MTP_COLD = "STARGATE_MTP_COLD_EXPERTS"
ENV_MTP_HOT_FRAC = "STARGATE_MTP_HOT_FRAC"

_SETTINGS_CACHE: dict[tuple[str, str, str], P.Settings | None] = {}


def _flag(name: str, environ: dict[str, str] | None = None, default: bool = False) -> bool:
    if environ is None:
        return env_flag(name, default=default)
    raw = environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def stream_load_enabled(environ: dict[str, str] | None = None) -> bool:
    return _flag(ENV_STREAM_LOAD, environ=environ, default=False)


def cpu_cold_enabled(environ: dict[str, str] | None = None) -> bool:
    return _flag(ENV_CPU_COLD, environ=environ, default=False)


def host_cold_scales_enabled(environ: dict[str, str] | None = None) -> bool:
    """When True (with streaming Stage-2 CPU cold offload), allocate and retain
    full per-layer Marlin scale masters in pinned host RAM and keep only hot
    expert scales on GPU (~1.6 GiB VRAM saved on TP=1 Flash-Next)."""
    return _flag(ENV_HOST_COLD_SCALES, environ=environ, default=False)


def mtp_cold_enabled(environ: dict[str, str] | None = None) -> bool:
    """Opt-in: offload MTP drafter routed MoE experts through Stage-2 Zen-3 CPU
    bank + adaptive hot cache (~0.91 GiB VRAM saved on TP=1 Flash-Next at 25% hot)."""
    return _flag(ENV_MTP_COLD, environ=environ, default=False)


def mtp_hot_frac(environ: dict[str, str] | None = None) -> float:
    env = os.environ if environ is None else environ
    raw = (env.get(ENV_MTP_HOT_FRAC, "") or "").strip()
    if not raw:
        return 0.25
    val = float(raw)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{ENV_MTP_HOT_FRAC} must be in [0, 1] (got {raw!r})")
    return val


def _cached_settings(environ: dict[str, str] | None = None) -> P.Settings | None:
    env = os.environ if environ is None else environ
    key = tuple((env.get(k) or "").strip() for k in P.ENV_NAMES)
    if key in _SETTINGS_CACHE:
        return _SETTINGS_CACHE[key]
    st = P.settings_from_env(env)
    # Keep cache tiny (unit tests may cycle temporary profile files).
    if len(_SETTINGS_CACHE) > 8:
        _SETTINGS_CACHE.clear()
    _SETTINGS_CACHE[key] = st
    return st


def clear_cache() -> None:
    _SETTINGS_CACHE.clear()


def _is_mtp_name(name: str) -> bool:
    parts = name.split(".")
    return "mtp" in parts or any(p.startswith("mtp_") for p in parts)


def cold_stream_weight_device(
    layer_name: str | None,
    environ: dict[str, str] | None = None,
) -> tuple[torch.device | None, int | None]:
    """Return ``(torch.device("cpu"), layer_idx)`` for a streamed cold-expert
    layer, or ``(None, None)`` to preserve stock allocation."""
    if not layer_name or not stream_load_enabled(environ):
        return None, None
    st = _cached_settings(environ)
    if st is None:
        return None, None
    layer_idx = CE._layer_index(layer_name)
    if layer_idx is None:
        return None, None
    if _is_mtp_name(layer_name):
        if not mtp_cold_enabled(environ):
            return None, None
        return torch.device("cpu"), layer_idx
    if layer_idx not in st.layers:
        return None, None
    return torch.device("cpu"), layer_idx


@dataclass
class StreamState:
    settings: P.Settings
    wanted: set[int]
    num_experts: int
    use_cpu: bool
    host_cold_scales: bool = False
    is_mtp: bool = False
    hot_frac_override: float | None = None
    checkpoint_dir: str | None = None
    done: list[CE.ColdSplit] = field(default_factory=list)
    cpu_layers: int = 0
    uva_layers: int = 0


def prepare_stream_state(
    model: torch.nn.Module,
    checkpoint_dir: str | None = None,
    environ: dict[str, str] | None = None,
) -> StreamState | None:
    """Validate cold-expert profile once before per-module post-load processing."""
    if not stream_load_enabled(environ):
        return None
    is_mtp = "MTP" in type(model).__name__
    if is_mtp and not mtp_cold_enabled(environ):
        return None
    st = P.settings_from_env(environ)
    if st is None:
        return None
    status = P.check_checkpoint(st.profile, checkpoint_dir)
    if status != "ok":
        logger.warning(
            "cold experts (stream): profile %s is %s for this checkpoint (%s)",
            st.path,
            "a placeholder, not tied to a checkpoint"
            if status == "placeholder"
            else "unverified: no local config.json",
            checkpoint_dir,
        )
    return StreamState(
        settings=st,
        wanted=set(st.layers),
        num_experts=int(st.profile["num_experts"]),
        use_cpu=cpu_cold_enabled(environ),
        host_cold_scales=host_cold_scales_enabled(environ),
        is_mtp=is_mtp,
        hot_frac_override=mtp_hot_frac(environ) if is_mtp else None,
        checkpoint_dir=checkpoint_dir,
    )


def _validate_module_for_split(
    name: str,
    mod: torch.nn.Module,
    own: dict[str, torch.nn.Parameter],
    expected_experts: int,
) -> int:
    extra = [
        k for k in own if k not in CE.ROUTER_SIDE and any(m in k for m in CE.EXTRA_MARKERS)
    ]
    if extra:
        raise RuntimeError(f"cold experts (stream): {name} has {extra}, which the split does not carry")
    par = getattr(getattr(mod, "moe_config", None), "moe_parallel_config", None)
    if getattr(par, "enable_eplb", False):
        raise RuntimeError(f"cold experts (stream): {name} has EPLB on, which moves experts at runtime")
    if any(getattr(own[k], "_vllm_is_uva_offloaded", False) for k in CE.WEIGHT_NAMES):
        raise RuntimeError(f"cold experts (stream): {name} is already UVA-offloaded")
    G = int(getattr(mod, "global_num_experts", expected_experts))
    if G != expected_experts:
        raise RuntimeError(f"cold experts (stream): {name} has {G} experts, the profile {expected_experts}")
    return G


def _can_use_stage2_cpu(module: torch.nn.Module, quant_method: Any) -> tuple[bool, str]:
    """Check whether this layer matches our exact Stage 2 W4A16 BF16 g128 Zen-3 kernel."""
    if not getattr(quant_method, "is_marlin", False):
        return False, "quant_method is not Marlin"
    if not getattr(quant_method, "symmetric", False):
        return False, "asymmetric quantization not supported by Zen-3 W4A16 op"
    if getattr(quant_method, "num_bits", None) != 4:
        return False, f"num_bits={getattr(quant_method, 'num_bits', None)} != 4"
    if getattr(quant_method, "group_size", None) != 128:
        return False, f"group_size={getattr(quant_method, 'group_size', None)} != 128"
    if getattr(quant_method, "input_dtype", None) is not None:
        return False, f"input_dtype={getattr(quant_method, 'input_dtype', None)} != None (W4A16 BF16)"
    moe = getattr(quant_method, "moe", None)
    if moe is None or not getattr(moe, "is_act_and_mul", False):
        return False, "non-gated MoE activation"
    if getattr(moe, "has_bias", False):
        return False, "per-expert bias not supported"
    from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
        swigluoai_w13_interleave_perm,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_moe_padded_intermediate,
    )

    if swigluoai_w13_interleave_perm(
        quant_method.experts_cls,
        moe.activation,
        module.w13_weight_packed.size(1),
        module.w13_weight_packed.device,
    ) is not None:
        return False, "swigluoai interleave perm active"
    inter = int(module.intermediate_size_per_partition)
    if marlin_moe_padded_intermediate(inter, 128) != inter:
        return False, f"padded intermediate size ({inter})"
    if (
        module.w13_weight_scale.dtype != torch.bfloat16
        or module.w2_weight_scale.dtype != torch.bfloat16
    ):
        return False, "scales are not bfloat16"
    if (
        module.w13_weight_packed.shape[1] % 8 != 0
        or module.w2_weight_packed.shape[1] % 8 != 0
        or (module.w13_weight_packed.shape[2] * 8) % 128 != 0
        or (module.w2_weight_packed.shape[2] * 8) % 128 != 0
    ):
        return False, "dimensions not divisible by (N%8, K%128)"
    return True, "ok"


def _process_stage2_cpu_layer(
    state: StreamState,
    name: str,
    layer_idx: int,
    module: torch.nn.Module,
    quant_method: Any,
    target_device: torch.device,
    global_experts: int,
) -> CE.ColdSplit:
    """Pack full local experts into the Zen-3 AVX2 CPU bank and Marlin-repack
    ONLY the hot subset on GPU."""
    from vllm.merlin import moe_repack_chunk
    from vllm.merlin.quant_scales import validate_checkpoint_scale
    from vllm.model_executor.utils import replace_parameter
    from vllm.stargate import cpu_cold_moe

    validate_checkpoint_scale(module, "w13_weight_scale")
    validate_checkpoint_scale(module, "w2_weight_scale")

    w13_cpu = module.w13_weight_packed.data
    w2_cpu = module.w2_weight_packed.data
    if w13_cpu.device.type != "cpu":
        w13_cpu = w13_cpu.to("cpu")
    if w2_cpu.device.type != "cpu":
        w2_cpu = w2_cpu.to("cpu")

    s13_raw = module.w13_weight_scale.data
    s2_raw = module.w2_weight_scale.data

    expert_map = getattr(module, "expert_map", None)
    if expert_map is None:
        local_of = list(range(global_experts))
    else:
        local_of = [int(x) for x in expert_map.detach().to("cpu").tolist()]
    if len(local_of) != global_experts:
        raise RuntimeError(
            f"cold experts (stream): {name} expert map has {len(local_of)} entries, not {global_experts}"
        )

    ranking = state.settings.profile["ranking"].get(str(layer_idx))
    if ranking is None:
        # MTP layers (e.g. layer 48) are outside backbone profile rankings; seed neutrally
        # and let adaptive hot-set promotion warm the active drafter experts.
        ranking = list(range(global_experts))
    hot_frac = (
        state.hot_frac_override
        if state.hot_frac_override is not None
        else state.settings.hot_frac
    )
    plan = P.plan_layer(
        layer_idx,
        ranking,
        local_of,
        hot_frac,
    )
    if plan.n_local != w13_cpu.shape[0]:
        raise RuntimeError(
            f"cold experts (stream): {name} plan has {plan.n_local} local experts, tensor has {w13_cpu.shape[0]}"
        )

    E_local, w13_n, w13_k_packed = w13_cpu.shape
    K = w13_k_packed * 8
    N = w13_n // 2
    assert w2_cpu.shape == (E_local, K, N // 8), f"unexpected w2 shape {tuple(w2_cpu.shape)}"

    # 1. Pack Zen-3 AVX2 CPU bank (avoid D2H copy when scales were already loaded on CPU).
    s13_cpu = (
        s13_raw.detach().contiguous()
        if s13_raw.device.type == "cpu"
        else s13_raw.detach().to("cpu", non_blocking=False).contiguous()
    )
    s2_cpu = (
        s2_raw.detach().contiguous()
        if s2_raw.device.type == "cpu"
        else s2_raw.detach().to("cpu", non_blocking=False).contiguous()
    )
    cpu_layer = cpu_cold_moe.create_layer(
        layer_idx=layer_idx,
        w13_nfirst=w13_cpu.contiguous(),
        w2_nfirst=w2_cpu.contiguous(),
        s13_nfirst=s13_cpu,
        s2_nfirst=s2_cpu,
        group_size=128,
    )
    del s13_cpu, s2_cpu

    # 2. Slice ONLY hot experts on CPU, move to GPU, and free full CPU N-first copy.
    repack_chunk = moe_repack_chunk.chunk_bytes() or (64 << 20)
    if plan.n_hot:
        idx_cpu = torch.tensor(plan.hot_local, dtype=torch.long, device="cpu")
        hot_w1_nfirst_gpu = w13_cpu.index_select(0, idx_cpu).to(target_device).contiguous()
        hot_w2_nfirst_gpu = w2_cpu.index_select(0, idx_cpu).to(target_device).contiguous()
        del idx_cpu
    else:
        hot_w1_nfirst_gpu = None
        hot_w2_nfirst_gpu = None

    # Release original un-repacked CPU tensors immediately.
    del w13_cpu, w2_cpu

    # 3. Marlin-repack ONLY the hot weights on GPU.
    if plan.n_hot:
        hot_w1 = moe_repack_chunk.repack_qweight(
            hot_w1_nfirst_gpu,
            num_bits=4,
            pack_factor=8,
            is_a_8bit=False,
            fp8_preprocess=False,
            max_chunk_bytes=repack_chunk,
        )
        hot_w2 = moe_repack_chunk.repack_qweight(
            hot_w2_nfirst_gpu,
            num_bits=4,
            pack_factor=8,
            is_a_8bit=False,
            fp8_preprocess=False,
            max_chunk_bytes=repack_chunk,
        )
        del hot_w1_nfirst_gpu, hot_w2_nfirst_gpu
    else:
        hot_w1 = None
        hot_w2 = None

    # 4. Permute this layer's scales on GPU (exact match to _process_weights_marlin)
    # and slice hot scales; if STARGATE_HOST_COLD_SCALES=1, park the full permuted
    # scale masters in pinned host RAM so VRAM holds ONLY the hot subset.
    s13_gpu = s13_raw if s13_raw.device == target_device else s13_raw.to(target_device).contiguous()
    s2_gpu = s2_raw if s2_raw.device == target_device else s2_raw.to(target_device).contiguous()
    del s13_raw, s2_raw

    inter = int(module.intermediate_size_per_partition)
    marlin_s13 = moe_repack_chunk.permute_scales(
        s13_gpu,
        size_k=lambda _groups: inter,
        group_size=128,
        is_a_8bit=False,
        fp8_scale=False,
        max_chunk_bytes=repack_chunk,
    )
    marlin_s2 = moe_repack_chunk.permute_scales(
        s2_gpu,
        size_k=lambda groups: groups * 128,
        group_size=128,
        is_a_8bit=False,
        fp8_scale=False,
        max_chunk_bytes=repack_chunk,
    )
    del s13_gpu, s2_gpu

    if plan.n_hot:
        idx_gpu = torch.tensor(plan.hot_local, dtype=torch.long, device=target_device)
        hot_s1 = marlin_s13.index_select(0, idx_gpu).contiguous()
        hot_s2 = marlin_s2.index_select(0, idx_gpu).contiguous()
        del idx_gpu
    else:
        hot_s1 = None
        hot_s2 = None

    if state.host_cold_scales:
        # Pageable CPU tensors: Stage-3 prefill gathers selected rows into its
        # own small pinned ping-pong ring, and adaptive swap copies <=4 rows.
        # Avoiding 96 x cudaHostAlloc saves ~1.88 GiB of locked pinned RAM and
        # prevents boot-time pin stalls.
        host_s13 = marlin_s13.detach().to("cpu", non_blocking=False).contiguous()
        host_s2 = marlin_s2.detach().to("cpu", non_blocking=False).contiguous()
        del marlin_s13, marlin_s2
        replace_parameter(module, "w13_weight_scale", host_s13)
        replace_parameter(module, "w2_weight_scale", host_s2)
    else:
        replace_parameter(module, "w13_weight_scale", marlin_s13)
        replace_parameter(module, "w2_weight_scale", marlin_s2)

    # 5. Rebind layer's packed weight parameters to zero-copy views of the Zen-3
    # CPU buffers with exact Marlin tensor shapes (E, K//16, 2*N*2) / (E, N//16, K*2).
    w1_master = cpu_layer.w13_marlin_shape_view()
    w2_master = cpu_layer.w2_marlin_shape_view()
    replace_parameter(module, "w13_weight_packed", w1_master)
    replace_parameter(module, "w2_weight_packed", w2_master)
    module.w13_weight_packed._merlin_cold_split = True
    module.w2_weight_packed._merlin_cold_split = True
    module.w13_weight = module.w13_weight_packed
    module.w2_weight = module.w2_weight_packed

    quant_method._setup_kernel(module)
    if hasattr(module, "update_param_tp_status"):
        module.update_param_tp_status()
    if not CE._marlin_kernel(module):
        raise RuntimeError(f"cold experts (stream): {name} does not run the Marlin MoE kernel")

    hot_map = torch.tensor(plan.hot_map, dtype=torch.int32, device=target_device)
    cold_map = torch.tensor(plan.cold_map, dtype=torch.int32, device=target_device)
    split = CE.ColdSplit(
        name=name,
        layer=layer_idx,
        plan=plan,
        master_w1=module.w13_weight_packed.data,
        master_w2=module.w2_weight_packed.data,
        scale1=module.w13_weight_scale.data,
        scale2=module.w2_weight_scale.data,
        hot_w1=hot_w1,
        hot_w2=hot_w2,
        hot_s1=hot_s1,
        hot_s2=hot_s2,
        hot_map=hot_map,
        cold_map=cold_map,
        expert_map_ptr=None if expert_map is None else expert_map.data_ptr(),
        cpu_layer=cpu_layer,
    )
    if CE.adaptive_settings() is not None and plan.n_hot:
        global_of = {loc: g for g, loc in enumerate(local_of) if loc >= 0}
        split.counts = torch.zeros(global_experts, dtype=torch.float32, device=target_device)
        split.row_local = torch.tensor(plan.hot_local, dtype=torch.long, device=target_device)
        split.row_global = torch.tensor(
            [global_of[r] for r in plan.hot_local], dtype=torch.long, device=target_device
        )
        if not CE._ADAPTIVE["atexit"]:
            import atexit

            atexit.register(CE.adaptive_report, True)
            CE._ADAPTIVE["atexit"] = True

    CE._REG[split.master_w1.data_ptr()] = split
    return split


def process_and_split_module(
    state: StreamState | None,
    name: str,
    module: torch.nn.Module,
    quant_method: Any,
    target_device: torch.device,
) -> bool:
    """Handle one streamed cold-expert MoE layer inside ``process_weights_after_loading``.

    Returns ``True`` if this module was processed and split here (caller skips
    the stock path for this module), or ``False`` otherwise.
    """
    if state is None or target_device.type != "cuda":
        return False

    own = dict(module.named_parameters(recurse=False))
    if not all(k in own for k in CE.WEIGHT_NAMES + CE.SCALE_NAMES):
        return False
    if getattr(own[CE.WEIGHT_NAMES[0]], "_merlin_cold_split", False):
        return False

    layer_idx = getattr(module, "_stargate_cold_stream_layer", None)
    if layer_idx is None:
        if _is_mtp_name(name) and not state.is_mtp:
            return False
        layer_idx = CE._layer_index(name)
        if layer_idx is None:
            return False
    if not state.is_mtp and layer_idx not in state.wanted:
        return False

    G = _validate_module_for_split(name, module, own, state.num_experts)

    from vllm.merlin import load_peak_log, repack_release
    from vllm.utils.mem_utils import release_device_memory_under_pressure

    use_stage2 = False
    if state.use_cpu:
        ok, why = _can_use_stage2_cpu(module, quant_method)
        if ok:
            use_stage2 = True
        else:
            logger.warning(
                "cold experts (stream): layer %d (%s) cannot use Stage-2 Zen-3 CPU op (%s); "
                "falling back to Stage-1 UVA",
                layer_idx,
                name,
                why,
            )

    with load_peak_log.bracket(name or "<root>", target_device):
        if use_stage2:
            split = _process_stage2_cpu_layer(
                state, name, layer_idx, module, quant_method, target_device, G
            )
            state.cpu_layers += 1
        else:
            # Stage 1: move THIS layer's packed weights (and host-allocated scales, if any)
            # to GPU, repack in-place, immediately split hot GPU / cold pinned UVA, and release GPU master.
            for k in CE.WEIGHT_NAMES + CE.SCALE_NAMES:
                p = own[k]
                if p.device != target_device:
                    old = p.data
                    p.data = old.to(target_device)
                    del old
            quant_method.process_weights_after_loading(module)
            if hasattr(module, "update_param_tp_status"):
                module.update_param_tp_status()
            if not CE._marlin_kernel(module):
                raise RuntimeError(
                    f"cold experts (stream): {name} does not run the Marlin MoE kernel"
                )
            own_after = dict(module.named_parameters(recurse=False))
            ranking = state.settings.profile["ranking"].get(str(layer_idx))
            if ranking is None:
                ranking = list(range(G))
            hot_frac = (
                state.hot_frac_override
                if state.hot_frac_override is not None
                else state.settings.hot_frac
            )
            split = CE.split_layer(
                name,
                layer_idx,
                own_after,
                getattr(module, "expert_map", None),
                G,
                ranking,
                hot_frac,
            )
            # Re-sync modular kernel aliases onto the rebound Parameter data.
            if hasattr(module, "w13_weight"):
                module.w13_weight = module.w13_weight_packed
            if hasattr(module, "w2_weight"):
                module.w2_weight = module.w2_weight_packed
            state.uva_layers += 1

    state.done.append(split)
    release_device_memory_under_pressure(target_device)
    repack_release.release_after_repack(target_device)
    torch.cuda.empty_cache()
    return True


def finalize_stream_state(
    state: StreamState | None,
    target_device: torch.device,
) -> int:
    """Finalize streaming cold-expert state after the module loop."""
    if state is None or not state.done:
        return 0
    CE._STATE["hint_tokens"] = max(CE._STATE["hint_tokens"], CE._hint_tokens())
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    per = sum(
        s.master_w1[0].numel() * s.master_w1.element_size()
        + s.master_w2[0].numel() * s.master_w2.element_size()
        for s in state.done[:1]
    )
    freed = sum(s.plan.n_cold for s in state.done) * per
    if state.host_cold_scales:
        per_scale = sum(
            s.scale1[0].numel() * s.scale1.element_size()
            + s.scale2[0].numel() * s.scale2.element_size()
            for s in state.done[:1]
            if s.scale1.device.type == "cpu"
        )
        freed += sum(s.plan.n_cold for s in state.done if s.scale1.device.type == "cpu") * per_scale
    backend = (
        f"CPU-AVX2={state.cpu_layers}, UVA={state.uva_layers}"
        if state.cpu_layers
        else f"UVA={state.uva_layers}"
    )
    eff_hot_frac = (
        state.hot_frac_override
        if state.hot_frac_override is not None
        else state.settings.hot_frac
    )
    logger.info(
        "cold experts (stream, %s, host_cold_scales=%s%s): %s; %d layers; hot_frac %g; GPU bytes saved on this rank %d",
        backend,
        state.host_cold_scales,
        ", mtp=True" if state.is_mtp else "",
        state.settings.path,
        len(state.done),
        eff_hot_frac,
        freed,
    )
    # Release OS page cache for already-copied non-PLE safetensors so dead checkpoint
    # pages don't crowd out file-backed PLE tables (PLE_STORE=disk).
    if state.use_cpu and state.checkpoint_dir and os.path.isdir(state.checkpoint_dir):
        evicted = 0
        try:
            for entry in os.scandir(state.checkpoint_dir):
                if not entry.is_file() or not entry.name.endswith(".safetensors"):
                    continue
                if "ple" in entry.name.lower():
                    continue
                fd = os.open(entry.path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    evicted += 1
                finally:
                    os.close(fd)
            if evicted:
                logger.info(
                    "cold experts (stream): advised POSIX_FADV_DONTNEED on %d non-PLE safetensors shards",
                    evicted,
                )
        except Exception:  # noqa: BLE001
            pass
    return len(state.done)
