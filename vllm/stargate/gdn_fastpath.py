"""Phase 3A: E047 short-prefill GDN fused-recurrent Triton fast path.

Toggle: `STARGATE_GDN_SHORT_PREFILL=1` (default 0).
Threshold: `STARGATE_GDN_SHORT_PREFILL_MAX=256` (tokens).

Only activates when `flashinfer_checkpoint_plan is None` (preserving shared
prefix checkpointing 100%) and total prefill tokens <= threshold. Loads the
initial FP32 state once (or zero-inits in registers when cold), runs the exact
FP32 GDN recurrence in registers across all T tokens of each short prefill
sequence, and writes the final FP32 state back to `ssm_state` ONCE.
"""
from __future__ import annotations

import os
from typing import Any

import torch
import triton
import triton.language as tl

from vllm.stargate import env_flag


def gdn_short_prefill_enabled() -> bool:
    return env_flag("STARGATE_GDN_SHORT_PREFILL", default=False)


def gdn_short_prefill_max_tokens() -> int:
    return int(os.environ.get("STARGATE_GDN_SHORT_PREFILL_MAX", "256"))


@triton.jit
def _stargate_gdn_short_prefill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    o_ptr,
    h_ptr,
    cu_seqlens_ptr,
    state_indices_ptr,
    has_init_ptr,
    scale,
    stride_h_slot: tl.int64,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    seq_len = eos - bos
    if seq_len <= 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
    if state_idx <= 0:
        zero = tl.zeros([BV], dtype=tl.float32).to(o_ptr.dtype.element_ty)
        p_o = o_ptr + (bos * HV + i_hv) * V + o_v
        for _ in range(0, seq_len):
            tl.store(p_o, zero, mask=mask_v)
            p_o += HV * V
        return

    has_init = tl.load(has_init_ptr + i_n)
    p_h = h_ptr + state_idx * stride_h_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    if has_init:
        b_h = tl.load(p_h, mask=mask_h, other=0.0).to(tl.float32)
    else:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)

    p_q = q_ptr + (bos * H + i_h) * K + o_k
    p_k = k_ptr + (bos * H + i_h) * K + o_k
    p_v = v_ptr + (bos * HV + i_hv) * V + o_v
    p_g = g_ptr + bos * HV + i_hv
    p_beta = beta_ptr + bos * HV + i_hv
    p_o = o_ptr + (bos * HV + i_hv) * V + o_v

    for _ in range(0, seq_len):
        b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32) * scale
        b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
        b_g = tl.load(p_g).to(tl.float32)
        b_beta = tl.load(p_beta).to(tl.float32)

        b_h = b_h * tl.exp(b_g)
        b_v = (b_v - tl.sum(b_h * b_k[None, :], axis=1)) * b_beta
        b_h = b_h + b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], axis=1)
        tl.store(p_o, b_o.to(o_ptr.dtype.element_ty), mask=mask_v)

        p_q += H * K
        p_k += H * K
        p_v += HV * V
        p_g += HV
        p_beta += HV
        p_o += HV * V

    # Store final state ONCE per sequence (no per-token HBM traffic!).
    tl.store(p_h, b_h.to(h_ptr.dtype.element_ty), mask=mask_h)


def run_gdn_short_prefill_triton(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    prefill_state_indices: torch.Tensor,
    prefill_has_initial_state: torch.Tensor,
    prefill_query_start_loc: torch.Tensor,
) -> torch.Tensor:
    """In-place FP32 fused-recurrent GDN kernel for short prefills."""
    # q, k: [1, T, H, K]; v: [1, T, HV, V]; g, beta: [1, T, HV]
    _, _, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    N = int(prefill_query_start_loc.shape[0]) - 1
    scale = K**-0.5

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    g_c = g.contiguous()
    b_c = beta.contiguous()
    o = torch.empty_like(v_c)

    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    NV = triton.cdiv(V, BV)

    grid = (NV, N * HV)
    _stargate_gdn_short_prefill_kernel[grid](
        q_ptr=q_c,
        k_ptr=k_c,
        v_ptr=v_c,
        g_ptr=g_c,
        beta_ptr=b_c,
        o_ptr=o,
        h_ptr=ssm_state,
        cu_seqlens_ptr=prefill_query_start_loc,
        state_indices_ptr=prefill_state_indices,
        has_init_ptr=prefill_has_initial_state,
        scale=scale,
        stride_h_slot=ssm_state.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        num_warps=4,
        num_stages=2,
    )
    return o


def maybe_run_gdn_short_prefill(
    *,
    query_non_spec: torch.Tensor,
    key_non_spec: torch.Tensor,
    value_non_spec: torch.Tensor,
    g_non_spec: torch.Tensor,
    beta_non_spec: torch.Tensor,
    ssm_state: torch.Tensor,
    prefill_state_indices: torch.Tensor,
    prefill_has_initial_state: torch.Tensor,
    prefill_query_start_loc: torch.Tensor,
    checkpoint_plan: Any,
) -> torch.Tensor | None:
    """Run E047 short-prefill fused recurrent Triton kernel if eligible, else None."""
    if checkpoint_plan is not None or not gdn_short_prefill_enabled():
        return None
    if not query_non_spec.is_cuda:
        return None
    n_tokens = int(query_non_spec.shape[1])
    if n_tokens <= 0 or n_tokens > gdn_short_prefill_max_tokens():
        return None
    return run_gdn_short_prefill_triton(
        q=query_non_spec,
        k=key_non_spec,
        v=value_non_spec,
        g=g_non_spec,
        beta=beta_non_spec,
        ssm_state=ssm_state,
        prefill_state_indices=prefill_state_indices,
        prefill_has_initial_state=prefill_has_initial_state,
        prefill_query_start_loc=prefill_query_start_loc,
    )
