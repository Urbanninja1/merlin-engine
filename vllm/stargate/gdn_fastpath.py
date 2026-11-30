"""Phase 3A: E047 short-prefill GDN fused-recurrent fast path.

Toggle: `STARGATE_GDN_SHORT_PREFILL=1` (default 0).
Threshold: `STARGATE_GDN_SHORT_PREFILL_MAX=256` (tokens).

Only activates when `flashinfer_checkpoint_plan is None` (preserving shared
prefix checkpointing 100%) and total prefill tokens <= threshold. Routes
short prefills directly through `fused_sigmoid_gating_delta_rule_update`
in-place on FP32 `ssm_state`, skipping chunked FLA's 5-kernel `solve_tril` +
`wy_repr` + `chunk_h` + `chunk_o` launch overhead across all 48 GDN layers.
"""
from __future__ import annotations

import os
from typing import Any

import torch

from vllm.stargate import env_flag


def gdn_short_prefill_enabled() -> bool:
    return env_flag("STARGATE_GDN_SHORT_PREFILL", default=False)


def gdn_short_prefill_max_tokens() -> int:
    return int(os.environ.get("STARGATE_GDN_SHORT_PREFILL_MAX", "256"))


def maybe_run_gdn_short_prefill(
    *,
    A_log: torch.Tensor,
    a_prefill: torch.Tensor,
    b_prefill: torch.Tensor,
    dt_bias: torch.Tensor,
    query_non_spec: torch.Tensor,
    key_non_spec: torch.Tensor,
    value_non_spec: torch.Tensor,
    ssm_state: torch.Tensor,
    prefill_state_indices: torch.Tensor,
    prefill_has_initial_state: torch.Tensor,
    prefill_query_start_loc: torch.Tensor,
    checkpoint_plan: Any,
    recurrent_fn: Any,
) -> torch.Tensor | None:
    """Run E047 short-prefill fused recurrent kernel if eligible, else None."""
    if checkpoint_plan is not None or not gdn_short_prefill_enabled():
        return None
    n_tokens = int(query_non_spec.shape[1])
    if n_tokens <= 0 or n_tokens > gdn_short_prefill_max_tokens():
        return None

    # Zero cold slots in-place without GPU->CPU synchronization.
    mask = prefill_has_initial_state.view(-1, 1, 1, 1).to(ssm_state.dtype)
    ssm_state[prefill_state_indices] = ssm_state[prefill_state_indices] * mask

    out, _ = recurrent_fn(
        A_log=A_log,
        a=a_prefill,
        b=b_prefill,
        dt_bias=dt_bias,
        q=query_non_spec,
        k=key_non_spec,
        v=value_non_spec,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=prefill_query_start_loc,
        ssm_state_indices=prefill_state_indices,
        use_qk_l2norm_in_kernel=False,
    )
    return out
