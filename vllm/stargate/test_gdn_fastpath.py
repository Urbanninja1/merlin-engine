"""Unit tests for `vllm.stargate.gdn_fastpath` (Phase 3A E047)."""
from __future__ import annotations

import torch

from vllm.stargate.gdn_fastpath import maybe_run_gdn_short_prefill


def test_e047_respects_toggle_and_checkpoint_plan(monkeypatch):
    ssm = torch.ones((4, 2, 4, 4), dtype=torch.float32)
    idx = torch.tensor([1, 3], dtype=torch.long)
    has_init = torch.tensor([True, False], dtype=torch.bool)
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32)
    q = torch.randn(1, 8, 2, 4)
    k = torch.randn(1, 8, 2, 4)
    v = torch.randn(1, 8, 2, 4)
    g = -torch.rand(1, 8, 2)
    beta = torch.sigmoid(torch.randn(1, 8, 2))

    monkeypatch.delenv("STARGATE_GDN_SHORT_PREFILL", raising=False)
    assert (
        maybe_run_gdn_short_prefill(
            query_non_spec=q, key_non_spec=k, value_non_spec=v,
            g_non_spec=g, beta_non_spec=beta,
            ssm_state=ssm, prefill_state_indices=idx,
            prefill_has_initial_state=has_init, prefill_query_start_loc=qsl,
            checkpoint_plan=None,
        )
        is None
    )

    monkeypatch.setenv("STARGATE_GDN_SHORT_PREFILL", "1")
    # Checkpoint plan present -> always None
    assert (
        maybe_run_gdn_short_prefill(
            query_non_spec=q, key_non_spec=k, value_non_spec=v,
            g_non_spec=g, beta_non_spec=beta,
            ssm_state=ssm, prefill_state_indices=idx,
            prefill_has_initial_state=has_init, prefill_query_start_loc=qsl,
            checkpoint_plan=object(),
        )
        is None
    )
    # Non-CUDA tensor -> None
    assert (
        maybe_run_gdn_short_prefill(
            query_non_spec=q, key_non_spec=k, value_non_spec=v,
            g_non_spec=g, beta_non_spec=beta,
            ssm_state=ssm, prefill_state_indices=idx,
            prefill_has_initial_state=has_init, prefill_query_start_loc=qsl,
            checkpoint_plan=None,
        )
        is None
    )
