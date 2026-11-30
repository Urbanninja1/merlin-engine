"""CPU unit tests for `vllm.stargate.gdn_fastpath` (Phase 3A E047)."""
from __future__ import annotations

import torch

from vllm.stargate.gdn_fastpath import maybe_run_gdn_short_prefill


def test_e047_respects_toggle_threshold_and_checkpoint_plan(monkeypatch):
    ssm = torch.ones((4, 2, 4, 4), dtype=torch.float32)
    idx = torch.tensor([1, 3], dtype=torch.long)
    has_init = torch.tensor([True, False], dtype=torch.bool)
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32)
    q = torch.randn(1, 8, 2, 4)
    k = torch.randn(1, 8, 2, 4)
    v = torch.randn(1, 8, 2, 4)
    a = torch.randn(8, 2)
    b = torch.randn(8, 2)
    A_log = torch.zeros(2)
    dt_bias = torch.zeros(2)

    calls = []

    def fake_recurrent(**kw):
        calls.append(kw)
        return torch.zeros_like(v), None

    # Disabled by default -> returns None
    monkeypatch.delenv("STARGATE_GDN_SHORT_PREFILL", raising=False)
    assert (
        maybe_run_gdn_short_prefill(
            A_log=A_log, a_prefill=a, b_prefill=b, dt_bias=dt_bias,
            query_non_spec=q, key_non_spec=k, value_non_spec=v,
            ssm_state=ssm, prefill_state_indices=idx,
            prefill_has_initial_state=has_init, prefill_query_start_loc=qsl,
            checkpoint_plan=None, recurrent_fn=fake_recurrent,
        )
        is None
    )

    # Enabled, but checkpoint_plan present -> MUST return None to preserve prefix checkpoints!
    monkeypatch.setenv("STARGATE_GDN_SHORT_PREFILL", "1")
    assert (
        maybe_run_gdn_short_prefill(
            A_log=A_log, a_prefill=a, b_prefill=b, dt_bias=dt_bias,
            query_non_spec=q, key_non_spec=k, value_non_spec=v,
            ssm_state=ssm, prefill_state_indices=idx,
            prefill_has_initial_state=has_init, prefill_query_start_loc=qsl,
            checkpoint_plan=object(), recurrent_fn=fake_recurrent,
        )
        is None
    )

    # Enabled + no checkpoint plan + n_tokens <= threshold -> runs in-place and zeroes cold slot 3 only!
    out = maybe_run_gdn_short_prefill(
        A_log=A_log, a_prefill=a, b_prefill=b, dt_bias=dt_bias,
        query_non_spec=q, key_non_spec=k, value_non_spec=v,
        ssm_state=ssm, prefill_state_indices=idx,
        prefill_has_initial_state=has_init, prefill_query_start_loc=qsl,
        checkpoint_plan=None, recurrent_fn=fake_recurrent,
    )
    assert out is not None
    assert len(calls) == 1
    assert calls[0]["inplace_final_state"] is True
    assert calls[0]["use_qk_l2norm_in_kernel"] is False
    # Slot 1 preserved (has_init=True), slot 3 zeroed (has_init=False), slots 0 & 2 untouched.
    assert torch.all(ssm[1] == 1.0)
    assert torch.all(ssm[3] == 0.0)
    assert torch.all(ssm[0] == 1.0)
    assert torch.all(ssm[2] == 1.0)
