# SPDX-License-Identifier: Apache-2.0
"""CPU + optional-CUDA unit tests for Stargate Merlin rank-1 abliteration epilogue
and Flash-Next Multi-LoRA launch/draft-head wiring."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.stargate import abliteration as abl


class _FakePunicaMeta:
    def __init__(self, no_lora: bool = False) -> None:
        self.no_lora_flag_cpu = torch.tensor([no_lora], dtype=torch.bool, device="cpu")


class _FakePunica:
    def __init__(self, indices: list[int], no_lora: bool = False, device: str = "cpu") -> None:
        self.token_lora_indices = torch.tensor(indices, dtype=torch.int64, device=device)
        self.token_mapping_meta = _FakePunicaMeta(no_lora=no_lora)


def _fake_model(pw: _FakePunica, hidden_size: int = 64) -> torch.nn.Module:
    m = torch.nn.Module()
    m.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden_size))
    leaf = torch.nn.Linear(4, 4)
    leaf.punica_wrapper = pw
    m.leaf = leaf
    return m


def test_load_abliteration_sidecar_normalizes_and_masks(tmp_path: Path) -> None:
    assert abl.load_abliteration_sidecar(str(tmp_path)) is None

    raw_vec = [3.0, 4.0] + [0.0] * 62
    (tmp_path / "abliteration.json").write_text(
        json.dumps(
            {
                "name": "unit-test",
                "strength": 1.5,
                "sites": ["embed", "ple_v", "routed"],
                "refusal_direction": raw_vec,
            }
        ),
        encoding="utf-8",
    )
    spec = abl.load_abliteration_sidecar(str(tmp_path))
    assert spec is not None
    assert spec.name == "unit-test"
    assert spec.strength == pytest.approx(1.5)
    assert spec.site_mask == (abl.SITE_EMBED | abl.SITE_PLE_V | abl.SITE_ROUTED)
    assert float(spec.direction.norm().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(spec.direction[0].item()) == pytest.approx(0.6, abs=1e-6)
    assert float(spec.direction[1].item()) == pytest.approx(0.8, abs=1e-6)


def test_abliteration_exact_equivalence_and_mixed_batch_cpu(monkeypatch) -> None:
    monkeypatch.setenv("STARGATE_ABLITERATION_EPILOGUE", "1")
    torch.manual_seed(42)
    H, K = 128, 32
    r0 = torch.randn(H, dtype=torch.float32)
    r0 = r0 / r0.norm()
    r1 = torch.randn(H, dtype=torch.float32)
    r1 = r1 / r1.norm()

    # Token 0: base (-1), Token 1: slot 0 (s=1.0, all sites), Token 2: slot 1 (s=1.5, routed only)
    pw = _FakePunica(indices=[-1, 0, 1], no_lora=False, device="cpu")
    model = _fake_model(pw, hidden_size=H)
    rt = abl.preinit_abliteration(model, SimpleNamespace(max_loras=2), torch.device("cpu"))
    assert rt is not None

    rt.set_slot(
        0,
        abl.AbliterationSpec(
            name="orca",
            direction=r0,
            strength=1.0,
            site_mask=abl.SITE_EMBED | abl.SITE_PLE_V | abl.SITE_ATTN | abl.SITE_SHARED | abl.SITE_ROUTED,
        ),
    )
    rt.set_slot(
        1,
        abl.AbliterationSpec(
            name="goon",
            direction=r1,
            strength=1.5,
            site_mask=abl.SITE_EMBED | abl.SITE_PLE_V | abl.SITE_ROUTED,
        ),
    )

    W = torch.randn(H, K, dtype=torch.bfloat16)
    x = torch.randn(3, K, dtype=torch.bfloat16)

    # Check SITE_ROUTED: slot 0 (s=1.0) and slot 1 (s=1.5) both project; base (-1) untouched
    y_routed = (x.float() @ W.float().T).to(torch.bfloat16)
    y_routed_ref = y_routed.clone()
    abl.maybe_apply_abliteration(y_routed, abl.SITE_ROUTED)
    assert torch.equal(y_routed[0], y_routed_ref[0])

    W_orca = W.float() - 1.0 * torch.outer(r0, r0 @ W.float())
    W_goon = W.float() - 1.5 * torch.outer(r1, r1 @ W.float())
    # Exact BF16 epilogue formula check (0.0 diff)
    y1_exact = (y_routed_ref[1].float() - 1.0 * torch.dot(y_routed_ref[1].float(), r0) * r0).to(torch.bfloat16)
    y2_exact = (y_routed_ref[2].float() - 1.5 * torch.dot(y_routed_ref[2].float(), r1) * r1).to(torch.bfloat16)
    assert torch.equal(y_routed[1], y1_exact)
    assert torch.equal(y_routed[2], y2_exact)
    # Equivalence to explicit weight-space projection within 1 BF16 ULP (~0.8% relative)
    y1_exp = (x[1].float() @ W_orca.T).to(torch.bfloat16)
    y2_exp = (x[2].float() @ W_goon.T).to(torch.bfloat16)
    assert torch.allclose(y_routed[1].float(), y1_exp.float(), atol=0.08, rtol=0.015)
    assert torch.allclose(y_routed[2].float(), y2_exp.float(), atol=0.08, rtol=0.015)

    # Check SITE_ATTN: slot 0 projects, slot 1 MUST NOT project (site not in mask!)
    y_attn = (x.float() @ W.float().T).to(torch.bfloat16)
    y_attn_orig = y_attn.clone()
    abl.maybe_apply_abliteration(y_attn, abl.SITE_ATTN)
    assert torch.equal(y_attn[0], y_attn_orig[0])
    assert not torch.equal(y_attn[1], y_attn_orig[1])
    assert torch.equal(y_attn[2], y_attn_orig[2])

    # Check no_lora_flag_cpu == True: zero modification on any row
    pw.token_mapping_meta.no_lora_flag_cpu[0] = True
    y_nolora = y_attn_orig.clone()
    abl.maybe_apply_abliteration(y_nolora, abl.SITE_ROUTED)
    assert torch.equal(y_nolora, y_attn_orig)

    # Check slot reset
    pw.token_mapping_meta.no_lora_flag_cpu[0] = False
    abl.reset_abliteration_slot(0)
    y_reset = y_attn_orig.clone()
    abl.maybe_apply_abliteration(y_reset, abl.SITE_ATTN)
    assert torch.equal(y_reset, y_attn_orig)


def test_draft_head_guards_allow_non_lm_head_lora() -> None:
    from vllm.merlin import four_card_draft_head
    from vllm.config.compilation import CUDAGraphMode

    # Minimal mock vllm_config where LoRA excludes lm_head vs includes lm_head
    def _mk_cfg(target_modules):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=2,
                pipeline_parallel_size=2,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                enable_dbo=False,
            ),
            speculative_config=SimpleNamespace(
                method="mtp",
                rejection_sample_method="standard",
                uses_dynamic_speculative_decoding=lambda: False,
                use_local_argmax_reduction=False,
                draft_lm_head_quant=None,
                draft_lm_head_quantization=None,
                num_speculative_tokens=3,
            ),
            model_config=SimpleNamespace(
                head_dtype=torch.bfloat16,
                dtype=torch.bfloat16,
                get_vocab_size=lambda: 248320,
            ),
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
                cudagraph_capture_sizes=[1, 2, 4, 8, 12, 16, 24, 32],
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=8),
            lora_config=SimpleNamespace(target_modules=target_modules),
        )

    # With target_modules=None (default all, includes lm_head) -> must still refuse
    with pytest.raises(ValueError, match="no LoRA head adapters"):
        four_card_draft_head.check_config(_mk_cfg(None))
    with pytest.raises(ValueError, match="no LoRA head adapters"):
        four_card_draft_head.check_config(_mk_cfg(["o_proj", "lm_head"]))
    # With dense-only target_modules (no lm_head) -> must NOT refuse for LoRA head adapters
    try:
        four_card_draft_head.check_config(_mk_cfg(["o_proj", "out_proj"]))
    except ValueError as e:
        assert "no LoRA head adapters" not in str(e)
