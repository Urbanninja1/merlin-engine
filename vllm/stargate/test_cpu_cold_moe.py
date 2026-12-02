# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Stage 1 (`cold_stream`) and Stage 2 (`cpu_cold_moe`)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from vllm.stargate import cold_stream, cpu_cold_moe


def _write_dummy_profile(tmp_path: Path, num_layers: int = 4, num_experts: int = 8) -> Path:
    prof = {
        "format": "merlin-cold-experts/1",
        "num_layers": num_layers,
        "num_experts": num_experts,
        "top_k": 2,
        "checkpoint": {"name": "unit-test", "config_sha256": None},
        "default": {"layers": [0, 2], "hot_frac": 0.5},
        "ranking": {str(i): list(range(num_experts)) for i in range(num_layers)},
    }
    p = tmp_path / "profile.json"
    p.write_text(json.dumps(prof), encoding="utf-8")
    return p


def _dequant_nfirst_uint4b8(w_packed: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    """Exact W4A16 reference dequant for N-first [E, N_out, K/8] int32 + [E, N_out, K/128] bf16."""
    E, N_out, kp = w_packed.shape
    K = kp * 8
    u8 = w_packed.contiguous().view(torch.uint8).reshape(E, N_out, K // 2)
    lo = (u8 & 0x0F).to(torch.int16) - 8
    hi = ((u8 >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(E, N_out, K).to(torch.float32)
    s = scales_bf16.to(torch.float32).repeat_interleave(128, dim=-1)
    return q * s


def _reference_cold_moe(
    hidden_states: torch.Tensor,
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    s13_bf16: torch.Tensor,
    s2_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    cold_map: torch.Tensor,
    *,
    mul_topk_weights_in_gemm2: bool = True,
    apply_router_weight_on_input: bool = False,
) -> torch.Tensor:
    M, K = hidden_states.shape
    topk = topk_ids.shape[1]
    N = w13_packed.shape[1] // 2
    W13 = _dequant_nfirst_uint4b8(w13_packed, s13_bf16)  # [E, 2N, K]
    W2 = _dequant_nfirst_uint4b8(w2_packed, s2_bf16)     # [E, K, N]
    x_f32 = hidden_states.to(torch.bfloat16).to(torch.float32)

    out = torch.zeros((M * topk, K), dtype=torch.bfloat16)
    for t in range(M):
        for k in range(topk):
            g = int(topk_ids[t, k].item())
            if g < 0 or g >= cold_map.numel():
                continue
            le = int(cold_map[g].item())
            if le < 0:
                continue
            xt = x_f32[t]
            w = float(topk_weights[t, k].item())
            if apply_router_weight_on_input:
                xt = xt * w
            g_up = torch.matmul(W13[le], xt)  # [2N]
            g_up_bf16 = g_up.to(torch.bfloat16).to(torch.float32)
            gate, up = g_up_bf16[:N], g_up_bf16[N:]
            mid = (F.silu(gate) * up).to(torch.bfloat16).to(torch.float32)
            y = torch.matmul(W2[le], mid)
            if mul_topk_weights_in_gemm2 and not apply_router_weight_on_input:
                y = y * w
            out[t * topk + k] = y.to(torch.bfloat16)
    return out


# -------------------------------------------------------------------- Stage 1 tests
def test_cold_stream_gating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prof = _write_dummy_profile(tmp_path)
    cold_stream.clear_cache()

    # Off by default even when MERLIN_COLD_EXPERTS is set
    env_off = {"MERLIN_COLD_EXPERTS": str(prof)}
    assert cold_stream.cold_stream_weight_device("model.layers.0.mlp.experts", env_off) == (None, None)

    # On: targeted backbone layers allocate on CPU; non-targeted and MTP stay default (None)
    env_on = {
        "MERLIN_COLD_EXPERTS": str(prof),
        "STARGATE_COLD_EXPERTS_STREAM_LOAD": "1",
    }
    assert cold_stream.cold_stream_weight_device("model.language_model.layers.0.mlp.experts", env_on) == (
        torch.device("cpu"),
        0,
    )
    assert cold_stream.cold_stream_weight_device("model.language_model.layers.1.mlp.experts", env_on) == (
        None,
        None,
    )
    assert cold_stream.cold_stream_weight_device("model.language_model.layers.2.mlp.experts", env_on) == (
        torch.device("cpu"),
        2,
    )
    # MTP draft layers must NEVER be offloaded
    assert cold_stream.cold_stream_weight_device("mtp.layers.0.mlp.experts", env_on) == (None, None)
    assert cold_stream.cold_stream_weight_device("mtp.layers.48.mlp.experts", env_on) == (None, None)
    cold_stream.clear_cache()


# -------------------------------------------------------------------- Stage 2 tests
def test_zen3_pack_unpack_roundtrip_bit_exact() -> None:
    torch.manual_seed(42)
    E, K, N = 6, 256, 128
    w13 = torch.randint(-2**31, 2**31 - 1, (E, 2 * N, K // 8), dtype=torch.int32)
    w2 = torch.randint(-2**31, 2**31 - 1, (E, K, N // 8), dtype=torch.int32)
    s13 = (torch.randn(E, 2 * N, K // 128) * 0.02).to(torch.bfloat16)
    s2 = (torch.randn(E, K, N // 128) * 0.02).to(torch.bfloat16)

    layer = cpu_cold_moe.create_layer(0, w13, w2, s13, s2)
    try:
        # Check zero-copy Marlin shape views match exact Marlin tensor geometry
        v13 = layer.w13_marlin_shape_view()
        v2 = layer.w2_marlin_shape_view()
        assert v13.shape == (E, K // 16, 2 * N * 2)
        assert v2.shape == (E, N // 16, K * 2)
        assert v13.is_contiguous() and v2.is_contiguous()
        assert v13.data_ptr() == layer.w13_zen3.data_ptr()
        assert v2.data_ptr() == layer.w2_zen3.data_ptr()

        # Round-trip unpack must match original N-first int32 bit-for-bit
        ids = torch.tensor([5, 0, 3, 2], dtype=torch.int64)
        u13, u2 = layer.unpack_experts_to_nfirst(ids)
        assert torch.equal(u13, w13[ids])
        assert torch.equal(u2, w2[ids])
    finally:
        layer.close()


@pytest.mark.parametrize("M", [1, 2, 4, 7, 16, 32])
@pytest.mark.parametrize(
    "mul_g2,mul_in",
    [(True, False), (False, False), (False, True)],
)
def test_zen3_w4a16_exact_numerical_parity(M: int, mul_g2: bool, mul_in: bool) -> None:
    torch.manual_seed(100 + M)
    E, K, N, topk = 8, 256, 128, 4
    w13 = torch.randint(-2**31, 2**31 - 1, (E, 2 * N, K // 8), dtype=torch.int32)
    w2 = torch.randint(-2**31, 2**31 - 1, (E, K, N // 8), dtype=torch.int32)
    s13 = (torch.randn(E, 2 * N, K // 128) * 0.02).to(torch.bfloat16)
    s2 = (torch.randn(E, K, N // 128) * 0.02).to(torch.bfloat16)

    hs = (torch.randn(M, K) * 0.5).to(torch.bfloat16)
    topk_ids = torch.randint(0, 16, (M, topk), dtype=torch.int64)
    topk_weights = torch.softmax(torch.randn(M, topk), dim=-1).to(torch.float32)
    # Mix of unmapped (-1) and mapped local experts (0..E-1)
    cold_map = torch.tensor(
        [-1, 0, -1, 1, 2, -1, 3, 4, -1, 5, -1, 6, 7, -1, -1, -1],
        dtype=torch.int32,
    )

    layer = cpu_cold_moe.create_layer(0, w13, w2, s13, s2)
    try:
        got = layer.forward_cpu_direct(
            hs,
            topk_ids,
            topk_weights,
            cold_map,
            mul_topk_weights_in_gemm2=mul_g2,
            apply_router_weight_on_input=mul_in,
        )
        ref = _reference_cold_moe(
            hs,
            w13,
            w2,
            s13,
            s2,
            topk_ids,
            topk_weights,
            cold_map,
            mul_topk_weights_in_gemm2=mul_g2,
            apply_router_weight_on_input=mul_in,
        )
        diff = (got.float() - ref.float()).abs()
        max_abs = float(diff.max().item())
        # BF16 has 7 mantissa bits (~0.78% relative ULP); exact FP32 accumulation should
        # match reference within ~1-2 BF16 ULPs across all elements.
        ref_rms = float(ref.float().pow(2).mean().sqrt().item()) + 1e-8
        rel_err = float(diff.pow(2).mean().sqrt().item()) / ref_rms
        assert max_abs < 2e-2, f"M={M} max_abs={max_abs}"
        assert rel_err < 1e-3, f"M={M} rel_err={rel_err}"
    finally:
        layer.close()


def test_zen3_flash_next_exact_shape_and_empty_cold() -> None:
    """Test exact Qwen3.8-Flash-Next dimensions (K=2560, N=640, topk=10)."""
    torch.manual_seed(7)
    E, K, N, topk = 8, 2560, 640, 10
    w13 = torch.randint(-2**31, 2**31 - 1, (E, 2 * N, K // 8), dtype=torch.int32)
    w2 = torch.randint(-2**31, 2**31 - 1, (E, K, N // 8), dtype=torch.int32)
    s13 = (torch.randn(E, 2 * N, K // 128) * 0.008).to(torch.bfloat16)
    s2 = (torch.randn(E, K, N // 128) * 0.008).to(torch.bfloat16)

    layer = cpu_cold_moe.create_layer(0, w13, w2, s13, s2)
    try:
        # 1. Empty cold set (all -1) must return exact zeros without error
        hs = (torch.randn(4, K) * 0.5).to(torch.bfloat16)
        topk_ids = torch.zeros((4, topk), dtype=torch.int64)
        topk_weights = torch.full((4, topk), 0.1, dtype=torch.float32)
        cold_map_empty = torch.full((512,), -1, dtype=torch.int32)
        out_empty = layer.forward_cpu_direct(hs, topk_ids, topk_weights, cold_map_empty)
        assert torch.count_nonzero(out_empty) == 0

        # 2. Mixed cold set on exact Flash-Next geometry (M=8, topk=10)
        M = 8
        hs = (torch.randn(M, K) * 0.5).to(torch.bfloat16)
        topk_ids = torch.randint(0, 32, (M, topk), dtype=torch.int64)
        topk_weights = torch.softmax(torch.randn(M, topk), dim=-1).to(torch.float32)
        cold_map = torch.full((512,), -1, dtype=torch.int32)
        for i in range(E):
            cold_map[i * 3] = i

        got = layer.forward_cpu_direct(hs, topk_ids, topk_weights, cold_map)
        ref = _reference_cold_moe(hs, w13, w2, s13, s2, topk_ids, topk_weights, cold_map)
        cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        max_abs = float((got.float() - ref.float()).abs().max().item())
        assert cos > 0.99999, f"cosine={cos}"
        assert max_abs < 2e-2, f"max_abs={max_abs}"
    finally:
        layer.close()


def test_stage3_partition_waterfilling() -> None:
    """Verify Stage-3 roofline water-filling puts heavy hitters on GPU and light hitters on CPU."""
    active = [(120, 10, 0), (80, 11, 1), (40, 12, 2), (10, 13, 3), (4, 14, 4), (2, 15, 5)]
    gpu_only, cpu_empty = cpu_cold_moe._partition_cold_experts(
        active, hybrid_cpu=False, max_cpu_pairs=1000, t_pcie_ms=0.28, t_cpu_pair_ms=0.011
    )
    assert gpu_only == active and cpu_empty == []

    gpu_h, cpu_h = cpu_cold_moe._partition_cold_experts(
        active, hybrid_cpu=True, max_cpu_pairs=1000, t_pcie_ms=0.28, t_cpu_pair_ms=0.011
    )
    assert len(gpu_h) + len(cpu_h) == len(active)
    assert len(gpu_h) > 0 and len(cpu_h) > 0
    # Heaviest hitters stay on GPU; lightest move to CPU
    assert min(x[0] for x in gpu_h) >= max(x[0] for x in cpu_h)


def test_stage3_gather_experts_to_pinned() -> None:
    """Verify C++ gather_experts_to_pinned copies exact bytes from hugepage Zen-3 bank."""
    torch.manual_seed(11)
    E, K, N = 6, 512, 256
    w13 = torch.randint(-2**31, 2**31 - 1, (E, 2 * N, K // 8), dtype=torch.int32)
    w2 = torch.randint(-2**31, 2**31 - 1, (E, K, N // 8), dtype=torch.int32)
    s13 = torch.ones((E, 2 * N, K // 128), dtype=torch.bfloat16)
    s2 = torch.ones((E, K, N // 128), dtype=torch.bfloat16)
    layer = cpu_cold_moe.create_layer(0, w13, w2, s13, s2)
    try:
        lids = [5, 1, 3]
        dst13 = torch.empty((len(lids), (2 * N) // 8, K // 128, 32, 16), dtype=torch.uint8)
        dst2 = torch.empty((len(lids), K // 8, N // 128, 32, 16), dtype=torch.uint8)
        cpu_cold_moe._get_cpu_ops().gather_experts_to_pinned(layer.handle, lids, dst13, dst2)
        assert torch.equal(dst13, layer.w13_zen3[lids])
        assert torch.equal(dst2, layer.w2_zen3[lids])
    finally:
        layer.close()


def test_host_cold_scales_flag() -> None:
    """STARGATE_HOST_COLD_SCALES is off by default and parses cleanly."""
    assert cold_stream.host_cold_scales_enabled({}) is False
    assert cold_stream.host_cold_scales_enabled({"STARGATE_HOST_COLD_SCALES": "0"}) is False
    assert cold_stream.host_cold_scales_enabled({"STARGATE_HOST_COLD_SCALES": "false"}) is False
    assert cold_stream.host_cold_scales_enabled({"STARGATE_HOST_COLD_SCALES": "1"}) is True
    assert cold_stream.host_cold_scales_enabled({"STARGATE_HOST_COLD_SCALES": "true"}) is True


def test_adaptive_copy_hot_weights_with_cpu_scales(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify adaptive hot swap copies both unpacked weights and CPU-master scales."""
    from types import SimpleNamespace
    from vllm.merlin import moe_repack_chunk

    torch.manual_seed(23)
    E, K, N = 6, 256, 128
    w13 = torch.randint(-2**31, 2**31 - 1, (E, 2 * N, K // 8), dtype=torch.int32)
    w2 = torch.randint(-2**31, 2**31 - 1, (E, K, N // 8), dtype=torch.int32)
    s13 = (torch.randn(E, 2 * N, K // 128) * 0.02).to(torch.bfloat16)
    s2 = (torch.randn(E, K, N // 128) * 0.02).to(torch.bfloat16)

    # Use identity repack stub so this unit test runs purely on CPU without a GPU.
    monkeypatch.setattr(moe_repack_chunk, "chunk_bytes", lambda: 64 << 20)
    monkeypatch.setattr(moe_repack_chunk, "repack_qweight", lambda t, **_kw: t.clone())

    layer = cpu_cold_moe.create_layer(0, w13, w2, s13, s2)
    try:
        # Pretend experts 0, 1 are initially hot; experts 2..5 are cold.
        hot_w1 = w13[:2].clone()
        hot_w2 = w2[:2].clone()
        hot_s1 = s13[:2].clone()
        hot_s2 = s2[:2].clone()
        split = SimpleNamespace(
            cpu_layer=layer,
            scale1=s13,  # CPU master scales
            scale2=s2,
            hot_w1=hot_w1,
            hot_w2=hot_w2,
            hot_s1=hot_s1,
            hot_s2=hot_s2,
        )
        # Swap victim slot 1 -> cold expert 4; slot 0 stays unchanged (swap=False).
        cand_l = torch.tensor([3, 4], dtype=torch.long)
        vic_r = torch.tensor([0, 1], dtype=torch.long)
        swap = torch.tensor([False, True], dtype=torch.bool)
        cpu_cold_moe.adaptive_copy_hot_weights(split, cand_l, vic_r, swap)

        assert torch.equal(split.hot_w1[0], w13[0])
        assert torch.equal(split.hot_w1[1], w13[4])
        assert torch.equal(split.hot_w2[0], w2[0])
        assert torch.equal(split.hot_w2[1], w2[4])
        assert torch.equal(split.hot_s1[0], s13[0])
        assert torch.equal(split.hot_s1[1], s13[4])
        assert torch.equal(split.hot_s2[0], s2[0])
        assert torch.equal(split.hot_s2[1], s2[4])
    finally:
        layer.close()


def test_mtp_cold_stream_gating(tmp_path: Path) -> None:
    """Opt-in STARGATE_MTP_COLD_EXPERTS=1 routes MTP layer 48 to CPU with custom hot_frac."""
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "format": "merlin-cold-experts/1",
                "num_layers": 2,
                "num_experts": 16,
                "ranking": {"0": list(range(16)), "1": list(range(16))},
            }
        )
    )
    cold_stream.clear_cache()

    base_env = {
        "STARGATE_COLD_EXPERTS_STREAM_LOAD": "1",
        "STARGATE_CPU_COLD_EXPERTS": "1",
        "MERLIN_COLD_EXPERTS": str(profile_path),
        "MERLIN_COLD_EXPERTS_LAYERS": "0,1",
        "MERLIN_COLD_EXPERTS_HOT_FRAC": "0.11",
    }
    assert cold_stream.cold_stream_weight_device("mtp.layers.48.mlp.experts", base_env) == (
        None,
        None,
    )

    class _FakeQwen4ExpMTP(torch.nn.Module):
        pass

    assert cold_stream.prepare_stream_state(_FakeQwen4ExpMTP(), environ=base_env) is None

    mtp_env = {**base_env, "STARGATE_MTP_COLD_EXPERTS": "1", "STARGATE_MTP_HOT_FRAC": "0.25"}
    assert cold_stream.cold_stream_weight_device("mtp.layers.48.mlp.experts", mtp_env) == (
        torch.device("cpu"),
        48,
    )
    st = cold_stream.prepare_stream_state(_FakeQwen4ExpMTP(), environ=mtp_env)
    assert st is not None
    assert st.is_mtp is True
    assert st.hot_frac_override == pytest.approx(0.25)
    assert st.use_cpu is True
    cold_stream.clear_cache()


def test_target_lm_head_quant_mode_and_head4r_register(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify STARGATE_TARGET_LM_HEAD_INT4 parsing and live BF16 head4r weight registration."""
    from vllm.stargate import head4r

    monkeypatch.delenv("STARGATE_TARGET_LM_HEAD_INT4", raising=False)
    assert head4r.target_lm_head_quant_mode() is None
    monkeypatch.setenv("STARGATE_TARGET_LM_HEAD_INT4", "1")
    assert head4r.target_lm_head_quant_mode() == "int4"
    monkeypatch.setenv("STARGATE_TARGET_LM_HEAD_INT4", "int8")
    assert head4r.target_lm_head_quant_mode() == "int8"

    st = head4r._Head4RState()
    w = torch.randn(192, 64, dtype=torch.bfloat16)
    ok = st.register_weight(w, device=torch.device("cpu"), org_vocab_size=150)
    assert ok is True
    assert st.loaded is True
    assert st.vocab_size == 150
    assert st.h_start == 0 and st.h_end == 64
    assert st.weight_cpu_pinned is not None
    assert tuple(st.weight_cpu_pinned.shape) == (150, 64)
    assert torch.equal(st.weight_cpu_pinned, w[:150])


def test_adaptive_step_prefill_warm_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify adaptive_step skips mid-prefill swaps and triggers 1-shot warm burst on decode."""
    from types import SimpleNamespace
    from vllm.merlin import cold_experts as CE
    from vllm.merlin import moe_repack_chunk

    torch.manual_seed(31)
    E, K, N = 6, 256, 128
    w13 = torch.randint(-2**31, 2**31 - 1, (E, 2 * N, K // 8), dtype=torch.int32)
    w2 = torch.randint(-2**31, 2**31 - 1, (E, K, N // 8), dtype=torch.int32)
    s13 = (torch.randn(E, 2 * N, K // 128) * 0.02).to(torch.bfloat16)
    s2 = (torch.randn(E, K, N // 128) * 0.02).to(torch.bfloat16)

    monkeypatch.setattr(moe_repack_chunk, "chunk_bytes", lambda: 64 << 20)
    monkeypatch.setattr(moe_repack_chunk, "repack_qweight", lambda t, **_kw: t.clone())

    layer = cpu_cold_moe.create_layer(0, w13, w2, s13, s2)
    old_reg = dict(CE._REG)
    old_adapt = dict(CE._ADAPTIVE)
    try:
        CE._REG.clear()
        CE._ADAPTIVE.update(
            {"steps": 0, "settings": CE.AdaptiveSettings(period=8, swaps=2, window=64, margin=2.0, mmax=32), "atexit": True, "epoch": 0, "prefill_warm_pending": False}
        )
        split = SimpleNamespace(
            name="layer0",
            layer=0,
            plan=SimpleNamespace(n_local=E, n_hot=2),
            cpu_layer=layer,
            scale1=s13,
            scale2=s2,
            hot_w1=w13[:2].clone(),
            hot_w2=w2[:2].clone(),
            hot_s1=s13[:2].clone(),
            hot_s2=s2[:2].clone(),
            hot_map=torch.tensor([0, 1, -1, -1, -1, -1], dtype=torch.int32),
            cold_map=torch.tensor([-1, -1, 2, 3, 4, 5], dtype=torch.int32),
            row_global=torch.tensor([0, 1], dtype=torch.long),
            row_local=torch.tensor([0, 1], dtype=torch.long),
            counts=torch.tensor([0.0, 0.0, 10.0, 8.0, 1.0, 0.0], dtype=torch.float32),
            moved=None,
        )
        CE._REG[12345] = split

        # During prefill: must NOT swap yet.
        CE.mark_prefill_warm_pending()
        CE.adaptive_step(is_prefill=True)
        assert CE._ADAPTIVE["prefill_warm_pending"] is True
        assert CE._ADAPTIVE["steps"] == 0
        assert split.row_global.tolist() == [0, 1]

        # First decode step: fires 1-shot warm burst immediately (swaps 2,3 into slots 0,1).
        CE.adaptive_step(is_prefill=False)
        assert CE._ADAPTIVE["prefill_warm_pending"] is False
        assert CE._ADAPTIVE["steps"] == 1
        assert set(split.row_global.tolist()) == {2, 3}
        assert split.hot_map[2].item() >= 0 and split.hot_map[3].item() >= 0
        assert split.cold_map[0].item() == 0 and split.cold_map[1].item() == 1
    finally:
        CE._REG.clear()
        CE._REG.update(old_reg)
        CE._ADAPTIVE.clear()
        CE._ADAPTIVE.update(old_adapt)
        layer.close()
