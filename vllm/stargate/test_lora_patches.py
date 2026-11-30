# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Phase 1 Stargate Merlin Multi-LoRA patches.

Verifies bit-for-bit numerical and structural parity without touching any GPU.
Run with Merlin's venv Python:
  PYTHONPATH=external/merlin-engine /opt/stargate/engines/merlin/3.0.2.2-c56eeed392/venv/bin/python -m pytest external/merlin-engine/vllm/stargate/test_lora_patches.py -q
"""

from __future__ import annotations

import types
import numpy as np
import pytest
import torch

from vllm.config.lora import LoRAConfig
from vllm.lora.layers import LoRAMapping
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
from vllm.lora.utils import get_supported_lora_modules
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.stargate.lora_patches import (
    apply_in_proj_ba_splitk_with_lora,
    expand_packed_lora_groups,
    expand_prompt_lora_mapping,
    prepare_lora_kernel_meta_cpu,
    unwrap_lora_base_layer,
    update_punica_gpu_metadata_zero_sync,
)
from vllm.v1.worker.gpu.lora_utils import LoraState
from vllm.lora.request import LoRARequest


def test_max_lora_rank_96_accepted():
    cfg = LoRAConfig(max_loras=2, max_lora_rank=96, max_cpu_loras=8)
    assert cfg.max_lora_rank == 96
    assert cfg.max_loras == 2
    assert cfg.max_cpu_loras == 8


def test_expand_prompt_lora_mapping_speculative_verify():
    state = LoraState(max_num_reqs=8)
    lr1 = LoRARequest("decider", 1, "/tmp/a")
    lr2 = LoRARequest("super", 2, "/tmp/b")
    state.add_request("r0", 0, lr1)
    state.add_request("r1", 1, None)
    state.add_request("r2", 2, lr2)

    idx_mapping = np.array([0, 1, 2], dtype=np.int32)
    # r0: prefill 128 tok (1 logit), r1: spec verify K=4 (5 logits), r2: spec verify K=4 (5 logits)
    num_sched = np.array([128, 5, 5], dtype=np.int32)
    cu_logits = np.array([0, 1, 6, 11], dtype=np.int32)

    prompt_map, tok_map, active = state.make_lora_inputs(
        ["r0", "r1", "r2"], idx_mapping, num_sched, cu_logits
    )
    assert prompt_map == (1, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2)
    assert len(tok_map) == 138
    assert tok_map[:128] == (1,) * 128
    assert tok_map[128:133] == (0,) * 5
    assert tok_map[133:138] == (2,) * 5
    assert active == {lr1, lr2}

    # Backward-compatible 3-arg call still returns 1 entry per req.
    p3, _, _ = state.make_lora_inputs(["r0", "r1", "r2"], idx_mapping, num_sched)
    assert p3 == (1, 0, 2)


def test_expand_packed_lora_groups_all_qwen35_in_proj_qkvz_cases():
    # Qwen3.8-27B in_proj_qkvz output_sizes = [key_dim, key_dim, value_dim, value_dim]
    output_sizes = [2048, 2048, 6144, 6144]
    rank = 16
    a_qkv = torch.randn(rank, 5120)
    b_qkv = torch.randn(10240, rank)
    a_z = torch.randn(rank, 5120)
    b_z = torch.randn(6144, rank)

    # Case 1: both adapted
    ea, eb = expand_packed_lora_groups(output_sizes, [a_qkv, a_z], [b_qkv, b_z])
    assert len(ea) == 4 and len(eb) == 4
    assert ea[0] is a_qkv and ea[1] is a_qkv and ea[2] is a_qkv and ea[3] is a_z
    assert torch.equal(torch.cat(eb[:3], dim=0), b_qkv)
    assert torch.equal(eb[3], b_z)

    # Case 2: only in_proj_qkv adapted
    ea, eb = expand_packed_lora_groups(output_sizes, [a_qkv, None], [b_qkv, None])
    assert ea[3] is None and eb[3] is None
    assert torch.equal(torch.cat(eb[:3], dim=0), b_qkv)

    # Case 3: ONLY in_proj_z adapted (leading None! Crashed in stock vLLM!)
    ea, eb = expand_packed_lora_groups(output_sizes, [None, a_z], [None, b_z])
    assert ea[:3] == [None, None, None]
    assert eb[:3] == [None, None, None]
    assert ea[3] is a_z and torch.equal(eb[3], b_z)

    # TP=2 sharding parity check against dense reference
    x = torch.randn(7, 5120)
    dense_z = (x @ a_z.T) @ b_z.T
    dense_qkv = (x @ a_qkv.T) @ b_qkv.T
    # Simulate TP=2 slicing on each of the 4 slices
    ea_both, eb_both = expand_packed_lora_groups(output_sizes, [a_qkv, a_z], [b_qkv, b_z])
    tp_parts = [[], []]
    for tp_rank in (0, 1):
        for s_i, sz in enumerate(output_sizes):
            half = sz // 2
            b_shard = eb_both[s_i][tp_rank * half : (tp_rank + 1) * half, :]
            tp_parts[tp_rank].append((x @ ea_both[s_i].T) @ b_shard.T)
    # Reassemble Q, K, V, Z across TP ranks
    q_rec = torch.cat([tp_parts[0][0], tp_parts[1][0]], dim=-1)
    k_rec = torch.cat([tp_parts[0][1], tp_parts[1][1]], dim=-1)
    v_rec = torch.cat([tp_parts[0][2], tp_parts[1][2]], dim=-1)
    z_rec = torch.cat([tp_parts[0][3], tp_parts[1][3]], dim=-1)
    assert torch.allclose(torch.cat([q_rec, k_rec, v_rec], dim=-1), dense_qkv, atol=1e-5)
    assert torch.allclose(z_rec, dense_z, atol=1e-5)


@pytest.mark.parametrize("captured", [[], [1, 2, 4], [1, 2, 3]])
def test_zero_sync_punica_bit_identical_to_stock_prepare_tensors(captured):
    rng = np.random.default_rng(2026)
    max_loras = 4
    max_tokens = 128

    cases = [
        np.array([], dtype=np.int32),
        np.full(16, -1, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.array([-1, 2, -1, 0, 2, 1, 0, -1], dtype=np.int32),
    ]
    for _ in range(30):
        n = int(rng.integers(1, 65))
        cases.append(rng.integers(-1, max_loras, size=n, dtype=np.int32))

    for arr in cases:
        m_stock = LoRAKernelMeta.make(max_loras, max_tokens, device="cpu", captured_lora_counts=captured)
        m_fast = LoRAKernelMeta.make(max_loras, max_tokens, device="cpu", captured_lora_counts=captured)

        t_in = torch.from_numpy(arr.copy())
        m_stock.prepare_tensors(t_in)
        prepare_lora_kernel_meta_cpu(m_fast, arr)

        assert torch.equal(m_stock.no_lora_flag_cpu, m_fast.no_lora_flag_cpu)
        assert torch.equal(m_stock.num_active_loras_cpu, m_fast.num_active_loras_cpu)
        assert torch.equal(m_stock.active_lora_ids, m_fast.active_lora_ids)
        assert torch.equal(m_stock.num_tokens_per_lora, m_fast.num_tokens_per_lora)
        assert torch.equal(m_stock.lora_token_start_loc, m_fast.lora_token_start_loc)
        if not bool(m_stock.no_lora_flag_cpu[0]):
            n = len(arr)
            assert torch.equal(m_stock.token_lora_mapping[:n], m_fast.token_lora_mapping[:n])
            assert torch.equal(
                m_stock.token_indices_sorted_by_lora_ids[:n],
                m_fast.token_indices_sorted_by_lora_ids[:n],
            )


def test_update_punica_gpu_metadata_zero_sync_matches_base_wrapper():
    cfg = LoRAConfig(max_loras=3, max_lora_rank=32, max_cpu_loras=8)
    w_stock = PunicaWrapperGPU(64, 8, device=torch.device("cpu"), lora_config=cfg)
    w_fast = PunicaWrapperGPU(64, 8, device=torch.device("cpu"), lora_config=cfg)

    mapping = LoRAMapping(
        index_mapping=(0, 10, 10, 20, 0, 20, 20),
        prompt_mapping=(0, 10, 20, 20, 20),
        is_prefill=False,
    )
    lora_index_to_id = [10, 20, None]
    vocab = 248320

    # Stock path
    w_stock.is_prefill = mapping.is_prefill
    w_stock._update_base_metadata(mapping, lora_index_to_id, 3, vocab)
    w_stock.token_mapping_meta.prepare_tensors(w_stock.token_lora_indices)
    w_stock.prompt_mapping_meta.prepare_tensors(w_stock.sampler_indices)

    # Zero-sync path
    update_punica_gpu_metadata_zero_sync(w_fast, mapping, lora_index_to_id, 3, vocab)

    assert w_stock.indices_len == w_fast.indices_len
    assert torch.equal(w_stock.token_lora_indices, w_fast.token_lora_indices)
    assert torch.equal(w_stock.sampler_indices, w_fast.sampler_indices)
    assert torch.equal(w_stock.sampler_indices_padded, w_fast.sampler_indices_padded)
    n_emb = w_stock.indices_len[3]
    assert torch.equal(
        w_stock._embeddings_indices[:n_emb], w_fast._embeddings_indices[:n_emb]
    )

    # Exercise ring wraparound across >4 consecutive steps with varied shapes
    # (including all-no-LoRA and mixed batches).
    for step in range(10):
        if step % 3 == 0:
            m = LoRAMapping(index_mapping=(0, 0, 0), prompt_mapping=(0, 0), is_prefill=False)
        else:
            m = LoRAMapping(
                index_mapping=(10, 0, 20, 10) if step % 2 else (20, 20, 0),
                prompt_mapping=(10, 20) if step % 2 else (20, 0, 0),
                is_prefill=(step % 4 == 0),
            )
        w_stock.is_prefill = m.is_prefill
        w_stock._update_base_metadata(m, lora_index_to_id, 3, vocab)
        w_stock.token_mapping_meta.prepare_tensors(w_stock.token_lora_indices)
        w_stock.prompt_mapping_meta.prepare_tensors(w_stock.sampler_indices)
        update_punica_gpu_metadata_zero_sync(w_fast, m, lora_index_to_id, 3, vocab)
        assert w_stock.indices_len == w_fast.indices_len
        assert torch.equal(w_stock.token_lora_indices, w_fast.token_lora_indices)
        assert torch.equal(w_stock.sampler_indices, w_fast.sampler_indices)
        assert torch.equal(
            w_stock.token_mapping_meta.active_lora_ids,
            w_fast.token_mapping_meta.active_lora_ids,
        )
        assert torch.equal(
            w_stock.prompt_mapping_meta.active_lora_ids,
            w_fast.prompt_mapping_meta.active_lora_ids,
        )
    assert torch.equal(w_stock.token_mapping_meta.active_lora_ids, w_fast.token_mapping_meta.active_lora_ids)
    assert torch.equal(w_stock.prompt_mapping_meta.active_lora_ids, w_fast.prompt_mapping_meta.active_lora_ids)
    assert torch.equal(w_stock.prompt_mapping_meta.num_tokens_per_lora, w_fast.prompt_mapping_meta.num_tokens_per_lora)


def test_lora_excluded_modules_skips_conv1d_keeps_lm_head_and_in_proj_ba():
    class FakeLinear(ColumnParallelLinear):
        def __init__(self):
            torch.nn.Module.__init__(self)

    class FakeQwen35(torch.nn.Module):
        embedding_modules = {"embed_tokens": "input_embeddings", "lm_head": "output_embeddings"}
        lora_excluded_modules = frozenset({"conv1d"})

        def __init__(self):
            super().__init__()
            self.conv1d = FakeLinear()
            self.in_proj_ba = FakeLinear()
            self.in_proj_qkvz = FakeLinear()

    supported = set(get_supported_lora_modules(FakeQwen35()))
    assert "conv1d" not in supported
    assert "in_proj_ba" in supported
    assert "in_proj_qkvz" in supported
    assert "lm_head" in supported
    assert "embed_tokens" in supported


def test_unwrap_lora_base_layer_and_ba_splitk_with_lora(monkeypatch):
    base = torch.nn.Module()
    base.weight = torch.nn.Parameter(torch.randn(96, 64))
    base.bias = None
    UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {})
    base.quant_method = UnquantizedLinearMethod()

    called = {"splitk": 0, "lora": 0}

    def fake_splitk(x, w):
        called["splitk"] += 1
        return x @ w.T

    monkeypatch.setattr(torch.ops.vllm, "gdn_ba_splitk", fake_splitk, raising=False)

    wrapper = torch.nn.Module()
    wrapper.base_layer = base
    wrapper.lora_a_stacked = (torch.randn(1, 1, 4, 64), torch.randn(1, 1, 4, 64))
    wrapper.lora_b_stacked = (torch.randn(1, 1, 48, 4), torch.randn(1, 1, 48, 4))
    wrapper.output_slices = (48, 48)

    def fake_add_lora(y, x, la, lb, scale, slices, **kwargs):
        called["lora"] += 1
        y[:, :48] += (x @ la[0][0, 0].T) @ lb[0][0, 0].T
        y[:, 48:] += (x @ la[1][0, 0].T) @ lb[1][0, 0].T
        return y

    wrapper.punica_wrapper = types.SimpleNamespace(add_lora_linear=fake_add_lora)
    assert unwrap_lora_base_layer(wrapper) is base
    assert unwrap_lora_base_layer(base) is base

    x = torch.randn(5, 64)
    out = apply_in_proj_ba_splitk_with_lora(wrapper, x, use_ba_splitk=True)
    ref = x @ base.weight.T
    ref[:, :48] += (x @ wrapper.lora_a_stacked[0][0, 0].T) @ wrapper.lora_b_stacked[0][0, 0].T
    ref[:, 48:] += (x @ wrapper.lora_a_stacked[1][0, 0].T) @ wrapper.lora_b_stacked[1][0, 0].T
    assert called == {"splitk": 1, "lora": 1}
    assert torch.allclose(out, ref, atol=1e-5)


def test_lm_head_dtype_and_device_quantized_head():
    from vllm.stargate.lora_patches import lm_head_dtype_and_device

    class _FakeQuantLMHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.params_dtype = torch.bfloat16
            self.register_buffer("weight_packed", torch.zeros(16, 8, dtype=torch.int32))
            self.register_buffer("weight_scale", torch.ones(16, 1, dtype=torch.bfloat16))

    dtype, dev = lm_head_dtype_and_device(_FakeQuantLMHead())
    assert dtype == torch.bfloat16
    assert dev == torch.device("cpu")


def test_fast_lora_meta_inference_mode_update():
    from vllm.stargate.fast_lora import FastLoRALayerMeta

    la = (torch.zeros(2, 1, 8, 16, dtype=torch.bfloat16),)
    lb = (torch.zeros(2, 1, 32, 8, dtype=torch.bfloat16),)
    # Simulate creation inside torch.inference_mode() (as happens during model forward/capture)
    with torch.inference_mode(True):
        meta = FastLoRALayerMeta(la, lb, (32,))
    # Runtime /v1/load_lora_adapter mutates slot_ranks OUTSIDE inference_mode()
    meta.reset_slot(0)
    meta.set_slot_ranks(0, [4])
    assert meta.slot_ranks.tolist() == [4, 0]
    meta.reset_slot(0)
    assert meta.slot_ranks.tolist() == [0, 0]
