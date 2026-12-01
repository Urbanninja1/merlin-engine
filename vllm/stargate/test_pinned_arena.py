"""Unit tests for exact-sized pinned host arenas (head4r + packed CPU LoRAs)."""
from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from vllm.stargate.pinned_arena import (
    _ALIGN_BYTES,
    pack_lora_model_pinned_exact,
    packed_pinned_lora_enabled,
)


@dataclass
class _FakeLayer:
    lora_a: torch.Tensor | list[torch.Tensor | None]
    lora_b: torch.Tensor | list[torch.Tensor | None]


@dataclass
class _FakeFullModule:
    weight: torch.Tensor
    bias: torch.Tensor | None = None


class _FakeLoRAModel:
    def __init__(self) -> None:
        self.id = 7
        self.loras = {
            "layer0.qkv": _FakeLayer(
                lora_a=[
                    torch.randn(16, 64, dtype=torch.bfloat16),
                    None,
                    torch.randn(16, 64, dtype=torch.bfloat16).T,  # non-contiguous
                ],
                lora_b=[
                    torch.randn(128, 16, dtype=torch.bfloat16),
                    None,
                    torch.randn(128, 16, dtype=torch.bfloat16),
                ],
            ),
            "layer0.o_proj": _FakeLayer(
                lora_a=torch.randn(8, 128, dtype=torch.bfloat16),
                lora_b=torch.randn(64, 8, dtype=torch.float32),
            ),
        }
        self.modules_to_save = {
            "lm_head": _FakeFullModule(
                weight=torch.randn(32, 64, dtype=torch.bfloat16),
                bias=torch.randn(32, dtype=torch.float32),
            )
        }


def test_pack_lora_model_pinned_exact_cpu_alloc_preserves_values_and_alignment() -> None:
    model = _FakeLoRAModel()
    orig_a0 = model.loras["layer0.qkv"].lora_a[0].clone()
    orig_a2 = model.loras["layer0.qkv"].lora_a[2].clone()
    orig_b0 = model.loras["layer0.qkv"].lora_b[0].clone()
    orig_b2 = model.loras["layer0.qkv"].lora_b[2].clone()
    orig_oa = model.loras["layer0.o_proj"].lora_a.clone()
    orig_ob = model.loras["layer0.o_proj"].lora_b.clone()
    orig_mw = model.modules_to_save["lm_head"].weight.clone()
    orig_mb = model.modules_to_save["lm_head"].bias.clone()

    alloc_sizes: list[int] = []

    def fake_alloc(nbytes: int) -> torch.Tensor:
        alloc_sizes.append(nbytes)
        return torch.empty(nbytes, dtype=torch.uint8, device="cpu")

    ok = pack_lora_model_pinned_exact(model, alloc_fn=fake_alloc)
    assert ok is True
    assert len(alloc_sizes) == 1
    arena = model._stargate_pinned_arena
    assert arena.numel() == alloc_sizes[0]

    assert torch.equal(model.loras["layer0.qkv"].lora_a[0], orig_a0)
    assert model.loras["layer0.qkv"].lora_a[1] is None
    assert torch.equal(model.loras["layer0.qkv"].lora_a[2], orig_a2)
    assert model.loras["layer0.qkv"].lora_a[2].is_contiguous()
    assert torch.equal(model.loras["layer0.qkv"].lora_b[0], orig_b0)
    assert model.loras["layer0.qkv"].lora_b[1] is None
    assert torch.equal(model.loras["layer0.qkv"].lora_b[2], orig_b2)
    assert torch.equal(model.loras["layer0.o_proj"].lora_a, orig_oa)
    assert torch.equal(model.loras["layer0.o_proj"].lora_b, orig_ob)
    assert torch.equal(model.modules_to_save["lm_head"].weight, orig_mw)
    assert torch.equal(model.modules_to_save["lm_head"].bias, orig_mb)

    base_ptr = arena.data_ptr()
    for t in (
        model.loras["layer0.qkv"].lora_a[0],
        model.loras["layer0.qkv"].lora_a[2],
        model.loras["layer0.qkv"].lora_b[0],
        model.loras["layer0.qkv"].lora_b[2],
        model.loras["layer0.o_proj"].lora_a,
        model.loras["layer0.o_proj"].lora_b,
        model.modules_to_save["lm_head"].weight,
        model.modules_to_save["lm_head"].bias,
    ):
        assert t.untyped_storage().data_ptr() == base_ptr
        assert (t.data_ptr() - base_ptr) % _ALIGN_BYTES == 0


def test_pack_lora_model_disabled_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STARGATE_PACKED_PINNED_LORA", "0")
    assert packed_pinned_lora_enabled() is False
    model = _FakeLoRAModel()
    called = False

    def fake_alloc(nbytes: int) -> torch.Tensor:
        nonlocal called
        called = True
        return torch.empty(nbytes, dtype=torch.uint8)

    assert pack_lora_model_pinned_exact(model, alloc_fn=fake_alloc) is False
    assert called is False
