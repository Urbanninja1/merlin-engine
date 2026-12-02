# SPDX-License-Identifier: Apache-2.0
"""Unit tests for vllm.stargate.lora_defaults per-LoRA fill-if-missing defaults."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.stargate import lora_defaults


@pytest.fixture(autouse=True)
def _reset_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(lora_defaults.ENV_VAR, raising=False)
    lora_defaults.clear_cache()
    yield
    lora_defaults.clear_cache()


SAMPLE_CONFIG = {
    "qwen3.8-27b-swift1.5": {
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "xhigh",
        }
    },
    "qwen3.8-27b-super-adapter": {
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "xhigh",
        },
        "sampling": {"temperature": 0.8, "top_p": 1.0},
    },
    "qwen3.8-27b-hemmingway-heretic": {
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "low",
        },
        "sampling": {"temperature": 0.7, "min_p": 0.1},
    },
    "qwen3.8-27b-serenity": {
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "medium",
        },
        "sampling": {"temperature": 0.8, "top_p": 0.95},
    },
    "qwen3.8-27b-humanlike-chat": {
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "low",
        }
    },
    "qwen3.8-27b-antislop": {
        "chat_template_kwargs": {"enable_thinking": False},
        "sampling": {"temperature": 0.8},
    },
}

BASE_CTK = {"enable_thinking": True, "reasoning_effort": "medium"}
BASE_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def test_empty_env_passes_through_base_defaults() -> None:
    assert lora_defaults.merge_chat_template_kwargs("qwen3.8-27b-swift1.5", BASE_CTK) == BASE_CTK
    assert lora_defaults.merge_sampling_params("qwen3.8-27b-hemmingway-heretic", BASE_SAMPLING) == BASE_SAMPLING


def test_inline_json_and_file_loading(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(lora_defaults.ENV_VAR, json.dumps(SAMPLE_CONFIG))
    ctk = lora_defaults.merge_chat_template_kwargs("qwen3.8-27b-swift1.5", BASE_CTK)
    assert ctk == {"enable_thinking": True, "reasoning_effort": "xhigh"}

    samp = lora_defaults.merge_sampling_params("qwen3.8-27b-hemmingway-heretic", BASE_SAMPLING)
    assert samp["temperature"] == 0.7
    assert samp["min_p"] == 0.1
    assert samp["top_p"] == 0.95
    assert samp["top_k"] == 20

    # Untouched models inherit base defaults verbatim
    assert lora_defaults.merge_chat_template_kwargs("qwen3.8-27b-autoround", BASE_CTK) == BASE_CTK
    assert lora_defaults.merge_chat_template_kwargs("qwen3.8-27b-decider-vision", BASE_CTK) == BASE_CTK
    assert lora_defaults.merge_sampling_params("qwen3.8-27b-decider-vision", BASE_SAMPLING) == BASE_SAMPLING

    # @file.json form
    cfg_path = tmp_path / "lora_defaults.json"
    cfg_path.write_text(json.dumps(SAMPLE_CONFIG), encoding="utf-8")
    monkeypatch.setenv(lora_defaults.ENV_VAR, f"@{cfg_path}")
    antislop_ctk = lora_defaults.merge_chat_template_kwargs("qwen3.8-27b-antislop", BASE_CTK)
    assert antislop_ctk["enable_thinking"] is False
    antislop_samp = lora_defaults.merge_sampling_params("qwen3.8-27b-antislop", BASE_SAMPLING)
    assert antislop_samp["temperature"] == 0.8


def test_request_explicit_values_always_win_over_lora_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(lora_defaults.ENV_VAR, json.dumps(SAMPLE_CONFIG))

    # 1. Omitted fields on hemmingway get 0.7 / min_p=0.1 / low thinking
    req_default = ChatCompletionRequest(
        model="qwen3.8-27b-hemmingway-heretic",
        messages=[{"role": "user", "content": "hi"}],
    )
    eff_ctk = (
        req_default.build_chat_params(None, "auto")
        .with_defaults(
            lora_defaults.merge_chat_template_kwargs(req_default.model, BASE_CTK)
        )
        .chat_template_kwargs
    )
    assert eff_ctk["enable_thinking"] is True
    assert eff_ctk["reasoning_effort"] == "low"

    eff_sp = req_default.to_sampling_params(
        256,
        lora_defaults.merge_sampling_params(req_default.model, BASE_SAMPLING),
    )
    assert eff_sp.temperature == pytest.approx(0.7)
    assert eff_sp.min_p == pytest.approx(0.1)
    assert eff_sp.top_p == pytest.approx(0.95)
    assert eff_sp.top_k == 20

    # 2. Explicit greedy temperature=0.0 and min_p=0.0 override Hemmingway defaults
    req_override = ChatCompletionRequest(
        model="qwen3.8-27b-hemmingway-heretic",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.0,
        min_p=0.0,
        reasoning_effort="medium",
    )
    eff_sp2 = req_override.to_sampling_params(
        256,
        lora_defaults.merge_sampling_params(req_override.model, BASE_SAMPLING),
    )
    assert eff_sp2.temperature == pytest.approx(0.0)
    assert eff_sp2.min_p == pytest.approx(0.0)
    eff_ctk2 = (
        req_override.build_chat_params(None, "auto")
        .with_defaults(
            lora_defaults.merge_chat_template_kwargs(req_override.model, BASE_CTK)
        )
        .chat_template_kwargs
    )
    assert eff_ctk2["reasoning_effort"] == "medium"

    # 3. Antislop defaults to enable_thinking=False, but explicit reasoning_effort or chat_template_kwargs enables it
    req_as = ChatCompletionRequest(
        model="qwen3.8-27b-antislop",
        messages=[{"role": "user", "content": "hi"}],
    )
    as_ctk = (
        req_as.build_chat_params(None, "auto")
        .with_defaults(lora_defaults.merge_chat_template_kwargs(req_as.model, BASE_CTK))
        .chat_template_kwargs
    )
    assert as_ctk["enable_thinking"] is False

    req_as_on = ChatCompletionRequest(
        model="qwen3.8-27b-antislop",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="low",
    )
    as_ctk_on = (
        req_as_on.build_chat_params(None, "auto")
        .with_defaults(lora_defaults.merge_chat_template_kwargs(req_as_on.model, BASE_CTK))
        .chat_template_kwargs
    )
    assert as_ctk_on["enable_thinking"] is True
    assert as_ctk_on["reasoning_effort"] == "low"

    # 4. Swift 1.5 defaults to xhigh, but explicit enable_thinking=False disables thinking
    req_sw_off = ChatCompletionRequest(
        model="qwen3.8-27b-swift1.5",
        messages=[{"role": "user", "content": "hi"}],
        chat_template_kwargs={"enable_thinking": False},
    )
    sw_ctk_off = (
        req_sw_off.build_chat_params(None, "auto")
        .with_defaults(lora_defaults.merge_chat_template_kwargs(req_sw_off.model, BASE_CTK))
        .chat_template_kwargs
    )
    assert sw_ctk_off["enable_thinking"] is False


def test_invalid_config_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        lora_defaults.ENV_VAR,
        json.dumps({"m": {"sampling": {"unknown_knob": 1}}}),
    )
    with pytest.raises(ValueError, match="unsupported key"):
        lora_defaults.load_lora_defaults()


def test_froggeric_template_renders_per_lora_thinking_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jinja2

    monkeypatch.setenv(lora_defaults.ENV_VAR, json.dumps(SAMPLE_CONFIG))
    tmpl_path = (
        Path(__file__).resolve().parents[2]
        / "models"
        / "qwen38-27b"
        / "templates"
        / "froggeric-qwen-v22.5.jinja"
    )
    tmpl = jinja2.Environment().from_string(tmpl_path.read_text(encoding="utf-8"))

    def render_for(model: str, **req_extra) -> str:
        req = ChatCompletionRequest(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            **req_extra,
        )
        eff = (
            req.build_chat_params(None, "auto")
            .with_defaults(lora_defaults.merge_chat_template_kwargs(model, BASE_CTK))
            .chat_template_kwargs
        )
        return tmpl.render(messages=[{"role": "user", "content": "Hello"}], **eff)

    assert "Reasoning effort is set to xhigh" in render_for("qwen3.8-27b-swift1.5")
    assert "Reasoning effort is set to xhigh" in render_for("qwen3.8-27b-super-adapter")
    assert "Reasoning effort is set to low" in render_for("qwen3.8-27b-hemmingway-heretic")
    assert "Reasoning effort is set to low" in render_for("qwen3.8-27b-humanlike-chat")
    ser = render_for("qwen3.8-27b-serenity")
    assert "Reasoning effort is set to" not in ser and ser.endswith("<think>\n")
    as_off = render_for("qwen3.8-27b-antislop")
    assert as_off.endswith("<think>\n\n</think>\n\n")
    # Explicit override on antislop re-enables thinking cleanly
    as_on = render_for("qwen3.8-27b-antislop", reasoning_effort="low")
    assert "Reasoning effort is set to low" in as_on and as_on.endswith("<think>\n")
    # Explicit override on swift1.5 disables thinking cleanly
    sw_off = render_for(
        "qwen3.8-27b-swift1.5", chat_template_kwargs={"enable_thinking": False}
    )
    assert sw_off.endswith("<think>\n\n</think>\n\n")

