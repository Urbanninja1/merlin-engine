# SPDX-License-Identifier: Apache-2.0
"""Per-LoRA fill-if-missing defaults for Stargate Multi-LoRA Merlin servers.

Reads optional ``STARGATE_LORA_DEFAULTS`` environment variable, formatted as
either an inline JSON object or ``@/path/to/file.json``:

.. code-block:: json

    {
      "qwen3.8-27b-hemmingway-heretic": {
        "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"},
        "sampling": {"temperature": 0.7, "min_p": 0.1}
      },
      "qwen3.8-27b-antislop": {
        "chat_template_kwargs": {"enable_thinking": false},
        "sampling": {"temperature": 0.8}
      }
    }

Defaults are strictly fill-if-missing: explicit client request fields
(``temperature``, ``top_p``, ``top_k``, ``min_p``, ``presence_penalty``,
``frequency_penalty``, ``repetition_penalty``, ``reasoning_effort``, and
``chat_template_kwargs``) always take precedence.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_VAR = "STARGATE_LORA_DEFAULTS"

ALLOWED_SAMPLING_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "max_tokens",
        "skip_special_tokens",
        "stop_token_ids",
    }
)

_CACHE_KEY: str | None = None
_CACHE_MAP: dict[str, dict[str, dict[str, Any]]] | None = None


def clear_cache() -> None:
    """Reset the parsed ``STARGATE_LORA_DEFAULTS`` cache (used by tests)."""
    global _CACHE_KEY, _CACHE_MAP
    _CACHE_KEY = None
    _CACHE_MAP = None


def _validate_entry(model_id: str, raw_entry: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_entry, dict):
        raise ValueError(
            f"{ENV_VAR}[{model_id!r}] must be a JSON object, got {type(raw_entry).__name__}"
        )
    unknown_sections = set(raw_entry.keys()) - {"chat_template_kwargs", "sampling"}
    if unknown_sections:
        raise ValueError(
            f"{ENV_VAR}[{model_id!r}] has unsupported section(s): {sorted(unknown_sections)}"
        )

    out: dict[str, dict[str, Any]] = {}
    ctk = raw_entry.get("chat_template_kwargs")
    if ctk is not None:
        if not isinstance(ctk, dict):
            raise ValueError(
                f"{ENV_VAR}[{model_id!r}].chat_template_kwargs must be an object"
            )
        out["chat_template_kwargs"] = dict(ctk)

    sampling = raw_entry.get("sampling")
    if sampling is not None:
        if not isinstance(sampling, dict):
            raise ValueError(f"{ENV_VAR}[{model_id!r}].sampling must be an object")
        bad_keys = set(sampling.keys()) - ALLOWED_SAMPLING_KEYS
        if bad_keys:
            raise ValueError(
                f"{ENV_VAR}[{model_id!r}].sampling has unsupported key(s): {sorted(bad_keys)}"
            )
        out["sampling"] = dict(sampling)

    return out


def load_lora_defaults() -> dict[str, dict[str, dict[str, Any]]]:
    """Load and cache ``STARGATE_LORA_DEFAULTS`` from environment."""
    global _CACHE_KEY, _CACHE_MAP
    raw = os.environ.get(ENV_VAR, "").strip()
    if _CACHE_MAP is not None and _CACHE_KEY == raw:
        return _CACHE_MAP

    if not raw:
        _CACHE_KEY = raw
        _CACHE_MAP = {}
        return _CACHE_MAP

    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        payload = path.read_text(encoding="utf-8")
    else:
        payload = raw

    parsed = json.loads(payload)
    if not isinstance(parsed, dict):
        raise ValueError(f"{ENV_VAR} root must be a JSON object")

    validated: dict[str, dict[str, dict[str, Any]]] = {}
    for model_id, entry in parsed.items():
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(f"{ENV_VAR} keys must be non-empty strings")
        validated[model_id] = _validate_entry(model_id, entry)

    _CACHE_KEY = raw
    _CACHE_MAP = validated
    if validated:
        logger.info(
            "stargate lora_defaults: loaded per-model fill-if-missing defaults for %d model(s): %s",
            len(validated),
            ", ".join(sorted(validated.keys())),
        )
    return _CACHE_MAP


def merge_chat_template_kwargs(
    model: str | None,
    base_defaults: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return effective default ``chat_template_kwargs`` for ``model``.

    Applies per-model defaults over process-wide ``base_defaults`` while
    returning a fresh dict so callers never mutate shared state.
    """
    base = base_defaults or {}
    if not model:
        return dict(base)
    entry = load_lora_defaults().get(model)
    if not entry:
        return dict(base)
    ctk = entry.get("chat_template_kwargs")
    if not ctk:
        return dict(base)
    return {**base, **ctk}


def merge_sampling_params(
    model: str | None,
    base_defaults: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return effective default sampling params for ``model``.

    Applies per-model sampling defaults over process-wide ``base_defaults``
    so ``request.to_sampling_params`` fills only fields omitted by the caller.
    """
    base = base_defaults or {}
    if not model:
        return dict(base)
    entry = load_lora_defaults().get(model)
    if not entry:
        return dict(base)
    sampling = entry.get("sampling")
    if not sampling:
        return dict(base)
    return {**base, **sampling}
