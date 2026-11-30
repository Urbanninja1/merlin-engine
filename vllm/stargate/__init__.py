# SPDX-License-Identifier: Apache-2.0
"""Stargate isolated extensions and patches for the Merlin vLLM fork.

All Stargate-specific Python code lives under this package so upstream Merlin
rebases touch only tiny, explicit hook sites in upstream files.
"""

from __future__ import annotations

import os


def env_flag(name: str, default: bool = False) -> bool:
    """Parse a strict boolean environment flag (0/1/true/false)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")
