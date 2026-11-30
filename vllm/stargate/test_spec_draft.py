"""CPU unit tests for `vllm.stargate.spec_draft`."""
from __future__ import annotations

import types

from vllm.stargate.spec_draft import (
    StargateSuffixCache,
    adaptive_k_schedule,
    maybe_apply_suffix_draft,
)


def test_adaptive_k_schedule_monotonic():
    sched = adaptive_k_schedule(4)
    assert sched == [[1, 2, 4], [3, 4, 3], [5, 8, 2], [9, 16, 1]]
    sched8 = adaptive_k_schedule(8)
    assert sched8 == [[1, 2, 8], [3, 4, 3], [5, 8, 2], [9, 16, 1]]


def test_suffix_cache_exact_match_and_override():
    cache = StargateSuffixCache(min_match=4, override_match=5)
    # Code-like repeating sequence: prompt defines function signature + body,
    # then generation begins repeating the exact pattern.
    pattern = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]
    history = [1, 2, 3] + pattern + [200, 201, 202] + pattern[:6]
    mtp = [999, 998, 997, 996]
    out = cache.refine_draft_tokens("req-1", history, mtp, max_len=6)
    assert out == pattern[6:12]


def test_suffix_cache_miss_keeps_mtp():
    cache = StargateSuffixCache(min_match=4, override_match=5)
    history = list(range(1, 50))
    mtp = [500, 501, 502, 503]
    out = cache.refine_draft_tokens("req-novel", history, mtp, max_len=4)
    assert out == mtp


def test_suffix_cache_extends_short_mtp_to_max_len():
    cache = StargateSuffixCache(min_match=4, override_match=6)
    base = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    # History ends just before [30, 40, 50, 60]; MTP predicts [30, 40, 50, 60]
    history = [1, 2] + base + [300, 301, 10, 20]
    mtp = [30, 40, 50, 60]
    out = cache.refine_draft_tokens("req-ext", history, mtp, max_len=7)
    assert out == [30, 40, 50, 60, 70, 80, 90]


def test_maybe_apply_suffix_draft_respects_greedy_gate(monkeypatch):
    monkeypatch.setenv("STARGATE_SUFFIX_DRAFT", "1")
    pattern = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    req = types.SimpleNamespace(
        request_id="r1",
        all_token_ids=[1, 2] + pattern + [99] + pattern[:5],
    )
    mtp = [800, 801, 802, 803]

    # Probabilistic draft_sample_method MUST NOT be overridden (preserves draft_logits exactness).
    sched_prob = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            speculative_config=types.SimpleNamespace(draft_sample_method="probabilistic")
        )
    )
    assert maybe_apply_suffix_draft(sched_prob, req, mtp, max_len=4) == mtp

    # Greedy draft_sample_method applies exact suffix override.
    sched_greedy = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            speculative_config=types.SimpleNamespace(draft_sample_method="greedy")
        )
    )
    assert maybe_apply_suffix_draft(sched_greedy, req, mtp, max_len=4) == pattern[5:9]
