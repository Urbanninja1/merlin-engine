"""Phase 2 speculative decoding enhancements for Stargate Merlin.

All features are independently toggleable via environment variables:
  * STARGATE_SUFFIX_DRAFT=1    : Hybrid rolling-hash suffix + MTP draft selector
                                 (active only when draft_sample_method == "greedy"
                                 so exact rejection sampling needs no draft_logits).
  * STARGATE_ADAPTIVE_K=1      : Batch-adaptive K schedule configured via upstream
                                 `num_speculative_tokens_per_batch_size`.
  * STARGATE_SUFFIX_MIN_MATCH  : Minimum exact context suffix match length (default 4).
  * STARGATE_SUFFIX_MAX_K      : Max tokens proposed by suffix match (default 8).
"""
from __future__ import annotations

import os
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import torch

from vllm.stargate import env_flag

if TYPE_CHECKING:
    from vllm.v1.request import Request


def suffix_draft_enabled() -> bool:
    return env_flag("STARGATE_SUFFIX_DRAFT", default=False)


def suffix_skip_mtp_enabled() -> bool:
    return env_flag("STARGATE_SUFFIX_SKIP_MTP", default=False)


def suffix_max_k() -> int:
    return max(1, int(os.environ.get("STARGATE_SUFFIX_MAX_K", "8")))


def mtp_max_k(default: int = 4) -> int:
    return max(1, int(os.environ.get("STARGATE_MTP_MAX_K", str(default))))


def batch_suffix_max_k(batch_size: int, spec_max_k: int) -> int:
    """Batch-adaptive suffix depth cap: up to K=8 at B<=2, shrinking cleanly at high B."""
    b = max(1, int(batch_size))
    cap = min(max(1, int(spec_max_k)), suffix_max_k())
    if b <= 2:
        return cap
    if b <= 4:
        return min(cap, 4)
    if b <= 8:
        return min(cap, 2)
    return 1


def adaptive_k_schedule(max_k: int = 4) -> list[list[int]]:
    """Batch-size adaptive draft depth schedule for 2x3090 TP=2 Qwen 3.8 27B.

    Matches Merlin's `num_speculative_tokens_per_batch_size` format:
    list of `[range_start, range_end, num_speculative_tokens]` inclusive.
    """
    k1 = max(1, int(max_k))
    k3 = min(k1, 3)
    k5 = min(k1, 2)
    k9 = min(k1, 1)
    return [
        [1, 2, k1],
        [3, 4, k3],
        [5, 8, k5],
        [9, 16, k9],
    ]


class _RequestSuffixIndex:
    """Incremental n-gram end-position index for a single request's token stream."""

    __slots__ = ("indexed_len", "ngrams", "lengths")

    def __init__(self, lengths: tuple[int, ...] = (8, 6, 4)) -> None:
        self.indexed_len: int = 0
        self.lengths: tuple[int, ...] = lengths
        self.ngrams: dict[int, dict[tuple[int, ...], int]] = {n: {} for n in lengths}

    def update(self, tokens: list[int], reserve_tail: int = 1) -> None:
        """Index newly available positions up to `len(tokens) - reserve_tail`."""
        limit = len(tokens) - reserve_tail
        if limit <= self.indexed_len:
            return
        start = self.indexed_len
        for n in self.lengths:
            tbl = self.ngrams[n]
            first_end = max(n, start)
            for end in range(first_end, limit + 1):
                tbl[tuple(tokens[end - n : end])] = end
        self.indexed_len = limit

    def match(
        self,
        tokens: list[int],
        max_spec: int,
        min_match: int = 4,
    ) -> tuple[int, list[int]]:
        """Find longest exact suffix match in prior history and return continuation."""
        total = len(tokens)
        if total < min_match + 1 or max_spec <= 0:
            return 0, []
        # Update index excluding the current position so we never match ourselves.
        self.update(tokens, reserve_tail=1)

        for n in self.lengths:
            if n < min_match or total < n + 1:
                continue
            key = tuple(tokens[total - n : total])
            pos = self.ngrams[n].get(key)
            if pos is None or pos >= total:
                continue
            # Extend match length backward to measure true confidence.
            match_len = n
            i_hist = pos - n - 1
            i_cur = total - n - 1
            while i_hist >= 0 and i_cur >= 0 and match_len < 32:
                if tokens[i_hist] != tokens[i_cur]:
                    break
                match_len += 1
                i_hist -= 1
                i_cur -= 1
            avail = total - pos
            take = min(max_spec, avail)
            if take <= 0:
                continue
            return match_len, list(tokens[pos : pos + take])
        return 0, []


class StargateSuffixCache:
    """Bounded LRU suffix-match cache across active scheduler requests."""

    def __init__(
        self,
        max_requests: int = 64,
        min_match: int | None = None,
        override_match: int = 5,
    ) -> None:
        self.max_requests = max_requests
        self.min_match = (
            int(os.environ.get("STARGATE_SUFFIX_MIN_MATCH", "4"))
            if min_match is None
            else min_match
        )
        self.override_match = max(self.min_match, override_match)
        self._indices: OrderedDict[str, _RequestSuffixIndex] = OrderedDict()

    def _get(self, req_id: str) -> _RequestSuffixIndex:
        idx = self._indices.get(req_id)
        if idx is None:
            idx = _RequestSuffixIndex()
            self._indices[req_id] = idx
            if len(self._indices) > self.max_requests:
                self._indices.popitem(last=False)
        else:
            self._indices.move_to_end(req_id)
        return idx

    def evict_inactive(self, active_req_ids: Any) -> None:
        if len(self._indices) <= self.max_requests // 2:
            return
        stale = [rid for rid in self._indices if rid not in active_req_ids]
        for rid in stale:
            self._indices.pop(rid, None)

    def refine_draft_tokens_with_status(
        self,
        req_id: str,
        all_token_ids: list[int],
        mtp_tokens: list[int],
        max_len: int,
    ) -> tuple[list[int], bool]:
        """Combine suffix continuation with MTP drafts and report whether a strong
        multi-token suffix streak is active (allowing optional MTP skip)."""
        if max_len <= 0:
            return mtp_tokens, False
        idx = self._get(req_id)
        match_len, cand = idx.match(
            all_token_ids, max_spec=max_len, min_match=self.min_match
        )
        valid_mtp = [t for t in mtp_tokens if t >= 0]

        if match_len >= self.override_match and len(cand) >= 2:
            strong_streak = match_len >= 6 and len(cand) >= min(6, max_len)
            return cand[:max_len], strong_streak

        if len(valid_mtp) < max_len and valid_mtp:
            ext_tokens = all_token_ids + valid_mtp
            ext_match, ext_cand = idx.match(
                ext_tokens, max_spec=max_len - len(valid_mtp), min_match=self.min_match
            )
            if ext_match >= self.min_match and ext_cand:
                return (valid_mtp + ext_cand)[:max_len], False

        return mtp_tokens, False

    def refine_draft_tokens(
        self,
        req_id: str,
        all_token_ids: list[int],
        mtp_tokens: list[int],
        max_len: int,
    ) -> list[int]:
        tokens, _ = self.refine_draft_tokens_with_status(
            req_id, all_token_ids, mtp_tokens, max_len
        )
        return tokens


def should_skip_mtp_for_suffix_batch(
    scheduler: Any,
    num_scheduled_tokens: dict[str, int],
) -> bool:
    """Return True when every scheduled decode request is in an active strong suffix streak."""
    if not (suffix_draft_enabled() and suffix_skip_mtp_enabled()):
        return False
    n_reqs = len(num_scheduled_tokens)
    if n_reqs == 0 or n_reqs > 2:
        return False
    spec_cfg = getattr(scheduler.vllm_config, "speculative_config", None)
    if spec_cfg is None or getattr(spec_cfg, "draft_sample_method", "greedy") != "greedy":
        return False
    for rid in num_scheduled_tokens:
        req = scheduler.requests.get(rid)
        if req is None or not getattr(req, "_stargate_suffix_hot", False):
            return False
        if getattr(req, "num_computed_tokens", 0) < getattr(req, "num_prompt_tokens", 1):
            return False
    return True


def maybe_apply_suffix_draft(
    scheduler: Any,
    request: "Request",
    spec_token_ids: list[int],
    max_len: int,
) -> list[int]:
    """Scheduler hook: refine `spec_token_ids` with Suffix matching (up to K=8 at B<=2)
    and track suffix-hot streaks for optional MTP bypass.
    """
    if not suffix_draft_enabled():
        return spec_token_ids
    spec_cfg = getattr(scheduler.vllm_config, "speculative_config", None)
    if spec_cfg is None or getattr(spec_cfg, "draft_sample_method", "greedy") != "greedy":
        return spec_token_ids
    cache = getattr(scheduler, "_stargate_suffix_cache", None)
    if cache is None:
        cache = StargateSuffixCache()
        scheduler._stargate_suffix_cache = cache
    all_ids = getattr(request, "all_token_ids", None)
    if not all_ids:
        request._stargate_suffix_hot = False
        return spec_token_ids

    running_len = len(getattr(scheduler, "running", ())) or 1
    eff_max = batch_suffix_max_k(running_len, max_len)
    out_tokens, is_hot = cache.refine_draft_tokens_with_status(
        request.request_id, list(all_ids), list(spec_token_ids), eff_max
    )
    request._stargate_suffix_hot = is_hot
    return out_tokens


def maybe_apply_gpu_suffix_draft(
    runner: Any,
    input_batch: Any,
    num_spec_tokens: int,
) -> bool:
    """Async-safe GPU suffix override right after `speculator.propose()` writes `draft_tokens`.

    Scans `req_states.all_token_ids.gpu` directly on GPU (~10 us, zero CPU-GPU sync)
    and replaces MTP drafts when a strong exact suffix match (>=5 tokens) is found.
    Works identically across TP ranks under async scheduling and all PEFT LoRAs.
    """
    if not suffix_draft_enabled() or num_spec_tokens <= 0:
        return False
    spec_cfg = getattr(runner.vllm_config, "speculative_config", None)
    if spec_cfg is None or getattr(spec_cfg, "draft_sample_method", "greedy") != "greedy":
        return False
    try:
        from vllm.stargate import _stargate_merlin_ops as ops
    except Exception:  # noqa: BLE001
        return False
    if not hasattr(ops, "gpu_suffix_override_i32"):
        return False

    min_match = int(os.environ.get("STARGATE_SUFFIX_MIN_MATCH", "5"))
    max_window = int(os.environ.get("STARGATE_SUFFIX_WINDOW", "4096"))
    idx = input_batch.idx_mapping
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    ops.gpu_suffix_override_i32(
        runner.req_states.all_token_ids.gpu,
        runner.req_states.total_len.gpu,
        idx,
        runner.req_states.draft_tokens,
        int(num_spec_tokens),
        max(4, min(16, min_match)),
        max(128, max_window),
    )
    return True
