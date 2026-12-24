"""Unit tests for the deterministic rate-limit simulators."""

from __future__ import annotations

import math

import pytest

from repo_ready.rate_limit_sim_m23_d06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


# --- TokenBucket: burst absorption -----------------------------------------


def test_token_bucket_starts_full_and_absorbs_burst() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
    decisions = [bucket.try_acquire(0.0) for _ in range(7)]
    assert [d.allowed for d in decisions] == [True] * 5 + [False] * 2
    assert decisions[4].remaining == 0.0
    assert decisions[0].retry_after_s == 0.0


def test_token_bucket_initial_tokens_limits_burst() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=5.0, initial_tokens=2.0)
    results = [bucket.try_acquire(0.0).allowed for _ in range(3)]
    assert results == [True, True, False]


def test_token_bucket_cost_consumes_multiple_tokens() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
    assert bucket.try_acquire(0.0, cost=4.0).remaining == 6.0
    assert bucket.try_acquire(0.0, cost=6.0).allowed is True
    assert bucket.try_acquire(0.0, cost=1.0).allowed is False


# --- TokenBucket: refill precision -----------------------------------------


def test_token_bucket_refill_is_linear_and_capped() -> None:
    bucket = TokenBucket(rate_per_s=2.0, capacity=4.0, initial_tokens=0.0)
    assert bucket.try_acquire(0.0).allowed is False
    # 1.5 s at 2 tokens/s -> 3 tokens available.
    d = bucket.try_acquire(1.5)
    assert d.allowed is True
    assert d.remaining == pytest.approx(2.0)
    # A long idle period never exceeds capacity.
    d = bucket.try_acquire(1000.0, cost=4.0)
    assert d.allowed is True
    assert d.remaining == pytest.approx(0.0)


def test_token_bucket_fractional_refill_accumulates() -> None:
    bucket = TokenBucket(rate_per_s=0.5, capacity=1.0, initial_tokens=0.0)
    assert bucket.try_acquire(0.0).allowed is False
    assert bucket.try_acquire(1.0).allowed is False  # 0.5 tokens
    assert bucket.tokens == pytest.approx(0.5)
    assert bucket.try_acquire(2.0).allowed is True  # 1.0 tokens total
    assert bucket.tokens == pytest.approx(0.0)


def test_token_bucket_tolerates_float_rounding_at_boundary() -> None:
    bucket = TokenBucket(rate_per_s=3.0, capacity=1.0, initial_tokens=0.0)
    bucket.try_acquire(0.0)
    # 0.1 s * 3/s = 0.30000000000000004 tokens; three of these make ~0.9.
    t = 0.0
    for _ in range(10):
        t += 0.1
        bucket.try_acquire(t)
    assert bucket.tokens <= 1.0 + 1e-9


# --- TokenBucket: retry-after ----------------------------------------------


def test_token_bucket_retry_after_matches_refill_time() -> None:
    bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
    assert bucket.try_acquire(0.0).allowed is True
    denied = bucket.try_acquire(0.0)
    assert denied.allowed is False
    assert denied.retry_after_s == pytest.approx(0.5)
    # Waiting exactly retry_after_s makes the next request admissible.
    assert bucket.try_acquire(0.0 + denied.retry_after_s).allowed is True


def test_token_bucket_retry_after_accounts_for_partial_tokens() -> None:
    bucket = TokenBucket(rate_per_s=4.0, capacity=2.0, initial_tokens=0.0)
    d = bucket.try_acquire(0.0, cost=2.0)
    assert d.allowed is False
    assert d.retry_after_s == pytest.approx(0.5)
    d = bucket.try_acquire(0.25, cost=2.0)  # 1 token refilled
    assert d.allowed is False
    assert d.retry_after_s == pytest.approx(0.25)


# --- SlidingWindowCounter --------------------------------------------------


def test_sliding_window_allows_up_to_limit_then_denies() -> None:
    window = SlidingWindowCounter(limit=3, window_s=10.0)
    results = [window.try_acquire(float(t)).allowed for t in range(5)]
    assert results == [True, True, True, False, False]


def test_sliding_window_remaining_and_retry_after() -> None:
    window = SlidingWindowCounter(limit=2, window_s=10.0)
    first = window.try_acquire(0.0)
    assert first.remaining == 1.0
    window.try_acquire(4.0)
    denied = window.try_acquire(6.0)
    assert denied.allowed is False
    assert denied.remaining == 0.0
    # Oldest admitted event (t=0) leaves the window at t=10.
    assert denied.retry_after_s == pytest.approx(4.0)
    assert window.try_acquire(10.0).allowed is True


def test_sliding_window_expiry_boundary_is_exclusive() -> None:
    window = SlidingWindowCounter(limit=1, window_s=2.0)
    assert window.try_acquire(0.0).allowed is True
    denied = window.try_acquire(1.999)
    assert denied.allowed is False
    assert denied.retry_after_s == pytest.approx(0.001)
    assert window.try_acquire(2.0).allowed is True


def test_sliding_window_denied_requests_are_not_recorded() -> None:
    window = SlidingWindowCounter(limit=1, window_s=5.0)
    assert window.try_acquire(0.0).allowed is True
    assert window.try_acquire(1.0).allowed is False
    # If the denial had been recorded, t=6 would still be blocked by it.
    assert window.try_acquire(5.0).allowed is True


# --- simulate_trace --------------------------------------------------------


def test_simulate_trace_bursty_token_bucket_stats() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
    trace = [0.0, 0.0, 0.0, 0.0, 0.5, 5.0, 5.0]
    result = simulate_trace(bucket, trace)
    assert [d.allowed for d in result.decisions] == [
        True,
        True,
        True,
        False,
        False,
        True,
        True,
    ]
    stats = result.stats
    assert stats.total == 7
    assert stats.allowed == 5
    assert stats.denied == 2
    assert stats.rejection_rate == pytest.approx(2 / 7)
    assert stats.max_retry_after_s == pytest.approx(1.0)


def test_simulate_trace_sliding_window_remaining_per_request() -> None:
    window = SlidingWindowCounter(limit=2, window_s=10.0)
    result = simulate_trace(window, [0.0, 1.0, 2.0, 11.0])
    assert [d.remaining for d in result.decisions] == [1.0, 0.0, 0.0, 1.0]
    assert [d.allowed for d in result.decisions] == [True, True, False, True]


def test_simulate_trace_empty_trace() -> None:
    result = simulate_trace(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
    assert result.decisions == ()
    assert result.stats.total == 0
    assert result.stats.rejection_rate == 0.0
    assert result.stats.max_retry_after_s == 0.0


def test_simulate_trace_accepts_generator() -> None:
    result = simulate_trace(
        SlidingWindowCounter(limit=1, window_s=1.0),
        (float(t) for t in range(3)),
    )
    assert result.stats.allowed == 3


def test_simulate_trace_all_allowed_has_zero_retry() -> None:
    result = simulate_trace(
        SlidingWindowCounter(limit=10, window_s=1.0), [0.0, 0.1, 0.2]
    )
    assert result.stats.denied == 0
    assert result.stats.rejection_rate == 0.0
    assert result.stats.max_retry_after_s == 0.0


def test_simulate_trace_is_deterministic() -> None:
    trace = [0.0, 0.2, 0.2, 0.4, 3.0, 3.0, 3.1]
    first = simulate_trace(TokenBucket(rate_per_s=2.0, capacity=2.0), trace)
    second = simulate_trace(TokenBucket(rate_per_s=2.0, capacity=2.0), trace)
    assert first == second


def test_simulate_trace_rejects_non_monotonic_trace_without_mutation() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
    with pytest.raises(ValueError):
        simulate_trace(bucket, [0.0, 2.0, 1.0])
    # Limiter state untouched: still full and accepts from any t >= 0.
    assert bucket.tokens == 2.0
    assert bucket.try_acquire(0.0).allowed is True


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "1.0", None])
def test_simulate_trace_rejects_invalid_timestamp(bad: object) -> None:
    window = SlidingWindowCounter(limit=5, window_s=1.0)
    with pytest.raises(ValueError):
        simulate_trace(window, [0.0, bad])  # type: ignore[list-item]
    assert window.try_acquire(0.0).allowed is True


# --- monotonic timestamps on limiters --------------------------------------


def test_token_bucket_rejects_backwards_timestamp() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
    bucket.try_acquire(5.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(4.0)


def test_sliding_window_rejects_backwards_timestamp() -> None:
    window = SlidingWindowCounter(limit=1, window_s=1.0)
    window.try_acquire(5.0)
    with pytest.raises(ValueError):
        window.try_acquire(4.999)


def test_equal_timestamps_are_allowed() -> None:
    window = SlidingWindowCounter(limit=2, window_s=1.0)
    assert window.try_acquire(3.0).allowed is True
    assert window.try_acquire(3.0).allowed is True


# --- invalid parameters ----------------------------------------------------


@pytest.mark.parametrize("rate", [0.0, -1.0, math.nan, math.inf, True, "2", None])
def test_token_bucket_rejects_invalid_rate(rate: object) -> None:
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=rate, capacity=1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("capacity", [0.0, -2.0, math.nan, math.inf, False])
def test_token_bucket_rejects_invalid_capacity(capacity: object) -> None:
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=1.0, capacity=capacity)  # type: ignore[arg-type]


def test_token_bucket_rejects_invalid_initial_tokens() -> None:
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=-0.1)
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=2.5)
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=math.nan)


@pytest.mark.parametrize("cost", [0.0, -1.0, math.nan, math.inf])
def test_token_bucket_rejects_invalid_cost(cost: float) -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(0.0, cost=cost)
    assert bucket.tokens == 2.0


def test_token_bucket_rejects_cost_above_capacity() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(0.0, cost=2.5)


def test_invalid_timestamp_does_not_mutate_token_bucket() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=1.0, initial_tokens=0.0)
    bucket.try_acquire(0.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(math.nan)
    with pytest.raises(ValueError):
        bucket.try_acquire(-math.inf)
    assert bucket.tokens == 0.0
    assert bucket.try_acquire(1.0).allowed is True


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "3", None])
def test_sliding_window_rejects_invalid_limit(limit: object) -> None:
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("window_s", [0.0, -1.0, math.nan, math.inf, True])
def test_sliding_window_rejects_invalid_window(window_s: object) -> None:
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=1, window_s=window_s)  # type: ignore[arg-type]


def test_sliding_window_invalid_timestamp_does_not_mutate() -> None:
    window = SlidingWindowCounter(limit=1, window_s=1.0)
    window.try_acquire(0.0)
    with pytest.raises(ValueError):
        window.try_acquire(math.inf)
    # Still denied inside the window, allowed once it expires.
    assert window.try_acquire(0.5).allowed is False
    assert window.try_acquire(1.0).allowed is True
