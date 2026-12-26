"""Unit tests for the deterministic rate-limit simulators."""

from __future__ import annotations

import math

import pytest

from repo_ready.rate_limit_sim_d25o6b_060 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


# --- TokenBucket: burst absorption -------------------------------------------


def test_token_bucket_absorbs_burst_up_to_capacity():
    bucket = TokenBucket(rate=1.0, capacity=3.0)
    decisions = [bucket.try_acquire(0.0) for _ in range(4)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert decisions[2].remaining == pytest.approx(0.0)


def test_token_bucket_starts_full():
    bucket = TokenBucket(rate=2.0, capacity=5.0)
    assert bucket.capacity == 5.0
    assert bucket.rate == 2.0
    assert bucket.last_timestamp is None
    first = bucket.try_acquire(10.0)
    assert first.allowed
    assert first.remaining == pytest.approx(4.0)


def test_token_bucket_allowed_decision_has_zero_retry_after():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    decision = bucket.try_acquire(0.0)
    assert decision == Decision(timestamp=0.0, allowed=True, retry_after_s=0.0, remaining=1.0)


def test_token_bucket_idle_period_refills_only_to_capacity():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    bucket.try_acquire(0.0)
    bucket.try_acquire(0.0)
    decision = bucket.try_acquire(1000.0)
    assert decision.allowed
    assert decision.remaining == pytest.approx(1.0)
    assert bucket.try_acquire(1000.0).allowed
    assert not bucket.try_acquire(1000.0).allowed


# --- TokenBucket: refill precision -------------------------------------------


def test_token_bucket_refill_is_linear_in_elapsed_time():
    bucket = TokenBucket(rate=2.0, capacity=10.0)
    for _ in range(10):
        bucket.try_acquire(0.0)
    # 0.25 s at 2 tokens/s yields exactly 0.5 tokens: not enough for a request.
    denied = bucket.try_acquire(0.25)
    assert not denied.allowed
    assert denied.remaining == pytest.approx(0.5)
    # Another 0.25 s brings it to exactly 1.0 token.
    allowed = bucket.try_acquire(0.5)
    assert allowed.allowed
    assert allowed.remaining == pytest.approx(0.0, abs=1e-9)


def test_token_bucket_fractional_cost_is_supported():
    bucket = TokenBucket(rate=1.0, capacity=1.0)
    assert bucket.try_acquire(0.0, cost=0.4).allowed
    assert bucket.try_acquire(0.0, cost=0.6).allowed
    assert not bucket.try_acquire(0.0, cost=0.1).allowed


def test_token_bucket_tolerates_float_drift_at_exact_refill_boundary():
    bucket = TokenBucket(rate=0.1, capacity=1.0)
    assert bucket.try_acquire(0.0).allowed
    # 10 seconds at 0.1 tokens/s is exactly one token even if float math drifts.
    assert bucket.try_acquire(10.0).allowed


# --- TokenBucket: retry-after computation ------------------------------------


def test_token_bucket_retry_after_is_deficit_over_rate():
    bucket = TokenBucket(rate=4.0, capacity=1.0)
    bucket.try_acquire(0.0)
    decision = bucket.try_acquire(0.0)
    assert not decision.allowed
    assert decision.retry_after_s == pytest.approx(0.25)


def test_token_bucket_retry_after_accounts_for_partial_tokens():
    bucket = TokenBucket(rate=2.0, capacity=2.0)
    bucket.try_acquire(0.0)
    bucket.try_acquire(0.0)
    # 0.5 s refills 1 token; a cost of 2 needs 1 more token = 0.5 s more.
    decision = bucket.try_acquire(0.5, cost=2.0)
    assert not decision.allowed
    assert decision.retry_after_s == pytest.approx(0.5)
    assert decision.remaining == pytest.approx(1.0)


def test_token_bucket_retry_after_is_honoured_by_retry():
    bucket = TokenBucket(rate=3.0, capacity=1.0)
    bucket.try_acquire(0.0)
    denied = bucket.try_acquire(0.0)
    assert bucket.try_acquire(0.0 + denied.retry_after_s).allowed


def test_token_bucket_denied_requests_do_not_consume_tokens():
    bucket = TokenBucket(rate=1.0, capacity=1.0)
    bucket.try_acquire(0.0)
    for _ in range(5):
        assert not bucket.try_acquire(0.0).allowed
    assert bucket.try_acquire(1.0).allowed


# --- SlidingWindowCounter ----------------------------------------------------


def test_sliding_window_allows_up_to_limit_then_denies():
    window = SlidingWindowCounter(limit=3, window_s=10.0)
    decisions = [window.try_acquire(float(t)) for t in range(4)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert decisions[0].remaining == pytest.approx(2.0)
    assert decisions[2].remaining == pytest.approx(0.0)


def test_sliding_window_retry_after_is_until_oldest_request_expires():
    window = SlidingWindowCounter(limit=2, window_s=10.0)
    window.try_acquire(0.0)
    window.try_acquire(4.0)
    denied = window.try_acquire(5.0)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(5.0)
    assert denied.remaining == 0.0


def test_sliding_window_retry_after_is_honoured_by_retry():
    window = SlidingWindowCounter(limit=2, window_s=10.0)
    window.try_acquire(0.0)
    window.try_acquire(4.0)
    denied = window.try_acquire(5.0)
    assert window.try_acquire(5.0 + denied.retry_after_s).allowed


def test_sliding_window_slot_frees_at_exact_window_boundary():
    window = SlidingWindowCounter(limit=1, window_s=2.0)
    assert window.try_acquire(0.0).allowed
    assert not window.try_acquire(1.999).allowed
    assert window.try_acquire(2.0).allowed


def test_sliding_window_denied_requests_are_not_recorded():
    window = SlidingWindowCounter(limit=1, window_s=5.0)
    window.try_acquire(0.0)
    assert not window.try_acquire(1.0).allowed
    assert not window.try_acquire(2.0).allowed
    # Only the t=0 request counts, so the slot frees at t=5, not later.
    assert window.try_acquire(5.0).allowed


def test_sliding_window_properties_and_last_timestamp():
    window = SlidingWindowCounter(limit=4, window_s=1.5)
    assert window.limit == 4
    assert window.window_s == 1.5
    assert window.last_timestamp is None
    window.try_acquire(3)
    assert window.last_timestamp == 3.0


def test_sliding_window_accepts_integer_limit_as_numbers_integral():
    window = SlidingWindowCounter(limit=2, window_s=1)
    assert window.try_acquire(0).allowed
    assert window.try_acquire(0).allowed
    assert not window.try_acquire(0).allowed


# --- simulate_trace ----------------------------------------------------------


def test_simulate_trace_reports_bursty_rejections():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    result = simulate_trace(bucket, trace)
    assert [d.allowed for d in result.decisions] == [True, True, False, False, True, False]
    assert result.stats.total == 6
    assert result.stats.allowed == 3
    assert result.stats.denied == 3
    assert result.stats.rejection_rate == pytest.approx(0.5)
    assert all(isinstance(d, Decision) for d in result.decisions)
    assert [d.timestamp for d in result.decisions] == trace


def test_simulate_trace_with_sliding_window():
    window = SlidingWindowCounter(limit=2, window_s=1.0)
    result = simulate_trace(window, [0.0, 0.1, 0.2, 1.1])
    assert [d.allowed for d in result.decisions] == [True, True, False, True]
    assert result.stats.denied == 1
    assert result.stats.rejection_rate == pytest.approx(0.25)


def test_simulate_trace_empty_trace_has_zero_rejection_rate():
    result = simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [])
    assert result.decisions == ()
    assert result.stats.total == 0
    assert result.stats.rejection_rate == 0.0


def test_simulate_trace_accepts_generator_and_integers():
    window = SlidingWindowCounter(limit=10, window_s=100.0)
    result = simulate_trace(window, (t for t in range(5)))
    assert result.stats.allowed == 5


def test_simulate_trace_continues_from_limiter_state():
    bucket = TokenBucket(rate=1.0, capacity=1.0)
    simulate_trace(bucket, [0.0])
    result = simulate_trace(bucket, [0.5, 1.0])
    assert [d.allowed for d in result.decisions] == [False, True]


def test_simulate_trace_rejects_non_monotonic_trace_without_touching_state():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    with pytest.raises(ValueError):
        simulate_trace(bucket, [0.0, 2.0, 1.0])
    assert bucket.last_timestamp is None
    assert bucket.try_acquire(0.0).remaining == pytest.approx(1.0)


def test_simulate_trace_rejects_trace_earlier_than_limiter_state():
    window = SlidingWindowCounter(limit=5, window_s=1.0)
    window.try_acquire(5.0)
    with pytest.raises(ValueError):
        simulate_trace(window, [4.0])
    assert window.last_timestamp == 5.0


def test_simulate_trace_rejects_non_finite_timestamps():
    window = SlidingWindowCounter(limit=5, window_s=1.0)
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            simulate_trace(window, [0.0, bad])
    assert window.last_timestamp is None


# --- Invalid parameters and inputs -------------------------------------------


@pytest.mark.parametrize("rate", [0, -1.0, math.nan, math.inf, True, "1", None])
def test_token_bucket_rejects_invalid_rate(rate):
    with pytest.raises(ValueError):
        TokenBucket(rate=rate, capacity=1.0)


@pytest.mark.parametrize("capacity", [0, -2.0, math.nan, math.inf, False, "3"])
def test_token_bucket_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        TokenBucket(rate=1.0, capacity=capacity)


@pytest.mark.parametrize("cost", [0, -1.0, math.nan, math.inf, True])
def test_token_bucket_rejects_invalid_cost(cost):
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(0.0, cost=cost)


def test_token_bucket_rejects_cost_above_capacity():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(0.0, cost=2.5)


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, None])
def test_sliding_window_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=limit, window_s=1.0)


@pytest.mark.parametrize("window_s", [0, -0.5, math.nan, math.inf, True])
def test_sliding_window_rejects_invalid_window(window_s):
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=1, window_s=window_s)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "1.0", None])
def test_timestamps_must_be_finite_numbers(bad):
    bucket = TokenBucket(rate=1.0, capacity=1.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(bad)
    window = SlidingWindowCounter(limit=1, window_s=1.0)
    with pytest.raises(ValueError):
        window.try_acquire(bad)


def test_non_monotonic_timestamp_fails_closed_without_state_change():
    bucket = TokenBucket(rate=1.0, capacity=1.0)
    bucket.try_acquire(5.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(4.0)
    assert bucket.last_timestamp == 5.0

    window = SlidingWindowCounter(limit=2, window_s=1.0)
    window.try_acquire(5.0)
    with pytest.raises(ValueError):
        window.try_acquire(4.0)
    assert window.last_timestamp == 5.0


def test_equal_timestamps_are_monotonic():
    window = SlidingWindowCounter(limit=2, window_s=1.0)
    window.try_acquire(1.0)
    assert window.try_acquire(1.0).allowed
