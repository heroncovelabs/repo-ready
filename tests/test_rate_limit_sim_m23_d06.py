import math

import pytest

from repo_ready.rate_limit_sim_m23_d06 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


# --- TokenBucket: burst absorption -------------------------------------------

def test_token_bucket_absorbs_burst_up_to_capacity():
    bucket = TokenBucket(rate=1.0, capacity=5)
    decisions = [bucket.try_acquire(0.0) for _ in range(6)]
    assert [d.allowed for d in decisions] == [True] * 5 + [False]
    assert decisions[4].remaining == pytest.approx(0.0)


def test_token_bucket_denied_decision_has_no_side_effect_on_tokens():
    bucket = TokenBucket(rate=1.0, capacity=1)
    assert bucket.try_acquire(0.0).allowed
    denied = bucket.try_acquire(0.0)
    assert not denied.allowed
    assert denied.remaining == pytest.approx(0.0)


def test_token_bucket_returns_decision_type():
    d = TokenBucket(rate=1.0, capacity=1).try_acquire(0.0)
    assert isinstance(d, Decision)
    assert d.time == 0.0
    assert d.allowed is True
    assert d.retry_after_s == 0.0


# --- TokenBucket: refill precision -------------------------------------------

def test_token_bucket_refill_is_linear_and_capped():
    bucket = TokenBucket(rate=2.0, capacity=4)
    for _ in range(4):
        bucket.try_acquire(0.0)
    d = bucket.try_acquire(0.25)  # refills 0.5 tokens
    assert not d.allowed
    assert d.remaining == pytest.approx(0.5)
    d = bucket.try_acquire(1.0)  # 0.5 + 1.5 = 2.0 tokens
    assert d.allowed
    assert d.remaining == pytest.approx(1.0)


def test_token_bucket_refill_never_exceeds_capacity():
    bucket = TokenBucket(rate=10.0, capacity=3)
    bucket.try_acquire(0.0)
    d = bucket.try_acquire(1000.0)
    assert d.allowed
    assert d.remaining == pytest.approx(2.0)


def test_token_bucket_fractional_rate_has_no_float_drift():
    # 0.1 tokens/s over 10 s must produce exactly one token.
    bucket = TokenBucket(rate=0.1, capacity=1)
    assert bucket.try_acquire(0.0).allowed
    d = bucket.try_acquire(10.0)
    assert d.allowed
    assert d.remaining == pytest.approx(0.0, abs=1e-9)


def test_token_bucket_fractional_cost():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    d = bucket.try_acquire(0.0, cost=1.5)
    assert d.allowed
    assert d.remaining == pytest.approx(0.5)


# --- retry-after computation -------------------------------------------------

def test_token_bucket_retry_after_matches_deficit_over_rate():
    bucket = TokenBucket(rate=4.0, capacity=1)
    bucket.try_acquire(0.0)
    d = bucket.try_acquire(0.0)
    assert not d.allowed
    assert d.retry_after_s == pytest.approx(0.25)


def test_token_bucket_retry_after_accounts_for_partial_refill():
    bucket = TokenBucket(rate=4.0, capacity=2)
    bucket.try_acquire(0.0)
    bucket.try_acquire(0.0)
    d = bucket.try_acquire(0.1)  # 0.4 tokens refilled, deficit 0.6
    assert not d.allowed
    assert d.retry_after_s == pytest.approx(0.15)
    # Waiting exactly retry_after_s makes the same request succeed.
    assert bucket.try_acquire(0.1 + d.retry_after_s).allowed


def test_token_bucket_retry_after_zero_when_allowed():
    bucket = TokenBucket(rate=1.0, capacity=3)
    assert bucket.try_acquire(0.0, cost=2).retry_after_s == 0.0


# --- SlidingWindowCounter ----------------------------------------------------

def test_sliding_window_allows_up_to_limit_then_denies():
    window = SlidingWindowCounter(limit=3, window_s=10.0)
    decisions = [window.try_acquire(t) for t in (0.0, 1.0, 2.0, 3.0)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert decisions[-1].remaining == pytest.approx(0.0)


def test_sliding_window_slides_instead_of_resetting():
    window = SlidingWindowCounter(limit=2, window_s=10.0)
    assert window.try_acquire(0.0).allowed
    assert window.try_acquire(5.0).allowed
    assert not window.try_acquire(9.0).allowed
    # At t=10 the event at 0.0 has left the window (cutoff is exclusive).
    d = window.try_acquire(10.0)
    assert d.allowed
    assert d.remaining == pytest.approx(0.0)


def test_sliding_window_retry_after_points_at_oldest_expiry():
    window = SlidingWindowCounter(limit=2, window_s=10.0)
    window.try_acquire(0.0)
    window.try_acquire(4.0)
    d = window.try_acquire(6.0)
    assert not d.allowed
    assert d.retry_after_s == pytest.approx(4.0)
    assert window.try_acquire(6.0 + d.retry_after_s).allowed


def test_sliding_window_integer_cost_needs_multiple_expiries():
    window = SlidingWindowCounter(limit=3, window_s=10.0)
    window.try_acquire(0.0)
    window.try_acquire(1.0)
    d = window.try_acquire(2.0, cost=2)
    # Only one slot must be freed: the oldest event (0.0) expires at 10.0.
    assert not d.allowed
    assert d.retry_after_s == pytest.approx(8.0)
    assert window.try_acquire(10.0, cost=2).allowed


def test_sliding_window_cost_above_limit_rejected():
    window = SlidingWindowCounter(limit=2, window_s=1.0)
    with pytest.raises(ValueError):
        window.try_acquire(0.0, cost=3)


# --- simulate ----------------------------------------------------------------

def test_simulate_bursty_trace_reports_stats():
    bucket = TokenBucket(rate=1.0, capacity=3)
    trace = [0.0, 0.0, 0.0, 0.0, 0.5, 5.0]
    result = simulate(bucket, trace)
    assert len(result.decisions) == len(trace)
    assert [d.allowed for d in result.decisions] == [
        True, True, True, False, False, True,
    ]
    assert result.stats.total == 6
    assert result.stats.allowed == 4
    assert result.stats.denied == 2
    assert result.stats.rejection_rate == pytest.approx(2 / 6)


def test_simulate_empty_trace_has_zero_rate():
    result = simulate(TokenBucket(rate=1.0, capacity=1), [])
    assert result.decisions == ()
    assert result.stats.total == 0
    assert result.stats.rejection_rate == 0.0


def test_simulate_works_with_sliding_window():
    window = SlidingWindowCounter(limit=2, window_s=1.0)
    result = simulate(window, [0.0, 0.1, 0.2, 1.1])
    assert [d.allowed for d in result.decisions] == [True, True, False, True]
    assert result.stats.denied == 1


def test_simulate_passes_cost_to_limiter():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    result = simulate(bucket, [0.0, 0.0], cost=1.5)
    assert [d.allowed for d in result.decisions] == [True, False]


def test_simulate_rejects_non_monotonic_trace_fail_closed():
    with pytest.raises(ValueError):
        simulate(TokenBucket(rate=1.0, capacity=5), [0.0, 2.0, 1.0])


# --- invalid parameters ------------------------------------------------------

@pytest.mark.parametrize("rate", [0, 0.0, -1.0, math.nan, math.inf, "1", None, True])
def test_token_bucket_rejects_invalid_rate(rate):
    with pytest.raises(ValueError):
        TokenBucket(rate=rate, capacity=1)


@pytest.mark.parametrize("capacity", [0, -2.5, math.nan, math.inf, "3", None, False])
def test_token_bucket_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        TokenBucket(rate=1.0, capacity=capacity)


@pytest.mark.parametrize("cost", [0, -1.0, math.nan, math.inf, 5.0])
def test_token_bucket_rejects_invalid_cost(cost):
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(0.0, cost=cost)


def test_token_bucket_invalid_cost_does_not_mutate_state():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(1.0, cost=-1.0)
    # The rejected call must not have moved the clock forward, so an
    # earlier valid timestamp is still accepted.
    d = bucket.try_acquire(0.5)
    assert d.allowed
    assert d.remaining == pytest.approx(1.0)


@pytest.mark.parametrize("now", [math.nan, math.inf, -math.inf, "0", None, True])
def test_token_bucket_rejects_non_finite_or_non_numeric_timestamp(now):
    with pytest.raises(ValueError):
        TokenBucket(rate=1.0, capacity=1).try_acquire(now)


def test_token_bucket_rejects_backwards_timestamp():
    bucket = TokenBucket(rate=1.0, capacity=1)
    bucket.try_acquire(5.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(4.999)


@pytest.mark.parametrize("limit", [0, -1, 1.5, "3", None, True])
def test_sliding_window_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=limit, window_s=1.0)


@pytest.mark.parametrize("window_s", [0, 0.0, -1.0, math.nan, math.inf, "1", None])
def test_sliding_window_rejects_invalid_window(window_s):
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=1, window_s=window_s)


@pytest.mark.parametrize("cost", [0, -1, 1.0, True, "1"])
def test_sliding_window_rejects_invalid_cost(cost):
    window = SlidingWindowCounter(limit=2, window_s=1.0)
    with pytest.raises(ValueError):
        window.try_acquire(0.0, cost=cost)


def test_sliding_window_rejects_backwards_timestamp():
    window = SlidingWindowCounter(limit=2, window_s=1.0)
    window.try_acquire(3.0)
    with pytest.raises(ValueError):
        window.try_acquire(2.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, "x", None])
def test_simulate_rejects_invalid_trace_value(bad):
    with pytest.raises(ValueError):
        simulate(TokenBucket(rate=1.0, capacity=5), [0.0, bad])


def test_simulate_rejects_invalid_cost():
    with pytest.raises(ValueError):
        simulate(TokenBucket(rate=1.0, capacity=5), [0.0], cost=0)
