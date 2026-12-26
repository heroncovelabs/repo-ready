import math

import pytest

from repo_ready.rate_limit_sim_d25o6b_200 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


def test_token_bucket_absorbs_burst_up_to_capacity():
    result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)

    assert [d.allowed for d in result.decisions] == [True] * 5 + [False] * 2
    assert [d.remaining for d in result.decisions[:5]] == [4.0, 3.0, 2.0, 1.0, 0.0]
    assert result.total == 7
    assert result.allowed == 5
    assert result.rejected == 2
    assert result.rejection_rate == pytest.approx(2 / 7)
    assert result.max_retry_after_s == pytest.approx(1.0)


def test_token_bucket_refill_precision_with_fractional_rate():
    bucket = TokenBucket(rate_per_s=0.1, capacity=1)
    assert bucket.request(0.0).allowed

    early = bucket.request(9.999)
    assert not early.allowed
    assert early.remaining == pytest.approx(0.9999)
    assert early.retry_after_s == pytest.approx(0.001)

    assert bucket.request(10.0).allowed


def test_token_bucket_refill_accumulates_small_steps_and_caps_at_capacity():
    bucket = TokenBucket(rate_per_s=10.0, capacity=3)
    for _ in range(3):
        bucket.request(0.0)
    timestamps = [round(0.01 * i, 2) for i in range(1, 11)]
    for ts in timestamps[:-1]:
        bucket.request(ts, cost=0.1)
    # Each 10ms step refills exactly the 0.1 token the next request spends.
    last = bucket.request(timestamps[-1], cost=0.1)
    assert last.allowed
    assert last.remaining == pytest.approx(0.0, abs=1e-9)

    assert bucket.request(100.0).remaining == pytest.approx(2.0)


def test_token_bucket_retry_after_is_sufficient_wait():
    bucket = TokenBucket(rate_per_s=4.0, capacity=2)
    bucket.request(1.0, cost=2)
    denied = bucket.request(1.125, cost=2)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(0.375)

    retry_at = 1.125 + denied.retry_after_s
    assert bucket.request(retry_at, cost=2).allowed


def test_sliding_window_weights_previous_window():
    limiter = SlidingWindowCounter(limit=10, window_s=10.0)
    first = simulate(limiter, [5.0] * 11)
    assert first.allowed == 10
    assert first.decisions[-1].retry_after_s == pytest.approx(6.0)

    # At t=12 the previous window weighs 0.8, so 8 units are still counted.
    second = simulate(limiter, [12.0] * 3)
    assert [d.allowed for d in second.decisions] == [True, True, False]
    assert second.decisions[1].remaining == pytest.approx(0.0)
    denied = second.decisions[2]
    assert denied.retry_after_s == pytest.approx(1.0)
    assert limiter.request(12.0 + denied.retry_after_s).allowed


def test_sliding_window_retry_after_spans_into_next_window():
    limiter = SlidingWindowCounter(limit=4, window_s=10.0)
    simulate(limiter, [0.0] * 4)
    denied = limiter.request(1.0)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(11.5)

    assert not limiter.request(12.4).allowed
    assert limiter.request(12.5).allowed


def test_sliding_window_forgets_counts_after_two_windows():
    limiter = SlidingWindowCounter(limit=2, window_s=1.0)
    simulate(limiter, [0.0, 0.0])
    assert limiter.request(2.0) == Decision(2.0, True, 0.0, 1.0)


def test_simulate_accepts_cost_pairs_and_empty_trace():
    result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), [(0.0, 2), (0.0, 2), (2.0, 2)])
    assert [d.allowed for d in result.decisions] == [True, False, True]
    assert result.decisions[1].retry_after_s == pytest.approx(1.0)

    empty = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
    assert (empty.total, empty.rejected, empty.rejection_rate) == (0, 0, 0.0)


@pytest.mark.parametrize("value", [0, -1.0, math.inf, math.nan, True, "1"])
def test_invalid_parameters_raise(value):
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=value, capacity=1)
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=1, capacity=value)
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=value, window_s=1)
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=1, window_s=value)


@pytest.mark.parametrize("cost", [0, -1, math.nan, 5])
def test_invalid_or_unsatisfiable_cost_raises(cost):
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=1, capacity=4).request(0.0, cost=cost)
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=4, window_s=1).request(0.0, cost=cost)


@pytest.mark.parametrize("make", [lambda: TokenBucket(1, 1), lambda: SlidingWindowCounter(1, 1)])
def test_non_monotonic_or_non_finite_trace_raises(make):
    with pytest.raises(ValueError):
        simulate(make(), [1.0, 0.5])
    with pytest.raises(ValueError):
        simulate(make(), [math.nan])
    with pytest.raises(ValueError):
        simulate(make(), [(1.0, 1, 1)])


def test_rejected_timestamp_does_not_advance_state():
    bucket = TokenBucket(rate_per_s=1, capacity=1)
    bucket.request(5.0)
    with pytest.raises(ValueError):
        bucket.request(4.0)
    assert not bucket.request(5.0).allowed
