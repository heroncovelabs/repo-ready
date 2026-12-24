import dataclasses
import math

import pytest

from repo_ready.rate_limit_sim_m23_d06 import (
    MAX_CAPACITY,
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = [TokenBucket, SlidingWindowCounter]


def summary(decisions):
    return [(d.allowed, d.retry_after_s, d.remaining) for d in decisions]


def test_token_bucket_absorbs_burst_then_refills():
    result = simulate(TokenBucket(3, 1.0), [0.0, 0.0, 0.0, 0.0, 0.5, 1.0])
    assert summary(result.decisions) == [
        (True, 0.0, 2.0),
        (True, 0.0, 1.0),
        (True, 0.0, 0.0),
        (False, 1.0, 0.0),
        (False, 0.5, 0.5),
        (True, 0.0, 0.0),
    ]
    assert (result.total, result.allowed, result.rejected) == (6, 4, 2)
    assert result.rejection_rate == 2 / 6
    assert result.max_retry_after_s == 1.0


def test_token_bucket_refill_is_capped_at_capacity():
    result = simulate(TokenBucket(2, 1.0), [0.0, 0.0, 100.0])
    assert result.decisions[-1] == Decision(100.0, True, 0.0, 1.0)
    assert result.rejected == 0
    assert result.rejection_rate == 0.0
    assert result.max_retry_after_s == 0.0


def test_token_bucket_refill_does_not_drift():
    bucket = TokenBucket(1, 1.0)
    result = simulate(bucket, [step * 0.25 for step in range(9)])
    assert [d.allowed for d in result.decisions] == [
        True, False, False, False, True, False, False, False, True
    ]
    assert [d.remaining for d in result.decisions[1:4]] == [0.25, 0.5, 0.75]


def test_token_bucket_retry_after_precision():
    bucket = TokenBucket(1, 10.0)
    bucket.allow(0.0)
    denied = bucket.allow(0.05)
    assert denied.retry_after_s == 0.05
    assert denied.remaining == pytest.approx(0.5)
    assert bucket.allow(0.1).allowed


@pytest.mark.parametrize("start", [0.0, 0.7, 1000.7, 1_700_000_000.123, -5.3])
@pytest.mark.parametrize(
    "limiter_factory",
    [lambda: TokenBucket(1, 3.0), lambda: SlidingWindowCounter(3, 0.7)],
)
def test_waiting_retry_after_is_always_enough(start, limiter_factory):
    limiter = limiter_factory()
    denied = limiter.allow(start)
    while denied.allowed:
        denied = limiter.allow(start)
    assert denied.retry_after_s > 0
    assert limiter.allow(start + denied.retry_after_s).allowed


def test_sliding_window_burst_and_decay():
    trace = [0.0] * 5 + [10.0, 12.5, 12.5, 15.0]
    result = simulate(SlidingWindowCounter(4, 10.0), trace)
    assert summary(result.decisions) == [
        (True, 0.0, 3.0),
        (True, 0.0, 2.0),
        (True, 0.0, 1.0),
        (True, 0.0, 0.0),
        (False, 12.5, 0.0),
        (False, 2.5, 0.0),
        (True, 0.0, 0.0),
        (False, 2.5, 0.0),
        (True, 0.0, 0.0),
    ]
    assert (result.total, result.allowed, result.rejected) == (9, 6, 3)
    assert result.max_retry_after_s == 12.5


def test_sliding_window_smooths_the_window_boundary():
    result = simulate(SlidingWindowCounter(4, 10.0), [9.0] * 4 + [10.0, 11.25])
    assert summary(result.decisions[4:]) == [(False, 2.5, 0.0), (False, 1.25, 0.5)]


def test_sliding_window_forgets_after_a_skipped_window():
    counter = SlidingWindowCounter(4, 10.0)
    simulate(counter, [0.0] * 4)
    assert counter.allow(25.0) == Decision(25.0, True, 0.0, 3.0)


def test_sliding_window_negative_timestamps():
    result = simulate(SlidingWindowCounter(4, 10.0), [-1.0] * 4 + [0.0])
    assert summary(result.decisions[-1:]) == [(False, 2.5, 0.0)]


@pytest.mark.parametrize(
    "limiter", [TokenBucket(1, 5e-324), SlidingWindowCounter(1, 1e308)]
)
def test_unrepresentable_retry_after_is_infinite(limiter):
    result = simulate(limiter, [0, 0])
    assert result.decisions[1].retry_after_s == math.inf
    assert result.max_retry_after_s == math.inf


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("capacity", [1, MAX_CAPACITY])
def test_capacity_limits_are_accepted(cls, capacity):
    assert cls(capacity, 1.0).allow(0.0).remaining == float(capacity - 1)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("capacity", [0, -1, MAX_CAPACITY + 1])
def test_capacity_out_of_range(cls, capacity):
    with pytest.raises(ValueError):
        cls(capacity, 1.0)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("capacity", [1.0, True, "1", None])
def test_capacity_wrong_type(cls, capacity):
    with pytest.raises(TypeError):
        cls(capacity, 1.0)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("rate", [0, 0.0, -5e-324, -1, math.inf, math.nan, 10**400])
def test_rate_or_window_invalid_value(cls, rate):
    with pytest.raises(ValueError):
        cls(1, rate)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("rate", [True, "1", None])
def test_rate_or_window_wrong_type(cls, rate):
    with pytest.raises(TypeError):
        cls(1, rate)


@pytest.mark.parametrize("cls", LIMITERS)
def test_smallest_positive_rate_or_window_is_accepted(cls):
    assert cls(1, 5e-324).allow(0.0).allowed


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (math.nan, ValueError),
        (math.inf, ValueError),
        (-math.inf, ValueError),
        (10**400, ValueError),
        (True, TypeError),
        ("0", TypeError),
        (None, TypeError),
    ],
)
def test_invalid_timestamp(cls, value, error):
    with pytest.raises(error):
        cls(1, 1.0).allow(value)
    with pytest.raises(error):
        simulate(cls(1, 1.0), [value])


@pytest.mark.parametrize("cls", LIMITERS)
def test_decreasing_timestamp_is_rejected_without_state_change(cls):
    limiter = cls(2, 1.0)
    limiter.allow(5.0)
    with pytest.raises(ValueError):
        limiter.allow(math.nextafter(5.0, 0.0))
    with pytest.raises(ValueError):
        simulate(limiter, [4.0])
    with pytest.raises(ValueError):
        simulate(limiter, [5.0, 6.0, 5.5])
    assert limiter.allow(5.0) == Decision(5.0, True, 0.0, 0.0)


@pytest.mark.parametrize("trace", [[], ()])
def test_empty_trace(trace):
    with pytest.raises(ValueError):
        simulate(TokenBucket(1, 1.0), trace)


@pytest.mark.parametrize("trace", [None, 1.0, "12", b"12", {1.0}, {1.0: 1}, iter([1.0])])
def test_trace_wrong_type(trace):
    with pytest.raises(TypeError):
        simulate(TokenBucket(1, 1.0), trace)


@pytest.mark.parametrize("limiter", [None, object(), TokenBucket])
def test_limiter_wrong_type(limiter):
    with pytest.raises(TypeError):
        simulate(limiter, [0.0])


def test_simulation_is_deterministic_and_results_frozen():
    trace = (0, 0, 1, 1)
    first = simulate(TokenBucket(2, 0.5), trace)
    assert simulate(TokenBucket(2, 0.5), trace) == first
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.total = 0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.decisions[0].allowed = False  # type: ignore[misc]
