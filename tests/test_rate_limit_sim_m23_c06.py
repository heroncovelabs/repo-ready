import dataclasses
import math

import pytest

from repo_ready.rate_limit_sim_m23_c06 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
)

LIMITERS = [TokenBucket, SlidingWindowCounter]


def outcomes(result):
    return [(d.allowed, d.retry_after_s, d.remaining) for d in result.decisions]


def test_token_bucket_absorbs_burst_then_rejects():
    result = TokenBucket(3, 1.0).simulate([0.0, 0.0, 0.0, 0.0, 0.0])
    assert outcomes(result) == [
        (True, 0.0, 2.0),
        (True, 0.0, 1.0),
        (True, 0.0, 0.0),
        (False, 1.0, 0.0),
        (False, 1.0, 0.0),
    ]
    assert (result.total, result.allowed, result.rejected) == (5, 3, 2)
    assert result.rejection_rate == 0.4
    assert result.max_retry_after_s == 1.0


def test_token_bucket_refill_and_retry_after():
    result = TokenBucket(1.0, 10.0).simulate([0.0, 0.05, 0.1])
    assert outcomes(result) == [(True, 0.0, 0.0), (False, 0.05, 0.5), (True, 0.0, 0.0)]


def test_token_bucket_refill_does_not_drift():
    result = TokenBucket(1, 1).simulate([i / 10 for i in range(11)])
    assert [d.allowed for d in result.decisions] == [True] + [False] * 9 + [True]
    assert result.decisions[9].remaining == 0.9


def test_token_bucket_refill_is_capped_at_capacity():
    result = TokenBucket(2, 1).simulate([0, 0, 100])
    assert result.decisions[-1] == Decision(100.0, True, 0.0, 1.0)
    assert result.max_retry_after_s == 0.0
    assert result.rejection_rate == 0.0


def test_retry_after_is_sufficient_and_tight_for_inexact_delays():
    def denied_bucket():
        bucket = TokenBucket(1, 3)
        bucket.allow(0.0)
        return bucket, bucket.allow(0.0).retry_after_s

    bucket, delay = denied_bucket()
    assert delay == pytest.approx(1 / 3)
    assert bucket.allow(delay).allowed
    bucket, delay = denied_bucket()
    assert not bucket.allow(math.nextafter(delay, 0.0)).allowed


def test_retry_after_is_sufficient_at_large_timestamps():
    bucket = TokenBucket(1, 1000)
    bucket.allow(1e15)
    delay = bucket.allow(1e15).retry_after_s
    assert bucket.allow(1e15 + delay).allowed


def test_sliding_window_weighting_and_retry_after():
    result = SlidingWindowCounter(2, 10.0).simulate([0, 1, 2, 10, 15, 40])
    assert outcomes(result) == [
        (True, 0.0, 1.0),
        (True, 0.0, 0.0),
        (False, 13.0, 0.0),
        (False, 5.0, 0.0),
        (True, 0.0, 0.0),
        (True, 0.0, 1.0),
    ]
    assert (result.total, result.allowed, result.rejected) == (6, 4, 2)
    assert result.max_retry_after_s == 13.0


def test_sliding_window_retry_at_next_boundary():
    limiter = SlidingWindowCounter(2, 10)
    result = limiter.simulate([0, 0, 15, 15])
    assert result.decisions[-1] == Decision(15.0, False, 5.0, 0.0)
    assert limiter.allow(20).allowed


def test_sliding_window_negative_timestamps():
    result = SlidingWindowCounter(1, 10).simulate([-5, -4, 0, 10])
    assert [d.allowed for d in result.decisions] == [True, False, False, True]
    assert result.decisions[1].retry_after_s == 14.0


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize(("size", "allowed"), [(0.999999, False), (1, True), (1.5, True)])
def test_capacity_around_one(cls, size, allowed):
    decision = cls(size, 1).allow(0)
    assert decision.allowed is allowed
    assert decision.retry_after_s == (0.0 if allowed else math.inf)


def test_delay_too_large_for_float_is_infinite():
    bucket = TokenBucket(1, 5e-324)
    bucket.allow(0)
    assert bucket.allow(0).retry_after_s == math.inf


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (0, ValueError),
        (-0.0, ValueError),
        (-5e-324, ValueError),
        (-1, ValueError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        (10**400, ValueError),
        (2**53 + 1, ValueError),
        (True, TypeError),
        ("1", TypeError),
        ("", TypeError),
        (None, TypeError),
    ],
)
def test_invalid_parameters(cls, value, error):
    with pytest.raises(error):
        cls(value, 1)
    with pytest.raises(error):
        cls(1, value)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("value", [5e-324, 2**53, 1.7976931348623157e308])
def test_extreme_valid_parameters(cls, value):
    cls(value, value).allow(0)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (math.nan, ValueError),
        (math.inf, ValueError),
        (-math.inf, ValueError),
        (10**400, ValueError),
        (2**53 + 1, ValueError),
        (False, TypeError),
        ("0", TypeError),
        (None, TypeError),
    ],
)
def test_invalid_timestamps(cls, value, error):
    with pytest.raises(error):
        cls(1, 1).allow(value)
    with pytest.raises(error):
        cls(1, 1).simulate([0, value])


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("trace", [None, 1.0, "12", "", b"12", bytearray(b"1"), {1.0}, {}])
def test_wrong_trace_type(cls, trace):
    with pytest.raises(TypeError):
        cls(1, 1).simulate(trace)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("trace", [[], (), [1.0, 0.5], [0, 1, math.nextafter(1, 0)]])
def test_empty_or_decreasing_trace(cls, trace):
    with pytest.raises(ValueError):
        cls(1, 1).simulate(trace)


@pytest.mark.parametrize("cls", LIMITERS)
def test_monotonic_across_calls_and_bad_trace_keeps_state(cls):
    limiter = cls(1, 1)
    with pytest.raises(ValueError):
        limiter.simulate([5, 4])
    assert limiter.allow(3).allowed
    with pytest.raises(ValueError):
        limiter.allow(2.9)
    with pytest.raises(ValueError):
        limiter.simulate([2.9])
    assert not limiter.allow(3).allowed


@pytest.mark.parametrize("cls", LIMITERS)
def test_deterministic_and_frozen(cls):
    trace = (0.0, 0.1, 0.1, 2.5)
    first = cls(2, 1).simulate(trace)
    assert cls(2, 1).simulate(list(trace)) == first
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.total = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.decisions[0].allowed = False
