import math
from fractions import Fraction

import pytest

from repo_ready.rate_limit_sim_d25o1_192 import (
    InputTypeError,
    RejectionStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = [TokenBucket, SlidingWindowCounter]


def _flags(result):
    return [item.allowed for item in result.decisions]


def test_token_bucket_burst_absorption_and_stats():
    result = simulate(TokenBucket(3, 1.0), [0.0, 0.0, 0.0, 0.0])
    assert _flags(result) == [True, True, True, False]
    assert [item.remaining for item in result.decisions] == [2.0, 1.0, 0.0, 0.0]
    assert [item.retry_after_s for item in result.decisions] == [0.0, 0.0, 0.0, 1.0]
    assert result.stats == RejectionStats(4, 3, 1, 0.25, 1.0)


def test_token_bucket_refill_precision():
    trace = [step / 10 for step in range(11)]
    result = simulate(TokenBucket(1, 1.0), trace)
    assert _flags(result) == [True] + [False] * 9 + [True]
    assert result.decisions[7].remaining == 0.7
    assert result.decisions[7].retry_after_s == 0.3


def test_token_bucket_refill_is_capped():
    result = simulate(TokenBucket(2, 1.0), [0.0, 100.0])
    assert result.decisions[1].remaining == 1.0


def test_retry_after_is_rounded_up_and_sufficient():
    bucket = TokenBucket(1, 3)
    bucket.allow(0)
    retry = bucket.allow(0).retry_after_s
    assert Fraction(repr(retry)) >= Fraction(1, 3)
    assert retry == pytest.approx(1 / 3)
    assert bucket.allow(retry).allowed


def test_capacity_below_one_and_overflowing_wait():
    assert TokenBucket(0.5, 1).allow(0).retry_after_s == math.inf
    assert SlidingWindowCounter(0.5, 1).allow(0).retry_after_s == math.inf
    slow = TokenBucket(1, 5e-324)
    assert slow.allow(0).allowed
    assert slow.allow(0).retry_after_s == math.inf


def test_sliding_window_burst_and_retry_after():
    limiter = SlidingWindowCounter(4, 10.0)
    result = simulate(limiter, [0.0] * 5)
    assert _flags(result) == [True] * 4 + [False]
    assert [item.remaining for item in result.decisions] == [3.0, 2.0, 1.0, 0.0, 0.0]
    assert result.decisions[4].retry_after_s == 12.5
    assert result.stats == RejectionStats(5, 4, 1, 0.2, 12.5)

    assert not limiter.allow(12.4).allowed
    assert limiter.allow(12.5).allowed
    denied = limiter.allow(12.5)
    assert (denied.allowed, denied.retry_after_s) == (False, 2.5)
    assert limiter.allow(15.0).allowed


def test_sliding_window_limit_of_one():
    limiter = SlidingWindowCounter(1, 10)
    assert limiter.allow(0).allowed
    assert limiter.allow(3).retry_after_s == 17.0
    assert limiter.allow(19.5).retry_after_s == 0.5
    assert limiter.allow(20).allowed


def test_sliding_window_skipped_window_resets():
    assert _flags(simulate(SlidingWindowCounter(1, 10), [0, 25])) == [True, True]


def test_sliding_window_negative_timestamps():
    limiter = SlidingWindowCounter(1, 10)
    assert limiter.allow(-5).allowed
    assert limiter.allow(-1).retry_after_s == 11.0


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [0, 0.0, -1, -5e-324, math.inf, -math.inf, math.nan, 10**400])
def test_invalid_parameter_values(cls, bad):
    with pytest.raises(ValueError):
        cls(bad, 1)
    with pytest.raises(ValueError):
        cls(1, bad)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [None, True, "1", "", Fraction(1)])
def test_invalid_parameter_types(cls, bad):
    with pytest.raises(InputTypeError):
        cls(bad, 1)
    with pytest.raises(InputTypeError):
        cls(1, bad)


@pytest.mark.parametrize("cls", LIMITERS)
def test_smallest_positive_parameters_are_accepted(cls):
    cls(5e-324, 5e-324).allow(0)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 10**400, None, True, "0"])
def test_invalid_timestamp(cls, bad):
    with pytest.raises(ValueError):
        cls(1, 1).allow(bad)


@pytest.mark.parametrize("cls", LIMITERS)
def test_allow_requires_monotonic_time_and_keeps_state(cls):
    limiter = cls(2, 1)
    limiter.allow(5.0)
    with pytest.raises(ValueError):
        limiter.allow(4.999999)
    assert limiter.allow(5.0).allowed


@pytest.mark.parametrize("trace", [[], (), [1.0, 0.5], [0.0, math.nan]])
def test_invalid_trace_values(trace):
    with pytest.raises(ValueError):
        simulate(TokenBucket(1, 1), trace)


@pytest.mark.parametrize("trace", [None, "12", b"12", {0.0}, iter([0.0]), [0.0, "1"]])
def test_invalid_trace_types(trace):
    with pytest.raises(InputTypeError):
        simulate(TokenBucket(1, 1), trace)


def test_invalid_limiter():
    with pytest.raises(InputTypeError):
        simulate(object(), [0.0])


@pytest.mark.parametrize("cls", LIMITERS)
def test_failed_simulation_leaves_limiter_unchanged(cls):
    limiter = cls(1, 1)
    with pytest.raises(ValueError):
        simulate(limiter, [10.0, 9.0])
    assert limiter.allow(0.0).allowed
    with pytest.raises(ValueError):
        simulate(limiter, [-1.0])
