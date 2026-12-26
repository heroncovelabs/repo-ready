import math
import sys

import pytest

from repo_ready.rate_limit_sim_d26o8a_036 import (
    MAX_CAPACITY,
    RateLimitTypeError,
    SlidingWindowCounter,
    TokenBucket,
)


def _outcomes(result):
    return [decision.allowed for decision in result.decisions]


def test_bucket_absorbs_burst_and_reports_stats():
    result = TokenBucket(3, 1.0).simulate([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert _outcomes(result) == [True, True, True, False, False, True]
    assert [d.remaining for d in result.decisions] == [2.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0, 0, 0, 1.0, 1.0, 0]
    assert (result.total, result.allowed, result.rejected) == (6, 4, 2)
    assert result.rejection_rate == pytest.approx(1 / 3)
    assert result.max_consecutive_rejected == 2
    assert result.max_retry_after_s == 1.0


def test_bucket_refill_is_capped_at_capacity():
    result = TokenBucket(2, 1).simulate([0, 0, 100])
    assert result.decisions[-1].remaining == 1.0


def test_bucket_refill_is_exact_for_decimal_timestamps():
    assert _outcomes(TokenBucket(1, 10).simulate([0.2, 0.3])) == [True, True]
    steps = [index / 10 for index in range(11)]
    result = TokenBucket(1, 1).simulate(steps)
    assert _outcomes(result) == [True] + [False] * 9 + [True]


def test_bucket_partial_refill():
    bucket = TokenBucket(1, 10.0)
    bucket.allow(0.0)
    decision = bucket.allow(0.09)
    assert not decision.allowed
    assert decision.remaining == pytest.approx(0.9)
    assert decision.retry_after_s == pytest.approx(0.01)


@pytest.mark.parametrize("rate", [3.0, 7.0, 0.3])
def test_bucket_retry_after_is_sufficient_and_tight(rate):
    early, exact = TokenBucket(1, rate), TokenBucket(1, rate)
    for bucket in (early, exact):
        bucket.allow(0.0)
    wait = exact.allow(0.0).retry_after_s
    assert wait == pytest.approx(1 / rate)
    assert not early.allow(wait * 0.999).allowed
    assert exact.allow(wait).allowed


def test_unrepresentable_retry_is_infinite():
    bucket = TokenBucket(1, 5e-324)
    bucket.allow(0)
    assert bucket.allow(0).retry_after_s == math.inf


def test_window_burst_and_retry_in_next_window():
    result = SlidingWindowCounter(2, 10.0).simulate([0.0, 1.0, 2.0, 10.0, 15.0])
    assert _outcomes(result) == [True, True, False, False, True]
    assert [d.remaining for d in result.decisions] == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert result.decisions[2].retry_after_s == 13.0
    assert result.decisions[3].retry_after_s == 5.0


def test_window_weights_previous_count():
    counter = SlidingWindowCounter(4, 10)
    counter.simulate([0, 0, 0, 0])
    assert counter.allow(12.5).allowed
    denied = counter.allow(12.5)
    assert not denied.allowed
    assert denied.retry_after_s == 2.5
    assert counter.allow(15).allowed


def test_window_retry_at_window_boundary():
    counter = SlidingWindowCounter(2, 10)
    counter.simulate([0, 0, 15])
    assert counter.allow(15).retry_after_s == 5.0
    assert counter.allow(20).allowed


@pytest.mark.parametrize("first, second, wait", [(3, 4, 16.0), (-5, -5, 15.0)])
def test_window_limit_one(first, second, wait):
    counter = SlidingWindowCounter(1, 10)
    assert counter.allow(first).allowed
    assert counter.allow(second).retry_after_s == wait
    assert not counter.allow(second + wait - 0.001).allowed
    assert counter.allow(second + wait).allowed


def test_window_forgets_skipped_windows():
    result = SlidingWindowCounter(1, 10).simulate([0, 25])
    assert _outcomes(result) == [True, True]


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
def test_count_limits(cls):
    cls(1, 1.0)
    cls(MAX_CAPACITY, 1.0)
    for bad in (0, -1, MAX_CAPACITY + 1):
        with pytest.raises(ValueError):
            cls(bad, 1.0)
    for bad in (1.5, "1", None, True):
        with pytest.raises(RateLimitTypeError):
            cls(bad, 1.0)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
def test_rate_and_window_validation(cls):
    cls(1, 5e-324)
    cls(1, sys.float_info.max)
    for bad in (0, 0.0, -5e-324, -1, math.inf, math.nan, 10**400):
        with pytest.raises(ValueError):
            cls(1, bad)
    for bad in ("1", None, True):
        with pytest.raises(RateLimitTypeError):
            cls(1, bad)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
def test_timestamp_validation(cls):
    limiter = cls(1, 1)
    for bad in (math.nan, math.inf, -math.inf, 10**400, -(10**400)):
        with pytest.raises(ValueError):
            limiter.allow(bad)
    for bad in ("0", None, False):
        with pytest.raises(RateLimitTypeError):
            limiter.allow(bad)
    limiter.allow(5.0)
    with pytest.raises(ValueError):
        limiter.allow(4.999)
    limiter.allow(5.0)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
def test_invalid_trace_changes_nothing(cls):
    limiter = cls(1, 1)
    for bad in ([], [1.0, 0.5], [0.0, math.nan]):
        with pytest.raises(ValueError):
            limiter.simulate(bad)
    for bad in ("01", b"01", None, 1.0, {0.0}, iter([0.0]), [0.0, "1"]):
        with pytest.raises(RateLimitTypeError):
            limiter.simulate(bad)
    assert limiter.allow(0.0).allowed
    limiter.allow(3.0)
    with pytest.raises(ValueError):
        limiter.simulate((2.0,))


def test_type_error_is_both_kinds():
    assert issubclass(RateLimitTypeError, TypeError)
    assert issubclass(RateLimitTypeError, ValueError)
