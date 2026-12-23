"""Tests for the token-bucket and sliding-window-counter simulators."""

from __future__ import annotations

import math

import pytest

from repo_ready.rate_limit_sim_m23_c06 import (
    MAX_CAPACITY,
    RateLimitTypeError,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = [lambda: TokenBucket(1, 1.0), lambda: SlidingWindowCounter(1, 1.0)]


def test_token_bucket_absorbs_burst_then_rejects():
    report = simulate(TokenBucket(3, 1.0), [0.0, 0.0, 0.0, 0.0, 0.0])

    assert [d.allowed for d in report.decisions] == [True, True, True, False, False]
    assert [d.remaining for d in report.decisions] == [2.0, 1.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in report.decisions] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert (report.total, report.allowed, report.rejected) == (5, 3, 2)
    assert report.rejection_rate == 0.4
    assert report.max_retry_after_s == 1.0
    assert report.first_rejected_at == 0.0
    assert report.max_consecutive_rejections == 2


def test_report_without_rejections():
    report = simulate(TokenBucket(1, 1.0), [0])

    assert report.rejected == 0
    assert report.rejection_rate == 0.0
    assert report.max_retry_after_s == 0.0
    assert report.first_rejected_at is None
    assert report.max_consecutive_rejections == 0


def test_token_bucket_partial_refill_and_cap():
    bucket = TokenBucket(3, 1.0)
    simulate(bucket, [0.0, 0.0, 0.0])

    half = bucket.allow(0.5)
    assert (half.allowed, half.remaining, half.retry_after_s) == (False, 0.5, 0.5)
    full = bucket.allow(1.0)
    assert (full.allowed, full.remaining) == (True, 0.0)
    assert bucket.allow(100.0).remaining == 2.0


def test_token_bucket_refill_does_not_drift():
    report = simulate(TokenBucket(1, 10.0), [i / 10 for i in range(100)])

    assert report.rejected == 0


@pytest.mark.parametrize("start", [0.0, -5.0, 1_700_000_000.0])
def test_retry_after_is_sufficient_for_inexact_rates(start):
    bucket = TokenBucket(1, 3.0)
    bucket.allow(start)
    denied = bucket.allow(start)

    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(1 / 3, abs=1e-6)
    assert bucket.allow(start + denied.retry_after_s).allowed


def test_request_just_before_refill_is_rejected():
    bucket = TokenBucket(1, 1.0)
    bucket.allow(0.0)

    assert not bucket.allow(0.999999).allowed
    assert bucket.allow(1.0).allowed


def test_sliding_window_burst_and_retry_after():
    limiter = SlidingWindowCounter(4, 10.0)
    report = simulate(limiter, [0.0] * 5)

    assert [d.allowed for d in report.decisions] == [True] * 4 + [False]
    assert [d.remaining for d in report.decisions] == [3.0, 2.0, 1.0, 0.0, 0.0]
    assert report.decisions[-1].retry_after_s == 12.5

    retried = limiter.allow(12.5)
    assert (retried.allowed, retried.remaining) == (True, 0.0)
    denied = limiter.allow(12.5)
    assert (denied.allowed, denied.retry_after_s) == (False, 2.5)
    assert limiter.allow(15.0).allowed


def test_sliding_window_limit_one_boundaries():
    limiter = SlidingWindowCounter(1, 10.0)
    limiter.allow(0.0)

    assert limiter.allow(0.0).retry_after_s == 20.0
    assert not limiter.allow(10.0).allowed
    assert not limiter.allow(19.999).allowed
    assert limiter.allow(20.0).allowed


def test_sliding_window_forgets_after_idle_windows():
    limiter = SlidingWindowCounter(2, 1.0)
    simulate(limiter, [0.0, 0.0])

    assert limiter.allow(2.0).remaining == 1.0


def test_sliding_window_negative_timestamps():
    limiter = SlidingWindowCounter(1, 10.0)

    assert limiter.allow(-5.0).allowed
    assert not limiter.allow(0.0).allowed


@pytest.mark.parametrize(
    "limiter",
    [TokenBucket(1, 5e-324), SlidingWindowCounter(1, 1.7e308)],
)
def test_retry_beyond_float_range_is_infinite(limiter):
    limiter.allow(0.0)

    assert limiter.allow(0.0).retry_after_s == math.inf


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
def test_parameter_limits_accepted(cls):
    assert cls(1, 5e-324).allow(0.0).allowed
    assert cls(MAX_CAPACITY, 1).allow(0.0).allowed


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("count", [0, -1, MAX_CAPACITY + 1])
def test_out_of_range_count(cls, count):
    with pytest.raises(ValueError):
        cls(count, 1.0)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("count", [1.0, "1", None, True])
def test_wrong_type_count(cls, count):
    with pytest.raises(RateLimitTypeError):
        cls(count, 1.0)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("value", [0, 0.0, -5e-324, -1.0, math.inf, math.nan, 10**400])
def test_invalid_rate_or_window(cls, value):
    with pytest.raises(ValueError):
        cls(1, value)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("value", ["1", None, True])
def test_wrong_type_rate_or_window(cls, value):
    with pytest.raises(RateLimitTypeError):
        cls(1, value)


@pytest.mark.parametrize("make", LIMITERS)
@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, 10**400])
def test_non_finite_timestamp(make, value):
    with pytest.raises(ValueError):
        make().allow(value)
    with pytest.raises(ValueError):
        simulate(make(), [value])


@pytest.mark.parametrize("make", LIMITERS)
@pytest.mark.parametrize("value", ["0", None, False])
def test_wrong_type_timestamp(make, value):
    with pytest.raises(RateLimitTypeError):
        make().allow(value)
    with pytest.raises(RateLimitTypeError):
        simulate(make(), [value])


@pytest.mark.parametrize("make", LIMITERS)
def test_decreasing_timestamp_rejected_and_state_unchanged(make):
    limiter = make()
    limiter.allow(5.0)

    with pytest.raises(ValueError):
        limiter.allow(4.999)
    with pytest.raises(ValueError):
        simulate(limiter, [4.0])
    assert not limiter.allow(5.0).allowed


@pytest.mark.parametrize("make", LIMITERS)
def test_bad_trace_is_validated_before_any_request(make):
    limiter = make()

    with pytest.raises(ValueError):
        simulate(limiter, [1.0, 0.0])
    assert limiter.allow(0.0).allowed


@pytest.mark.parametrize("trace", [[], ()])
def test_empty_trace(trace):
    with pytest.raises(ValueError):
        simulate(TokenBucket(1, 1.0), trace)


@pytest.mark.parametrize(
    "trace", ["0", b"0", bytearray(b"0"), memoryview(b"0"), None, 1.0, {0.0}]
)
def test_wrong_type_trace(trace):
    with pytest.raises(RateLimitTypeError):
        simulate(TokenBucket(1, 1.0), trace)


def test_wrong_type_limiter():
    with pytest.raises(RateLimitTypeError):
        simulate(object(), [0.0])


def test_type_error_is_both_type_and_value_error():
    assert issubclass(RateLimitTypeError, TypeError)
    assert issubclass(RateLimitTypeError, ValueError)
