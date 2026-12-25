"""Tests for the deterministic rate-limit simulators."""

from __future__ import annotations

import math

import pytest

from repo_ready.rate_limit_sim_d25o2_124 import (
    RateLimitTypeError,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = [TokenBucket, SlidingWindowCounter]


def test_bucket_absorbs_burst_then_rejects():
    result = simulate(TokenBucket(3, 1.0), [0.0, 0.0, 0.0, 0.0, 0.5, 1.0])
    decisions = result.decisions
    assert [d.allowed for d in decisions] == [True, True, True, False, False, True]
    assert [d.remaining for d in decisions] == [2.0, 1.0, 0.0, 0.0, 0.5, 0.0]
    assert [d.retry_after_s for d in decisions] == [0.0, 0.0, 0.0, 1.0, 0.5, 0.0]
    assert [d.timestamp for d in decisions] == [0.0, 0.0, 0.0, 0.0, 0.5, 1.0]
    stats = result.stats
    assert (stats.total, stats.allowed, stats.rejected) == (6, 4, 2)
    assert stats.rejection_rate == pytest.approx(1 / 3)
    assert stats.max_retry_after_s == 1.0


def test_bucket_refill_is_capped_at_capacity():
    bucket = TokenBucket(2, 1)
    simulate(bucket, [0, 0])
    assert bucket.allow(100).remaining == 1.0


def test_refill_has_no_float_drift():
    result = simulate(TokenBucket(1, 1.0), [i / 10 for i in range(11)])
    assert [d.allowed for d in result.decisions] == [True] + [False] * 9 + [True]


@pytest.mark.parametrize("when, allowed", [(9.999999, False), (10.0, True), (10.000001, True)])
def test_refill_boundary(when, allowed):
    bucket = TokenBucket(1, 0.1)
    bucket.allow(0.0)
    assert bucket.allow(when).allowed is allowed


def test_retry_after_is_rounded_up():
    bucket = TokenBucket(1, 3)
    bucket.allow(0)
    wait = bucket.allow(0).retry_after_s
    assert wait == pytest.approx(1 / 3)
    assert wait > 1 / 3 or repr(wait) == "0.33333333333333337"
    assert bucket.allow(wait).allowed


@pytest.mark.parametrize(
    "size, rate_or_window, when",
    [(1, 10, 0.7), (1, 10, 0.1), (1, 3, 0.7), (1, 7, -0.3), (1, 1e6, 1e9), (1, 10, 1e16)],
)
@pytest.mark.parametrize("cls", LIMITERS)
def test_retrying_at_timestamp_plus_retry_after_is_admitted(cls, size, rate_or_window, when):
    limiter = cls(size, rate_or_window)
    limiter.allow(when)
    denied = limiter.allow(when)
    assert not denied.allowed
    assert limiter.allow(when + denied.retry_after_s).allowed


def test_retry_after_covers_float_addition_loss():
    bucket = TokenBucket(1, 10)
    bucket.allow(0.7)
    wait = bucket.allow(0.7).retry_after_s
    assert 0.7 + wait >= 0.8
    assert wait == pytest.approx(0.1)


def test_window_burst_and_decay_into_next_window():
    result = simulate(SlidingWindowCounter(2, 10), [0, 1, 2, 14.9, 15, 16, 20])
    decisions = result.decisions
    assert [d.allowed for d in decisions] == [True, True, False, False, True, False, True]
    assert [d.retry_after_s for d in decisions] == [0.0, 0.0, 13.0, 0.1, 0.0, 4.0, 0.0]
    assert [d.remaining for d in decisions] == [1.0, 0.0, 0.0, 0.98, 0.0, 0.2, 0.0]
    assert result.stats.rejected == 3
    assert result.stats.max_retry_after_s == 13.0


def test_window_retry_within_current_window():
    window = SlidingWindowCounter(4, 10)
    simulate(window, [0, 0, 0, 0])
    result = simulate(window, [15, 15, 15])
    assert [d.remaining for d in result.decisions] == [1.0, 0.0, 0.0]
    assert result.decisions[-1].retry_after_s == 2.5
    assert not window.allow(17.499).allowed
    assert window.allow(17.5).allowed


def test_window_limit_of_one_waits_two_boundaries():
    window = SlidingWindowCounter(1, 10)
    window.allow(3)
    assert window.allow(3).retry_after_s == 17.0
    assert not window.allow(19.999).allowed
    assert window.allow(20).allowed


def test_window_forgets_after_idle_window():
    window = SlidingWindowCounter(2, 10)
    simulate(window, [0, 0])
    assert window.allow(25).remaining == 1.0


def test_negative_timestamps():
    window = SlidingWindowCounter(1, 10)
    assert window.allow(-5).allowed
    assert window.allow(-5).retry_after_s == 15.0


@pytest.mark.parametrize("cls", LIMITERS)
def test_size_below_one_never_admits(cls):
    result = simulate(cls(0.999, 1), [0, 100])
    assert [d.retry_after_s for d in result.decisions] == [None, None]
    assert result.stats.max_retry_after_s is None
    assert result.stats.rejection_rate == 1.0


@pytest.mark.parametrize("cls", LIMITERS)
def test_size_of_one_admits_and_no_rejections_stats(cls):
    stats = simulate(cls(1, 1), [0]).stats
    assert (stats.rejected, stats.max_retry_after_s) == (0, 0.0)


def test_unrepresentable_wait_is_infinite():
    bucket = TokenBucket(1, 5e-324)
    bucket.allow(0)
    assert bucket.allow(0).retry_after_s == math.inf


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [0, 0.0, -1, -5e-324, math.nan, math.inf, -math.inf, 10**400])
@pytest.mark.parametrize("position", [0, 1])
def test_invalid_parameter_values(cls, bad, position):
    args = [1, 1]
    args[position] = bad
    with pytest.raises(ValueError):
        cls(*args)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [None, "1", "", True, [1]])
@pytest.mark.parametrize("position", [0, 1])
def test_invalid_parameter_types(cls, bad, position):
    args = [1, 1]
    args[position] = bad
    with pytest.raises(RateLimitTypeError):
        cls(*args)


@pytest.mark.parametrize("cls", LIMITERS)
def test_smallest_positive_parameters_are_valid(cls):
    cls(5e-324, 5e-324)


@pytest.mark.parametrize("bad", [None, "1", True, math.nan, math.inf, 10**400, 4.999])
def test_allow_rejects_bad_timestamp_without_changing_state(bad):
    bucket = TokenBucket(2, 1)
    bucket.allow(5)
    with pytest.raises(ValueError):
        bucket.allow(bad)
    assert bucket.allow(5).remaining == 0.0


@pytest.mark.parametrize(
    "trace",
    [[], (), [1, 0], [0, math.nan], [0, math.inf], [0, None], [0, "1"], [True]],
)
def test_invalid_trace_is_rejected_before_any_request(trace):
    bucket = TokenBucket(1, 1)
    with pytest.raises(ValueError):
        simulate(bucket, trace)
    assert bucket.allow(-100).allowed


@pytest.mark.parametrize("trace", [None, 1, "12", b"12", {1.0}, iter([1.0])])
def test_trace_must_be_a_sequence(trace):
    with pytest.raises(RateLimitTypeError):
        simulate(TokenBucket(1, 1), trace)


def test_trace_must_not_precede_limiter_history():
    bucket = TokenBucket(1, 1)
    bucket.allow(10)
    with pytest.raises(ValueError):
        simulate(bucket, [9.999])
    assert simulate(bucket, [10]).stats.rejected == 1


@pytest.mark.parametrize("limiter", [None, "bucket", object()])
def test_invalid_limiter(limiter):
    with pytest.raises(RateLimitTypeError):
        simulate(limiter, [0])
