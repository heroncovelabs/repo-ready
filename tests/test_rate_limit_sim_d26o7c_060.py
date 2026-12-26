"""Tests for the deterministic rate-limit simulators."""

from __future__ import annotations

import math

import pytest

from repo_ready.rate_limit_sim_d26o7c_060 import (
    Decision,
    RateLimitTypeError,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = [TokenBucket, SlidingWindowCounter]


def test_token_bucket_absorbs_burst_then_rejects() -> None:
    result = simulate(TokenBucket(3, 1.0), [0.0, 0.0, 0.0, 0.0, 0.0])

    assert [d.allowed for d in result.decisions] == [True, True, True, False, False]
    assert [d.remaining for d in result.decisions] == [2.0, 1.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert (result.total, result.allowed, result.rejected) == (5, 3, 2)
    assert result.rejection_rate == 0.4
    assert result.max_retry_after_s == 1.0


def test_token_bucket_refill_is_exact() -> None:
    bucket = TokenBucket(1, 1)
    bucket.allow(0.0)
    for step in range(1, 10):
        assert not bucket.allow(step / 10).allowed
    assert bucket.allow(1.0) == Decision(1.0, True, 0.0, 0.0)


def test_token_bucket_decimal_refill_and_cap() -> None:
    bucket = TokenBucket(3, 10)
    simulate(bucket, [0.0, 0.0, 0.0])
    assert bucket.allow(0.3).remaining == 2.0
    assert bucket.allow(100.0).remaining == 2.0


def test_token_bucket_retry_after() -> None:
    bucket = TokenBucket(1, 10)
    bucket.allow(0.0)
    denied = bucket.allow(0.05)
    assert denied.retry_after_s == 0.05
    assert denied.remaining == 0.5
    assert bucket.allow(0.05 + denied.retry_after_s).allowed


@pytest.mark.parametrize("rate", [3, 7, 0.3])
def test_retry_after_is_sufficient_for_repeating_fractions(rate: float) -> None:
    bucket = TokenBucket(1, rate)
    bucket.allow(0.1)
    denied = bucket.allow(0.2)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(1 / rate - 0.1)
    assert bucket.allow(0.2 + denied.retry_after_s).allowed


def test_retry_after_at_large_timestamp() -> None:
    bucket = TokenBucket(1, 1)
    bucket.allow(1e18)
    denied = bucket.allow(1e18)
    assert denied.retry_after_s == 128.0
    assert bucket.allow(1e18 + 128.0).allowed


@pytest.mark.parametrize("start", [0.0, 1.5e308])
def test_unrepresentable_retry_is_infinite(start: float) -> None:
    rate = 5e-324 if start == 0.0 else 1e-308
    bucket = TokenBucket(1, rate)
    bucket.allow(start)
    assert bucket.allow(start).retry_after_s == math.inf


@pytest.mark.parametrize("factory", LIMITERS)
def test_size_below_one_never_admits(factory: type) -> None:
    decision = factory(0.999, 1).allow(0.0)
    assert not decision.allowed
    assert decision.retry_after_s == math.inf
    assert factory(1, 1).allow(0.0).allowed


def test_sliding_window_burst_and_weighted_decay() -> None:
    window = SlidingWindowCounter(2, 10)
    result = simulate(window, [0.0, 0.0, 0.0])
    assert [d.allowed for d in result.decisions] == [True, True, False]
    assert [d.remaining for d in result.decisions] == [1.0, 0.0, 0.0]
    assert result.decisions[2].retry_after_s == 15.0

    assert not window.allow(14.999).allowed
    assert window.allow(15.0) == Decision(15.0, True, 0.0, 0.0)


def test_sliding_window_retry_within_current_window() -> None:
    window = SlidingWindowCounter(2, 10)
    simulate(window, [0.0, 0.0, 15.0])
    assert window.allow(15.0).retry_after_s == 5.0
    assert window.allow(20.0).allowed


def test_sliding_window_limit_one_waits_two_boundaries() -> None:
    window = SlidingWindowCounter(1, 10)
    window.allow(3.0)
    assert window.allow(4.0).retry_after_s == 16.0
    assert not window.allow(19.999).allowed
    assert window.allow(20.0).allowed


def test_sliding_window_forgets_after_idle_windows() -> None:
    window = SlidingWindowCounter(2, 10)
    simulate(window, [0.0, 0.0])
    assert window.allow(20.0).remaining == 1.0


def test_sliding_window_negative_timestamps() -> None:
    window = SlidingWindowCounter(1, 10)
    assert window.allow(-5.0).allowed
    assert window.allow(-4.0).retry_after_s == 14.0


@pytest.mark.parametrize("factory", LIMITERS)
@pytest.mark.parametrize("bad", [0, -0.0, -1, math.inf, -math.inf, math.nan, 10**400])
def test_invalid_parameter_values(factory: type, bad: float) -> None:
    with pytest.raises(ValueError):
        factory(bad, 1)
    with pytest.raises(ValueError):
        factory(1, bad)


@pytest.mark.parametrize("factory", LIMITERS)
@pytest.mark.parametrize("bad", [None, "1", True, b"1"])
def test_wrong_parameter_types(factory: type, bad: object) -> None:
    for args in ((bad, 1), (1, bad)):
        with pytest.raises(RateLimitTypeError) as info:
            factory(*args)
        assert isinstance(info.value, TypeError)
        assert isinstance(info.value, ValueError)


@pytest.mark.parametrize("factory", LIMITERS)
def test_smallest_positive_parameters_are_accepted(factory: type) -> None:
    factory(5e-324, 5e-324)


@pytest.mark.parametrize("factory", LIMITERS)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 10**400, None, "0", True])
def test_invalid_timestamp(factory: type, bad: object) -> None:
    with pytest.raises(ValueError):
        factory(1, 1).allow(bad)


@pytest.mark.parametrize("factory", LIMITERS)
def test_decreasing_timestamp_leaves_state_unchanged(factory: type) -> None:
    limiter = factory(2, 1)
    limiter.allow(5.0)
    with pytest.raises(ValueError):
        limiter.allow(4.999)
    assert limiter.allow(5.0).allowed


@pytest.mark.parametrize("factory", LIMITERS)
@pytest.mark.parametrize(
    "trace",
    [[], (), [1.0, 0.5], [1.0, math.nan], [1.0, "2"], "12", b"12", bytearray(b"12"),
     {1.0}, {1.0: 2}, None, 1.0, iter([1.0])],
)
def test_invalid_trace_is_rejected_atomically(factory: type, trace: object) -> None:
    limiter = factory(1, 1)
    with pytest.raises(ValueError):
        simulate(limiter, trace)
    assert limiter.allow(0.0).allowed


def test_trace_must_follow_limiter_history() -> None:
    bucket = TokenBucket(1, 1)
    simulate(bucket, [5.0])
    with pytest.raises(ValueError):
        simulate(bucket, [4.0])
    result = simulate(bucket, (5, 6))
    assert [d.allowed for d in result.decisions] == [False, True]
    assert result.total == 2


def test_unsupported_limiter() -> None:
    with pytest.raises(RateLimitTypeError):
        simulate(object(), [0.0])


def test_all_admitted_stats() -> None:
    result = simulate(SlidingWindowCounter(5, 1), [0.0])
    assert result.rejected == 0
    assert result.rejection_rate == 0.0
    assert result.max_retry_after_s == 0.0
