"""Tests for the token-bucket and sliding-window-counter simulators."""

from __future__ import annotations

import math
import sys

import pytest

from repo_ready.rate_limit_sim_m23_d06 import (
    MAX_CAPACITY,
    Decision,
    InvalidTypeError,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

WRONG_TYPES = [None, "1", True, [1], 1j]
NON_FINITE = [math.nan, math.inf, -math.inf, 10**400]


def _limiters():
    return [TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)]


def test_token_bucket_absorbs_burst_then_rejects():
    result = simulate(TokenBucket(2.0, 3), [0.0] * 4)

    assert result.decisions == (
        Decision(0.0, True, 0.0, 2.0),
        Decision(0.0, True, 0.0, 1.0),
        Decision(0.0, True, 0.0, 0.0),
        Decision(0.0, False, 0.5, 0.0),
    )
    assert (result.total, result.allowed, result.rejected) == (4, 3, 1)
    assert result.rejection_rate == 0.25
    assert result.max_retry_after_s == 0.5
    assert result.first_rejected_at == 0.0


def test_token_bucket_partial_refill_and_cap():
    bucket = TokenBucket(2.0, 3)
    simulate(bucket, [0.0] * 3)

    assert bucket.allow(0.25) == Decision(0.25, False, 0.25, 0.5)
    assert bucket.allow(0.5) == Decision(0.5, True, 0.0, 0.0)
    assert bucket.allow(100.0) == Decision(100.0, True, 0.0, 2.0)


def test_token_bucket_small_refills_do_not_drift():
    result = simulate(TokenBucket(1, 1), [i / 8 for i in range(9)])

    assert [d.allowed for d in result.decisions] == [True] + [False] * 7 + [True]
    assert [d.remaining for d in result.decisions[1:8]] == [i / 8 for i in range(1, 8)]
    assert [d.retry_after_s for d in result.decisions[1:8]] == [1 - i / 8 for i in range(1, 8)]
    assert result.max_retry_after_s == 0.875
    assert result.first_rejected_at == 0.125


def test_sliding_window_burst_and_weighted_previous_window():
    result = simulate(SlidingWindowCounter(4, 8.0), [0, 0, 0, 0, 0, 8, 10, 10, 12])

    assert [d.allowed for d in result.decisions] == [
        True, True, True, True, False, False, True, False, True,
    ]
    assert [d.remaining for d in result.decisions] == [3, 2, 1, 0, 0, 0, 0, 0, 0]
    assert [d.retry_after_s for d in result.decisions] == [0, 0, 0, 0, 10, 2, 0, 2, 0]
    assert result.rejected == 3
    assert result.rejection_rate == pytest.approx(1 / 3)
    assert result.max_retry_after_s == 10.0


def test_sliding_window_retry_at_next_boundary():
    limiter = SlidingWindowCounter(2, 8.0)
    simulate(limiter, [0, 0, 12])

    assert limiter.allow(12) == Decision(12.0, False, 4.0, 0.0)
    assert limiter.allow(16).allowed


def test_sliding_window_single_quota_and_fractional_remaining():
    limiter = SlidingWindowCounter(1, 8.0)
    assert limiter.allow(0).allowed
    assert limiter.allow(1) == Decision(1.0, False, 15.0, 0.0)
    assert limiter.allow(12) == Decision(12.0, False, 4.0, 0.5)


def test_sliding_window_forgets_after_a_skipped_window():
    limiter = SlidingWindowCounter(4, 8.0)
    simulate(limiter, [0, 0, 0, 0])

    assert limiter.allow(16).remaining == 3.0


def test_sliding_window_negative_timestamps():
    limiter = SlidingWindowCounter(1, 8.0)
    assert limiter.allow(-1).allowed
    assert limiter.allow(-1) == Decision(-1.0, False, 9.0, 0.0)
    assert limiter.allow(8).allowed


@pytest.mark.parametrize("start", [0.0, 0.1, 1e9 + 0.3, -12345.678])
@pytest.mark.parametrize(
    "factory",
    [
        lambda: TokenBucket(3.0, 1),
        lambda: TokenBucket(0.7, 2),
        lambda: SlidingWindowCounter(3, 0.7),
        lambda: SlidingWindowCounter(1, 0.1),
    ],
)
def test_waiting_retry_after_is_enough(factory, start):
    limiter = factory()
    decision = limiter.allow(start)
    while decision.allowed:
        decision = limiter.allow(start)

    assert decision.retry_after_s > 0
    assert limiter.allow(start + decision.retry_after_s).allowed


def test_unrepresentable_retry_is_infinite():
    bucket = TokenBucket(5e-324, 1)
    bucket.allow(0)
    window = SlidingWindowCounter(1, sys.float_info.max)
    window.allow(0)

    assert bucket.allow(0).retry_after_s == math.inf
    assert window.allow(0).retry_after_s == math.inf


def test_no_rejections_stats():
    result = simulate(TokenBucket(1.0, 2), (0.0,))

    assert (result.total, result.allowed, result.rejected) == (1, 1, 0)
    assert result.rejection_rate == 0.0
    assert result.max_retry_after_s == 0.0
    assert result.first_rejected_at is None


@pytest.mark.parametrize("value", WRONG_TYPES)
def test_wrong_argument_types(value):
    with pytest.raises(InvalidTypeError):
        TokenBucket(value, 1)
    with pytest.raises(InvalidTypeError):
        TokenBucket(1.0, value)
    with pytest.raises(InvalidTypeError):
        SlidingWindowCounter(value, 1.0)
    with pytest.raises(InvalidTypeError):
        SlidingWindowCounter(1, value)
    for limiter in _limiters():
        with pytest.raises(InvalidTypeError):
            limiter.allow(value)
        with pytest.raises(InvalidTypeError):
            simulate(limiter, [0.0, value])


def test_invalid_type_error_is_type_and_value_error():
    assert issubclass(InvalidTypeError, TypeError)
    assert issubclass(InvalidTypeError, ValueError)


@pytest.mark.parametrize("value", [0, 0.0, -0.0, -1, -5e-324, *NON_FINITE])
def test_rate_and_window_must_be_positive_and_finite(value):
    with pytest.raises(ValueError):
        TokenBucket(value, 1)
    with pytest.raises(ValueError):
        SlidingWindowCounter(1, value)


@pytest.mark.parametrize("value", [5e-324, sys.float_info.max])
def test_extreme_rate_and_window_are_accepted(value):
    assert TokenBucket(value, 1).allow(0).allowed
    assert SlidingWindowCounter(1, value).allow(0).allowed


@pytest.mark.parametrize("value", [0, -1, MAX_CAPACITY + 1])
def test_capacity_out_of_range(value):
    with pytest.raises(ValueError):
        TokenBucket(1.0, value)
    with pytest.raises(ValueError):
        SlidingWindowCounter(value, 1.0)


@pytest.mark.parametrize("value", [1, MAX_CAPACITY])
def test_capacity_limits_are_accepted(value):
    assert TokenBucket(1.0, value).allow(0).remaining == value - 1
    assert SlidingWindowCounter(value, 1.0).allow(0).remaining == value - 1


def test_fractional_capacity_is_a_type_error():
    with pytest.raises(InvalidTypeError):
        TokenBucket(1.0, 1.5)
    with pytest.raises(InvalidTypeError):
        SlidingWindowCounter(1.5, 1.0)


@pytest.mark.parametrize("value", NON_FINITE)
def test_non_finite_timestamps(value):
    for limiter in _limiters():
        with pytest.raises(ValueError):
            limiter.allow(value)
        with pytest.raises(ValueError):
            simulate(limiter, [value])


@pytest.mark.parametrize("index", [0, 1])
def test_decreasing_timestamps_leave_limiter_unchanged(index):
    limiter = _limiters()[index]
    limiter.allow(5.0)

    with pytest.raises(ValueError):
        limiter.allow(math.nextafter(5.0, 0.0))
    with pytest.raises(ValueError):
        simulate(limiter, [4.0])
    with pytest.raises(ValueError):
        simulate(limiter, [100.0, 99.0])

    assert not limiter.allow(5.0).allowed


@pytest.mark.parametrize("trace", [[], ()])
def test_empty_trace_is_rejected(trace):
    with pytest.raises(ValueError):
        simulate(TokenBucket(1.0, 1), trace)


@pytest.mark.parametrize("trace", [None, 1.0, "12", b"12", bytearray(b"1"), {1.0}, iter([1.0])])
def test_trace_must_be_a_sequence(trace):
    with pytest.raises(InvalidTypeError):
        simulate(TokenBucket(1.0, 1), trace)


@pytest.mark.parametrize("limiter", [None, object(), TokenBucket])
def test_limiter_type_is_checked(limiter):
    with pytest.raises(InvalidTypeError):
        simulate(limiter, [0.0])
