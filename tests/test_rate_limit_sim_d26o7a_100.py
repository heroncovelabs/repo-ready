"""Tests for the deterministic rate-limit simulators."""

from __future__ import annotations

import math
import sys

import pytest

from repo_ready.rate_limit_sim_d26o7a_100 import (
    MAX_CAPACITY,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = (TokenBucket, SlidingWindowCounter)


def _summary(result):
    return [(d.allowed, d.retry_after_s, d.remaining) for d in result.decisions]


def test_token_bucket_absorbs_burst_and_reports_stats():
    result = simulate(TokenBucket(3, 1.0), [0.0, 0.0, 0.0, 0.0, 0.5, 1.0])

    assert _summary(result) == [
        (True, 0.0, 2),
        (True, 0.0, 1),
        (True, 0.0, 0),
        (False, 1.0, 0),
        (False, 0.5, 0),
        (True, 0.0, 0),
    ]
    assert [d.timestamp for d in result.decisions] == [0.0, 0.0, 0.0, 0.0, 0.5, 1.0]
    assert (result.total, result.allowed, result.rejected) == (6, 4, 2)
    assert result.rejection_rate == 2 / 6
    assert result.max_retry_after_s == 1.0


def test_token_bucket_refill_is_capped_at_capacity():
    result = simulate(TokenBucket(2, 1.0), [0.0, 100.0, 100.0, 100.0])

    assert [d.remaining for d in result.decisions] == [1, 1, 0, 0]
    assert [d.allowed for d in result.decisions] == [True, True, True, False]


def test_token_bucket_remaining_counts_whole_tokens():
    result = simulate(TokenBucket(5, 1.0), [0.0, 0.5])

    assert [d.remaining for d in result.decisions] == [4, 3]


def test_token_bucket_refill_does_not_drift():
    result = simulate(TokenBucket(1, 10.0), [i / 10 for i in range(50)])

    assert result.rejected == 0
    assert result.max_retry_after_s == 0.0
    assert result.rejection_rate == 0.0


def test_token_bucket_just_before_and_at_refill():
    bucket = TokenBucket(1, 10.0)
    bucket.request(0.0)
    early = bucket.request(0.09999999999999999)

    assert not early.allowed
    assert early.timestamp + early.retry_after_s == 0.1
    assert bucket.request(0.1).allowed


def test_retry_after_is_rounded_up_to_an_admitting_time():
    bucket = TokenBucket(1, 3.0)
    bucket.request(0.0)
    denied = bucket.request(0.0)

    assert denied.retry_after_s == 0.33333333333333337
    assert bucket.request(denied.retry_after_s).allowed


@pytest.mark.parametrize("start", [-1e9, -0.7, 0.0, 0.3, 1_700_000_000.123])
@pytest.mark.parametrize("make", [lambda: TokenBucket(2, 7.0), lambda: SlidingWindowCounter(3, 0.7)])
def test_request_after_retry_delay_is_admitted(make, start):
    limiter = make()
    now = start
    for _ in range(20):
        decision = limiter.request(now)
        if not decision.allowed:
            now = now + decision.retry_after_s
            assert limiter.request(now).allowed


def test_sliding_window_weights_previous_window():
    result = simulate(SlidingWindowCounter(2, 10.0), [0, 0, 0, 10, 15, 15, 20])

    assert _summary(result) == [
        (True, 0.0, 1),
        (True, 0.0, 0),
        (False, 15.0, 0),
        (False, 5.0, 0),
        (True, 0.0, 0),
        (False, 5.0, 0),
        (True, 0.0, 0),
    ]
    assert (result.allowed, result.rejected, result.max_retry_after_s) == (4, 3, 15.0)


def test_sliding_window_forgets_after_skipped_window():
    result = simulate(SlidingWindowCounter(2, 10.0), [0.0, 0.0, 25.0])

    assert result.decisions[-1].remaining == 1


def test_sliding_window_negative_timestamps():
    result = simulate(SlidingWindowCounter(1, 10.0), [-5.0, -5.0, 10.0])

    assert _summary(result) == [(True, 0.0, 0), (False, 15.0, 0), (True, 0.0, 0)]


def test_unrepresentable_wait_is_infinite():
    bucket = TokenBucket(1, 5e-324)
    bucket.request(0.0)
    assert bucket.request(0.0).retry_after_s == math.inf

    window = SlidingWindowCounter(1, sys.float_info.max)
    window.request(0.0)
    assert window.request(0.0).retry_after_s == math.inf


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("size", [1, MAX_CAPACITY])
def test_capacity_limits_accepted(cls, size):
    assert cls(size, 1.0).request(0.0).remaining == size - 1


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("size", [-1, 0, MAX_CAPACITY + 1])
def test_capacity_out_of_range(cls, size):
    with pytest.raises(ValueError):
        cls(size, 1.0)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("size", [None, True, 1.0, "1"])
def test_capacity_wrong_type(cls, size):
    with pytest.raises(TypeError):
        cls(size, 1.0)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("value", [0, 0.0, -5e-324, -1.0, math.inf, math.nan, 10**400, 2**53 + 1])
def test_invalid_rate_or_window(cls, value):
    with pytest.raises(ValueError):
        cls(1, value)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("value", [5e-324, sys.float_info.max, 2**53])
def test_extreme_rate_or_window_accepted(cls, value):
    assert cls(1, value).request(0.0).allowed


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("value", [None, True, "1", b"1"])
def test_rate_window_and_timestamp_wrong_type(cls, value):
    with pytest.raises(TypeError):
        cls(1, value)
    with pytest.raises(TypeError):
        cls(1, 1.0).request(value)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, 10**400, 2**53 + 1])
def test_invalid_timestamp(cls, value):
    with pytest.raises(ValueError):
        cls(1, 1.0).request(value)


@pytest.mark.parametrize("cls", LIMITERS)
def test_backwards_timestamp_leaves_state_unchanged(cls):
    limiter = cls(2, 1.0)
    limiter.request(5.0)

    with pytest.raises(ValueError):
        limiter.request(math.nextafter(5.0, 0.0))
    with pytest.raises(ValueError):
        simulate(limiter, [4.0])

    assert limiter.last_timestamp == 5.0
    assert limiter.request(5.0).remaining == 0


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("trace", [[], (), [1.0, 0.5], [0.0, math.nan]])
def test_invalid_trace_values(cls, trace):
    limiter = cls(1, 1.0)
    with pytest.raises(ValueError):
        simulate(limiter, trace)
    assert limiter.last_timestamp is None


@pytest.mark.parametrize(
    "trace", [None, 1.0, "", "01", b"01", bytearray(b"01"), {0.0}, {0.0: 1}, [0.0, "1"]]
)
def test_invalid_trace_types(trace):
    limiter = TokenBucket(1, 1.0)
    with pytest.raises(TypeError):
        simulate(limiter, trace)
    assert limiter.last_timestamp is None


@pytest.mark.parametrize("limiter", [None, object(), TokenBucket])
def test_invalid_limiter(limiter):
    with pytest.raises(TypeError):
        simulate(limiter, [0.0])


def test_properties():
    bucket = TokenBucket(3, 2)
    window = SlidingWindowCounter(4, 5)

    assert (bucket.capacity, bucket.refill_rate, bucket.last_timestamp) == (3, 2.0, None)
    assert (window.limit, window.window_s, window.last_timestamp) == (4, 5.0, None)
