from __future__ import annotations

import math
from decimal import Decimal

import pytest

from repo_ready.rate_limit_sim_d27o9a_060 import (
    RateLimitTypeError,
    SlidingWindowCounter,
    TokenBucket,
)

LIMITERS = [TokenBucket, SlidingWindowCounter]


def _column(result, name):
    return [getattr(decision, name) for decision in result.decisions]


def test_token_bucket_absorbs_burst_and_reports_stats():
    result = TokenBucket(3, 1.0).simulate([0.0] * 5)

    assert _column(result, "allowed") == [True, True, True, False, False]
    assert _column(result, "remaining") == [2.0, 1.0, 0.0, 0.0, 0.0]
    assert _column(result, "retry_after_s") == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert result.total_requests == 5
    assert result.allowed_requests == 3
    assert result.rejected_requests == 2
    assert result.rejection_rate == pytest.approx(0.4)
    assert result.max_retry_after_s == 1.0
    assert result.longest_rejection_streak == 2


def test_token_bucket_refill_is_capped_at_capacity():
    bucket = TokenBucket(2, 1)
    bucket.simulate([0, 0])

    assert bucket.allow(100.0).remaining == 1.0


def test_token_bucket_refill_has_no_accumulated_error():
    bucket = TokenBucket(1, 1.0)
    assert bucket.allow(0.0).allowed
    for step in range(1, 10):
        decision = bucket.allow(step / 10)
        assert not decision.allowed
        assert decision.remaining == step / 10

    assert bucket.allow(1.0).allowed


def test_token_bucket_reads_decimal_timestamps_exactly():
    result = TokenBucket(1, 10).simulate([0.2, 0.3])

    assert _column(result, "allowed") == [True, True]


def test_token_bucket_retry_after_partial_refill():
    bucket = TokenBucket(1, 10)
    bucket.allow(0.0)
    denied = bucket.allow(0.04)

    assert denied.retry_after_s == pytest.approx(0.06)
    assert denied.remaining == pytest.approx(0.4)
    assert bucket.allow(0.04 + denied.retry_after_s).allowed


def test_token_bucket_retry_after_non_terminating_fraction_is_sufficient():
    bucket = TokenBucket(1, 3)
    bucket.allow(0.0)
    retry = bucket.allow(0.0).retry_after_s

    assert retry == pytest.approx(1 / 3)
    assert bucket.allow(retry).allowed


def test_sliding_window_burst_and_next_window_retry():
    limiter = SlidingWindowCounter(4, 10.0)
    result = limiter.simulate([0.0] * 5)

    assert _column(result, "allowed") == [True] * 4 + [False]
    assert _column(result, "remaining") == [3.0, 2.0, 1.0, 0.0, 0.0]
    assert result.decisions[-1].retry_after_s == 12.5
    early = limiter.allow(12.4)
    assert not early.allowed
    assert early.retry_after_s == pytest.approx(0.1)
    assert limiter.allow(12.5).allowed


def test_sliding_window_retry_within_current_window():
    limiter = SlidingWindowCounter(4, 10)
    limiter.simulate([0, 0, 0, 0])
    result = limiter.simulate([15, 15, 15])

    assert _column(result, "allowed") == [True, True, False]
    assert _column(result, "remaining") == [1.0, 0.0, 0.0]
    assert result.decisions[-1].retry_after_s == 2.5
    assert result.total_requests == 3
    assert limiter.allow(17.5).allowed


def test_sliding_window_limit_of_exactly_one():
    result = SlidingWindowCounter(1, 10).simulate([0, 0, 10, 20])

    assert _column(result, "allowed") == [True, False, False, True]
    assert _column(result, "retry_after_s") == [0.0, 20.0, 10.0, 0.0]


def test_sliding_window_forgets_after_idle_windows():
    limiter = SlidingWindowCounter(2, 1)
    limiter.simulate([0, 0])

    assert limiter.allow(5).remaining == 1.0


def test_negative_timestamps_are_supported():
    result = SlidingWindowCounter(1, 10).simulate([-5, -5])

    assert result.decisions[1].retry_after_s == 15.0


@pytest.mark.parametrize("cls", LIMITERS)
def test_capacity_below_one_never_admits(cls):
    decision = cls(0.999, 1).allow(0)

    assert not decision.allowed
    assert decision.retry_after_s == math.inf
    assert decision.remaining == pytest.approx(0.999)
    assert cls(1, 1).allow(0).allowed


@pytest.mark.parametrize("limiter", [TokenBucket(1, 5e-324), SlidingWindowCounter(1, 1e308)])
def test_unrepresentable_retry_time_is_infinite(limiter):
    assert limiter.simulate([0, 0]).max_retry_after_s == math.inf


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [0, -0.0, -1, -5e-324, math.inf, -math.inf, math.nan, 10**400])
def test_out_of_range_parameters(cls, bad):
    with pytest.raises(ValueError):
        cls(bad, 1)
    with pytest.raises(ValueError):
        cls(1, bad)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [None, True, "1", "", Decimal("1"), [1]])
def test_wrong_parameter_types(cls, bad):
    with pytest.raises(RateLimitTypeError):
        cls(bad, 1)
    with pytest.raises(RateLimitTypeError):
        cls(1, bad)


@pytest.mark.parametrize("cls", LIMITERS)
def test_smallest_positive_parameters_are_accepted(cls):
    assert not cls(5e-324, 1).allow(0).allowed
    assert cls(1, 5e-324).allow(0).allowed


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (None, RateLimitTypeError),
        ("0", RateLimitTypeError),
        (False, RateLimitTypeError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        (10**400, ValueError),
    ],
)
def test_invalid_timestamp(cls, bad, error):
    with pytest.raises(error):
        cls(1, 1).allow(bad)
    with pytest.raises(error):
        cls(1, 1).simulate([0, bad])


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [None, 1.0, "12", b"12", bytearray(b"1"), {1.0: 2}, {1.0}])
def test_invalid_trace_container(cls, bad):
    with pytest.raises(RateLimitTypeError):
        cls(1, 1).simulate(bad)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("empty", [[], (), iter([])])
def test_empty_trace_is_rejected(cls, empty):
    with pytest.raises(ValueError):
        cls(1, 1).simulate(empty)


@pytest.mark.parametrize("cls", LIMITERS)
def test_non_monotonic_input_fails_without_changing_state(cls):
    limiter = cls(1, 1)
    with pytest.raises(ValueError):
        limiter.simulate([5, 4.999])
    assert limiter.allow(3).allowed
    with pytest.raises(ValueError):
        limiter.allow(2.999)
    with pytest.raises(ValueError):
        limiter.simulate([2])
    assert not limiter.allow(3).allowed


@pytest.mark.parametrize("cls", LIMITERS)
def test_generator_trace_is_deterministic(cls):
    first = cls(2, 1).simulate(t / 4 for t in range(20))
    second = cls(2, 1).simulate([t / 4 for t in range(20)])

    assert first == second
