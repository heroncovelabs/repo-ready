"""Tests for the token-bucket and sliding-window-counter simulators."""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready.rate_limit_sim_d24a6_018 import (
    ArgumentTypeError,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

WRONG_TYPES = [None, "1", True, Decimal("1"), Fraction(1), [1]]
NOT_POSITIVE_FINITE = [0, 0.0, -0.0, -5e-324, -1, math.inf, -math.inf, math.nan, 10**400]
NOT_FINITE = [math.inf, -math.inf, math.nan, 10**400]


def _limiters() -> list:
    return [TokenBucket(2, 1), SlidingWindowCounter(2, 10)]


def test_token_bucket_absorbs_burst_and_reports_stats() -> None:
    result = simulate(TokenBucket(3, 1), [0.0] * 5)
    assert [d.allowed for d in result.decisions] == [True, True, True, False, False]
    assert [d.remaining for d in result.decisions] == [2.0, 1.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert (result.total, result.allowed, result.rejected) == (5, 3, 2)
    assert result.rejection_rate == 0.4
    assert result.max_retry_after_s == 1.0
    assert result.longest_rejection_streak == 2


def test_streak_resets_after_an_allowed_request() -> None:
    result = simulate(TokenBucket(1, 1), (0, 0, 1, 1, 1))
    assert [d.allowed for d in result.decisions] == [True, False, True, False, False]
    assert result.longest_rejection_streak == 2
    assert result.rejected == 3


def test_token_bucket_refill_is_capped_at_capacity() -> None:
    bucket = TokenBucket(2, 1)
    simulate(bucket, [0, 0])
    assert bucket.allow(1000).remaining == 1.0


def test_token_bucket_refill_has_no_float_drift() -> None:
    result = simulate(TokenBucket(1, 10), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    assert result.rejected == 0


def test_token_bucket_partial_refill_and_retry() -> None:
    bucket = TokenBucket(1, 10)
    bucket.allow(0.0)
    denied = bucket.allow(0.05)
    assert not denied.allowed
    assert denied.remaining == 0.5
    assert denied.retry_after_s == pytest.approx(0.05)
    assert bucket.allow(0.05 + denied.retry_after_s).allowed


@pytest.mark.parametrize("start", [0.0, 0.7, 1_700_000_000.0, -12.3])
def test_retry_after_is_sufficient_for_repeating_fractions(start: float) -> None:
    bucket = TokenBucket(1, 3)
    bucket.allow(start)
    denied = bucket.allow(start)
    assert denied.retry_after_s == pytest.approx(1 / 3, abs=1e-6)
    assert bucket.allow(start + denied.retry_after_s).allowed


def test_capacity_around_one() -> None:
    assert TokenBucket(1, 1).allow(0).allowed
    for capacity in (0.999, 5e-324):
        decision = TokenBucket(capacity, 1).allow(0)
        assert not decision.allowed
        assert decision.retry_after_s is None
    result = simulate(TokenBucket(0.5, 1), [0, 1])
    assert result.rejection_rate == 1.0
    assert result.max_retry_after_s == 0.0


def test_unrepresentable_retry_is_infinite() -> None:
    bucket = TokenBucket(1, 5e-324)
    bucket.allow(0)
    assert bucket.allow(0).retry_after_s == math.inf


def test_sliding_window_burst_and_retry_into_next_window() -> None:
    limiter = SlidingWindowCounter(4, 10)
    result = simulate(limiter, [0.0] * 5)
    assert [d.allowed for d in result.decisions] == [True] * 4 + [False]
    assert [d.remaining for d in result.decisions] == [3.0, 2.0, 1.0, 0.0, 0.0]
    assert result.decisions[-1].retry_after_s == 12.5
    early = limiter.allow(12.4)
    assert not early.allowed
    assert early.retry_after_s == pytest.approx(0.1)
    assert early.remaining == pytest.approx(0.96)
    on_time = limiter.allow(12.5)
    assert on_time.allowed
    assert on_time.remaining == 0.0


def test_sliding_window_retry_within_current_window() -> None:
    limiter = SlidingWindowCounter(2, 10)
    simulate(limiter, [0, 0])
    assert limiter.allow(15).allowed
    denied = limiter.allow(15)
    assert denied.retry_after_s == 5.0
    assert limiter.allow(20).allowed


def test_sliding_window_limit_of_one_waits_two_windows() -> None:
    limiter = SlidingWindowCounter(1, 10)
    limiter.allow(0)
    assert limiter.allow(0).retry_after_s == 20.0
    assert not limiter.allow(10).allowed
    assert limiter.allow(20).allowed


def test_sliding_window_forgets_skipped_windows_and_handles_negative_time() -> None:
    limiter = SlidingWindowCounter(1, 10)
    assert limiter.allow(-25).allowed
    assert limiter.allow(-5).allowed
    assert limiter.allow(25).allowed


def test_sliding_window_limit_below_one() -> None:
    decision = SlidingWindowCounter(0.999, 1).allow(0)
    assert not decision.allowed
    assert decision.retry_after_s is None
    assert decision.remaining == 0.999


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("bad", NOT_POSITIVE_FINITE)
def test_constructor_rejects_bad_values(cls: type, bad: float) -> None:
    with pytest.raises(ValueError):
        cls(bad, 1)
    with pytest.raises(ValueError):
        cls(1, bad)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("bad", WRONG_TYPES)
def test_constructor_rejects_wrong_types(cls: type, bad: object) -> None:
    with pytest.raises(ArgumentTypeError):
        cls(bad, 1)
    with pytest.raises(ArgumentTypeError):
        cls(1, bad)


def test_smallest_positive_parameters_are_accepted() -> None:
    TokenBucket(5e-324, 5e-324)
    SlidingWindowCounter(5e-324, 5e-324)


def test_argument_type_error_is_value_and_type_error() -> None:
    assert issubclass(ArgumentTypeError, ValueError)
    assert issubclass(ArgumentTypeError, TypeError)


@pytest.mark.parametrize("bad", NOT_FINITE + WRONG_TYPES)
def test_allow_and_simulate_reject_bad_timestamps(bad: object) -> None:
    for limiter in _limiters():
        with pytest.raises(ValueError):
            limiter.allow(bad)
        with pytest.raises(ValueError):
            simulate(limiter, [0, bad])
        assert limiter.last_timestamp is None


def test_decreasing_timestamps_are_rejected_without_state_change() -> None:
    for limiter in _limiters():
        limiter.allow(5)
        with pytest.raises(ValueError):
            limiter.allow(math.nextafter(5.0, 0.0))
        with pytest.raises(ValueError):
            simulate(limiter, [4])
        with pytest.raises(ValueError):
            simulate(limiter, [6, 5])
        assert limiter.last_timestamp == 5.0
        assert limiter.allow(5).allowed


@pytest.mark.parametrize("bad", [None, 1.0, "12", b"12", bytearray(b"1"), {1.0}, iter([1.0])])
def test_simulate_rejects_non_sequences(bad: object) -> None:
    with pytest.raises(ArgumentTypeError):
        simulate(TokenBucket(1, 1), bad)


@pytest.mark.parametrize("bad", [[], ()])
def test_simulate_rejects_empty_trace(bad: object) -> None:
    with pytest.raises(ValueError):
        simulate(TokenBucket(1, 1), bad)


@pytest.mark.parametrize("bad", [None, "bucket", object()])
def test_simulate_rejects_bad_limiter(bad: object) -> None:
    with pytest.raises(ArgumentTypeError):
        simulate(bad, [0])
