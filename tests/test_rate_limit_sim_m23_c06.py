import math
from fractions import Fraction

import pytest

from repo_ready.rate_limit_sim_m23_c06 import (
    RateLimitTypeError,
    RejectionStats,
    SlidingWindowCounter,
    TokenBucket,
)

LIMITERS = [TokenBucket, SlidingWindowCounter]


def _column(result, name):
    return [getattr(d, name) for d in result.decisions]


def test_bucket_absorbs_burst_then_rejects():
    result = TokenBucket(3, 1).simulate([0.0, 0.0, 0.0, 0.0])
    assert _column(result, "allowed") == [True, True, True, False]
    assert _column(result, "remaining") == [2.0, 1.0, 0.0, 0.0]
    assert _column(result, "retry_after_s") == [0.0, 0.0, 0.0, 1.0]
    assert _column(result, "timestamp") == [0.0] * 4


def test_bucket_refill_is_precise():
    bucket = TokenBucket(1, 10)
    assert bucket.allow(0.2).allowed
    early = bucket.allow(0.25)
    assert (early.allowed, early.remaining, early.retry_after_s) == (False, 0.5, 0.05)
    assert bucket.allow(0.3).allowed


def test_bucket_refill_is_capped_at_capacity():
    bucket = TokenBucket(5, 2)
    bucket.simulate([0.0] * 5)
    assert bucket.allow(100.0).remaining == 4.0


def test_bucket_retry_after_is_rounded_up():
    bucket = TokenBucket(1, 3)
    retry = bucket.simulate([0.0, 0.0]).decisions[1].retry_after_s
    assert Fraction(repr(retry)) >= Fraction(1, 3)
    assert retry == pytest.approx(1 / 3)
    assert bucket.allow(retry).allowed


def test_stats():
    result = TokenBucket(1, 1).simulate((0.0, 0.0, 0.5))
    assert result.stats == RejectionStats(3, 1, 2, 2 / 3, 1.0, 0.0)


def test_stats_without_rejections():
    result = TokenBucket(1, 1).simulate(t for t in [0, 1])
    assert result.stats == RejectionStats(2, 2, 0, 0.0, 0.0, None)


def test_window_burst_and_retry_in_next_window():
    window = SlidingWindowCounter(2, 10)
    result = window.simulate([0.0, 0.0, 0.0])
    assert _column(result, "allowed") == [True, True, False]
    assert _column(result, "remaining") == [1.0, 0.0, 0.0]
    assert result.decisions[2].retry_after_s == 15.0
    assert not window.allow(14.999).allowed
    at_retry = window.allow(15.0)
    assert (at_retry.allowed, at_retry.remaining) == (True, 0.0)


def test_window_retry_within_current_window():
    window = SlidingWindowCounter(4, 10)
    window.simulate([0.0] * 4)
    result = window.simulate([15.0, 15.0, 15.0])
    assert _column(result, "allowed") == [True, True, False]
    assert _column(result, "remaining") == [1.0, 0.0, 0.0]
    assert result.decisions[2].retry_after_s == 2.5
    assert window.allow(17.5).allowed


def test_window_retry_at_next_boundary():
    window = SlidingWindowCounter(2, 10)
    window.allow(0.0)
    result = window.simulate([10.0, 10.0])
    assert _column(result, "allowed") == [True, False]
    assert result.decisions[1].retry_after_s == 10.0
    assert window.allow(20.0).allowed


def test_window_forgets_skipped_windows():
    window = SlidingWindowCounter(2, 10)
    window.simulate([0.0, 0.0])
    assert window.allow(25.0).remaining == 1.0


def test_window_negative_timestamps():
    result = SlidingWindowCounter(1, 10).simulate([-5, -5])
    assert _column(result, "allowed") == [True, False]
    assert result.decisions[1].retry_after_s == 15.0


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("size", [5e-324, 0.999])
def test_below_one_unit_is_never_allowed(cls, size):
    decision = cls(size, 1).allow(0.0)
    assert not decision.allowed
    assert decision.retry_after_s == math.inf


@pytest.mark.parametrize("cls", LIMITERS)
def test_exactly_one_unit_is_allowed(cls):
    assert cls(1, 1).allow(0.0).allowed


def test_unrepresentably_long_wait_is_infinite():
    result = TokenBucket(1, 5e-324).simulate([0.0, 0.0])
    assert result.decisions[1].retry_after_s == math.inf


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [0, -0.0, -5e-324, -1, math.nan, math.inf, -math.inf, 10**400])
def test_invalid_parameter_values(cls, bad):
    with pytest.raises(ValueError):
        cls(bad, 1)
    with pytest.raises(ValueError):
        cls(1, bad)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [None, "1", True, 1j])
def test_wrong_parameter_types(cls, bad):
    for args in [(bad, 1), (1, bad)]:
        with pytest.raises(RateLimitTypeError):
            cls(*args)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (math.nan, ValueError),
        (math.inf, ValueError),
        (10**400, ValueError),
        (None, RateLimitTypeError),
        ("1", RateLimitTypeError),
        (False, RateLimitTypeError),
    ],
)
def test_invalid_timestamps(cls, bad, error):
    with pytest.raises(error):
        cls(1, 1).allow(bad)
    with pytest.raises(error):
        cls(1, 1).simulate([0.0, bad])


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("bad", [None, 1.0, "12", b"12", bytearray(b"1"), {1.0: 2}, {1.0}])
def test_wrong_trace_types(cls, bad):
    with pytest.raises(RateLimitTypeError):
        cls(1, 1).simulate(bad)


@pytest.mark.parametrize("cls", LIMITERS)
@pytest.mark.parametrize("trace", [[], [1.0, 0.5]])
def test_empty_or_decreasing_trace(cls, trace):
    with pytest.raises(ValueError):
        cls(1, 1).simulate(trace)


@pytest.mark.parametrize("cls", LIMITERS)
def test_rejected_input_leaves_state_unchanged(cls):
    limiter = cls(2, 1)
    limiter.allow(5.0)
    with pytest.raises(ValueError):
        limiter.allow(4.999)
    with pytest.raises(ValueError):
        limiter.simulate([5.0, 6.0, 5.5])
    with pytest.raises(ValueError):
        limiter.simulate([4.0])
    decision = limiter.allow(5.0)
    assert (decision.allowed, decision.remaining) == (True, 0.0)
