from __future__ import annotations

import math
from fractions import Fraction

import pytest

from repo_ready.rate_limit_sim_m23_b06 import (
    MAX_CAPACITY,
    MAX_RATE,
    MAX_TIMESTAMP,
    MAX_WINDOW_S,
    MIN_RATE,
    MIN_WINDOW_S,
    SlidingWindowCounter,
    TokenBucket,
)


def _allowed(report):
    return [d.allowed for d in report.decisions]


def _limiters():
    return [TokenBucket(2, 1.0), SlidingWindowCounter(2, 10.0)]


def test_token_bucket_absorbs_burst_and_reports_stats():
    report = TokenBucket(3, 1.0).simulate([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert _allowed(report) == [True, True, True, False, False, True]
    assert [d.remaining for d in report.decisions] == [2.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in report.decisions] == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    assert (report.total, report.allowed, report.rejected) == (6, 4, 2)
    assert report.rejection_rate == pytest.approx(1 / 3)
    assert report.first_rejected_index == 3
    assert report.longest_rejection_streak == 2
    assert report.max_retry_after_s == 1.0


def test_no_rejections_and_to_dict():
    report = TokenBucket(1, 1).simulate([5])
    assert report.to_dict() == {
        "decisions": [{"timestamp": 5.0, "allowed": True, "retry_after_s": 0.0, "remaining": 0.0}],
        "total": 1,
        "allowed": 1,
        "rejected": 0,
        "rejection_rate": 0.0,
        "first_rejected_index": None,
        "longest_rejection_streak": 0,
        "max_retry_after_s": 0.0,
    }


def test_token_bucket_refill_is_capped_at_capacity():
    report = TokenBucket(2, 1.0).simulate([0, 0, 100, 100, 100])
    assert _allowed(report) == [True, True, True, True, False]


def test_token_bucket_refill_is_exact_for_decimal_steps():
    report = TokenBucket(1, 10.0).simulate([0.0, 0.1, 0.2, 0.3, 0.39999])
    assert _allowed(report) == [True, True, True, True, False]
    assert report.decisions[-1].remaining == pytest.approx(0.9999)
    assert report.decisions[-1].retry_after_s == pytest.approx(0.00001)


def test_token_bucket_retry_after_is_never_understated():
    bucket = TokenBucket(1, 3.0)
    bucket.allow(0.0)
    retry = bucket.allow(0.0).retry_after_s
    assert retry == pytest.approx(1 / 3)
    assert Fraction(repr(retry)) >= Fraction(1, 3)
    assert bucket.allow(retry).allowed


def test_sliding_window_full_current_window():
    report = SlidingWindowCounter(2, 10.0).simulate([0, 0, 0, 10, 14.999, 15])
    assert _allowed(report) == [True, True, False, False, False, True]
    assert [d.remaining for d in report.decisions][:4] == [1.0, 0.0, 0.0, 0.0]
    assert report.decisions[2].retry_after_s == 15.0
    assert report.decisions[3].retry_after_s == 5.0
    assert report.decisions[4].retry_after_s == pytest.approx(0.001)
    assert report.decisions[5].remaining == 0.0


def test_sliding_window_previous_window_decay():
    report = SlidingWindowCounter(4, 10.0).simulate([0, 0, 0, 0, 15, 15, 15, 17.5])
    assert _allowed(report) == [True] * 6 + [False, True]
    assert report.decisions[4].remaining == 1.0
    assert report.decisions[6].retry_after_s == 2.5


def test_sliding_window_limit_one_waits_two_windows():
    report = SlidingWindowCounter(1, 10.0).simulate([3, 3, 20])
    assert _allowed(report) == [True, False, True]
    assert report.decisions[1].retry_after_s == 17.0


def test_sliding_window_negative_time_and_idle_reset():
    report = SlidingWindowCounter(1, 10.0).simulate([-1, 0, 35])
    assert _allowed(report) == [True, False, True]
    assert report.decisions[1].retry_after_s == 10.0


@pytest.mark.parametrize("limiter", _limiters())
def test_simulate_ignores_and_preserves_live_state(limiter):
    limiter.allow(100)
    limiter.allow(100)
    first = limiter.simulate(iter([0, 0]))
    assert _allowed(first) == [True, True]
    assert limiter.simulate((0, 0)) == first
    assert not limiter.allow(100).allowed


@pytest.mark.parametrize("limiter", _limiters())
def test_allow_rejects_earlier_timestamp_without_changing_state(limiter):
    limiter.allow(5)
    with pytest.raises(ValueError):
        limiter.allow(4.999)
    assert limiter.allow(5).allowed


@pytest.mark.parametrize("limiter", _limiters())
@pytest.mark.parametrize(
    "value",
    [
        math.nan,
        math.inf,
        -math.inf,
        10**400,
        math.nextafter(MAX_TIMESTAMP, math.inf),
        math.nextafter(-MAX_TIMESTAMP, -math.inf),
    ],
)
def test_bad_timestamp_values(limiter, value):
    with pytest.raises(ValueError):
        limiter.allow(value)
    with pytest.raises(ValueError):
        limiter.simulate([value])


@pytest.mark.parametrize("limiter", _limiters())
@pytest.mark.parametrize("value", [None, "1", True, 1j])
def test_bad_timestamp_types(limiter, value):
    with pytest.raises(TypeError):
        limiter.allow(value)
    with pytest.raises(TypeError):
        limiter.simulate([value])


@pytest.mark.parametrize("limiter", _limiters())
def test_timestamp_limits_are_inclusive(limiter):
    assert limiter.simulate([-MAX_TIMESTAMP, MAX_TIMESTAMP]).allowed == 2


@pytest.mark.parametrize("trace", [None, 1.0, "12", b"12", bytearray(b"1"), {1.0}, {1.0: 2}])
def test_bad_trace_containers(trace):
    with pytest.raises(TypeError):
        TokenBucket(1, 1.0).simulate(trace)


@pytest.mark.parametrize("trace", [[], iter([]), [1.0, 0.5]])
def test_empty_or_decreasing_trace(trace):
    with pytest.raises(ValueError):
        SlidingWindowCounter(1, 1.0).simulate(trace)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("count", [0, -1, MAX_CAPACITY + 1])
def test_count_out_of_range(cls, count):
    with pytest.raises(ValueError):
        cls(count, 1.0)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("count", [None, 1.5, 2.0, "2", True])
def test_count_wrong_type(cls, count):
    with pytest.raises(TypeError):
        cls(count, 1.0)


@pytest.mark.parametrize(
    ("cls", "low", "high"),
    [
        (TokenBucket, MIN_RATE, MAX_RATE),
        (SlidingWindowCounter, MIN_WINDOW_S, MAX_WINDOW_S),
    ],
)
def test_rate_and_window_limits(cls, low, high):
    for count in (1, MAX_CAPACITY):
        for value in (low, high):
            assert cls(count, value).allow(0).allowed
    bad = [0, -1.0, math.nan, math.inf, math.nextafter(low, 0), math.nextafter(high, math.inf)]
    for value in bad:
        with pytest.raises(ValueError):
            cls(1, value)
    for value in (None, "1", True):
        with pytest.raises(TypeError):
            cls(1, value)


def test_slowest_rate_has_finite_retry():
    report = TokenBucket(1, MIN_RATE).simulate([0, 0])
    assert report.max_retry_after_s == pytest.approx(1 / MIN_RATE)
