"""Tests for the deterministic rate-limit simulators."""

from __future__ import annotations

import math

import pytest

from repo_ready import rate_limit_sim_d24e1_081 as sim
from repo_ready.rate_limit_sim_d24e1_081 import (
    InvalidTypeError,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


def _flags(result: sim.SimulationResult) -> list[bool]:
    return [decision.allowed for decision in result.decisions]


def test_token_bucket_absorbs_burst_and_reports_stats() -> None:
    result = simulate(TokenBucket(3, 1.0), [0.0, 0.0, 0.0, 0.0, 0.5, 1.0])

    assert _flags(result) == [True, True, True, False, False, True]
    assert [d.remaining for d in result.decisions] == [2.0, 1.0, 0.0, 0.0, 0.5, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 0.0, 0.0, 1.0, 0.5, 0.0]
    assert [d.timestamp for d in result.decisions] == [0.0, 0.0, 0.0, 0.0, 0.5, 1.0]
    assert (result.total, result.allowed, result.rejected) == (6, 4, 2)
    assert result.rejection_rate == pytest.approx(1 / 3)
    assert result.total_retry_after_s == 1.5
    assert result.max_retry_after_s == 1.0


def test_token_bucket_refill_is_capped_at_capacity() -> None:
    result = simulate(TokenBucket(2, 1.0), [0.0, 100.0, 100.0, 100.0])

    assert _flags(result) == [True, True, True, False]


def test_token_bucket_refill_does_not_drift() -> None:
    result = simulate(TokenBucket(1, 1.0), [i / 10 for i in range(11)])

    assert _flags(result) == [True] + [False] * 9 + [True]


def test_decimal_timestamps_refill_exactly() -> None:
    assert _flags(simulate(TokenBucket(1, 10.0), [0.2, 0.3])) == [True, True]
    assert _flags(simulate(TokenBucket(1, 1), [0.2, 1.2])) == [True, True]


@pytest.mark.parametrize("start", [0.0, 0.7, 1_000_000.1, -5.5])
def test_retry_after_is_sufficient_and_tight(start: float) -> None:
    bucket = TokenBucket(1, 3.0)
    bucket.allow(start)
    denied = bucket.allow(start)

    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(1 / 3)
    assert not bucket.allow(start + denied.retry_after_s - 1e-6).allowed
    assert bucket.allow(start + denied.retry_after_s).allowed


def test_sliding_window_full_current_window() -> None:
    result = simulate(SlidingWindowCounter(2, 10.0), [0.0, 1.0, 2.0, 10.0, 15.0])

    assert _flags(result) == [True, True, False, False, True]
    assert [d.remaining for d in result.decisions] == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 0.0, 13.0, 5.0, 0.0]
    assert (result.allowed, result.rejected) == (3, 2)


def test_sliding_window_previous_window_decay() -> None:
    result = simulate(SlidingWindowCounter(4, 10.0), [0.0] * 4 + [15.0] * 3 + [17.5])

    assert _flags(result) == [True] * 6 + [False, True]
    assert [d.remaining for d in result.decisions[4:6]] == [1.0, 0.0]
    assert result.decisions[6].retry_after_s == 2.5


def test_sliding_window_limit_one_boundary() -> None:
    limiter = SlidingWindowCounter(1, 10.0)
    limiter.allow(3.0)

    assert limiter.allow(4.0).retry_after_s == 16.0
    assert not limiter.allow(19.999).allowed
    assert limiter.allow(20.0).allowed


def test_sliding_window_forgets_after_idle_windows() -> None:
    result = simulate(SlidingWindowCounter(2, 10.0), [0.0, 0.0, 25.0, 25.0, 25.0])

    assert _flags(result) == [True, True, True, True, False]


def test_sliding_window_negative_timestamps() -> None:
    result = simulate(SlidingWindowCounter(1, 10.0), [-5.0, -4.0])

    assert result.decisions[1].retry_after_s == 14.0


def test_no_rejections_gives_zero_stats() -> None:
    result = simulate(TokenBucket(1, 1.0), (0,))

    assert (result.rejected, result.rejection_rate) == (0, 0.0)
    assert (result.total_retry_after_s, result.max_retry_after_s) == (0.0, 0.0)


def test_later_trace_continues_state() -> None:
    bucket = TokenBucket(1, 1.0)
    simulate(bucket, [5.0])

    assert _flags(simulate(bucket, [5.0])) == [False]
    with pytest.raises(ValueError):
        simulate(bucket, [4.0])


@pytest.mark.parametrize("factory", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("bad", [0, -1, sim.MAX_CAPACITY + 1])
def test_capacity_out_of_range(factory: type, bad: int) -> None:
    with pytest.raises(ValueError):
        factory(bad, 1.0)


@pytest.mark.parametrize("factory", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("bad", [None, "1", 1.0, True])
def test_capacity_wrong_type(factory: type, bad: object) -> None:
    with pytest.raises(InvalidTypeError):
        factory(bad, 1.0)


@pytest.mark.parametrize("factory", [TokenBucket, SlidingWindowCounter])
def test_capacity_limits_are_accepted(factory: type) -> None:
    assert factory(1, 1.0).allow(0.0).allowed
    assert factory(sim.MAX_CAPACITY, 1.0).allow(0.0).allowed


@pytest.mark.parametrize(
    ("factory", "low", "high"),
    [
        (TokenBucket, sim.MIN_RATE, sim.MAX_RATE),
        (SlidingWindowCounter, sim.MIN_WINDOW_S, sim.MAX_WINDOW_S),
    ],
)
def test_rate_and_window_limits(factory: type, low: float, high: float) -> None:
    factory(1, low)
    factory(1, high)
    outside = [
        math.nextafter(low, 0.0),
        math.nextafter(high, math.inf),
        0.0,
        -1.0,
        math.nan,
        math.inf,
        10**400,
    ]
    for bad in outside:
        with pytest.raises(ValueError):
            factory(1, bad)
    for wrong in (None, "1", False):
        with pytest.raises(InvalidTypeError):
            factory(1, wrong)


@pytest.mark.parametrize("factory", [TokenBucket, SlidingWindowCounter])
def test_timestamp_validation(factory: type) -> None:
    for edge in (-sim.MAX_TIMESTAMP, sim.MAX_TIMESTAMP):
        assert factory(1, 1.0).allow(edge).allowed
    for bad in (
        math.nextafter(-sim.MAX_TIMESTAMP, -math.inf),
        math.nextafter(sim.MAX_TIMESTAMP, math.inf),
        math.nan,
        math.inf,
        -math.inf,
    ):
        with pytest.raises(ValueError):
            factory(1, 1.0).allow(bad)
    for wrong in (None, "0", True):
        with pytest.raises(InvalidTypeError):
            factory(1, 1.0).allow(wrong)


@pytest.mark.parametrize("factory", [TokenBucket, SlidingWindowCounter])
def test_decreasing_timestamp_leaves_state_unchanged(factory: type) -> None:
    limiter = factory(2, 1.0)
    limiter.allow(1.0)

    with pytest.raises(ValueError):
        limiter.allow(0.5)
    assert limiter.allow(1.0).allowed


@pytest.mark.parametrize("trace", [[], [1.0, 0.0], [0.0, math.nan]])
def test_simulate_rejects_bad_trace_values(trace: list[float]) -> None:
    with pytest.raises(ValueError):
        simulate(TokenBucket(1, 1.0), trace)


@pytest.mark.parametrize("trace", [None, 1.0, "12", b"12", bytearray(b"1"), {1.0}, [0.0, "1"]])
def test_simulate_rejects_wrong_trace_types(trace: object) -> None:
    with pytest.raises(InvalidTypeError):
        simulate(TokenBucket(1, 1.0), trace)  # type: ignore[arg-type]


def test_simulate_validates_whole_trace_before_applying() -> None:
    bucket = TokenBucket(1, 1.0)

    with pytest.raises(ValueError):
        simulate(bucket, [10.0, 9.0])
    assert bucket.allow(0.0).allowed


def test_simulate_rejects_unknown_limiter() -> None:
    with pytest.raises(InvalidTypeError):
        simulate(object(), [0.0])  # type: ignore[arg-type]
