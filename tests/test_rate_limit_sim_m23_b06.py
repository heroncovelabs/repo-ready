from __future__ import annotations

import math

import pytest

from repo_ready.rate_limit_sim_m23_b06 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

BAD_TYPES = [None, "1", True, [1]]
NON_FINITE = [math.nan, math.inf, -math.inf, 10**400]


def test_bucket_absorbs_burst_then_rejects_with_stats() -> None:
    result = simulate(TokenBucket(3, 1.0), [0.0, 0.0, 0.0, 0.0, 1.0])

    assert [d.allowed for d in result.decisions] == [True, True, True, False, True]
    assert [d.remaining for d in result.decisions] == [2.0, 1.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 0.0, 0.0, 1.0, 0.0]
    assert (result.total, result.allowed, result.rejected) == (5, 4, 1)
    assert result.rejection_rate == 0.2
    assert result.max_retry_after_s == 1.0


def test_bucket_refill_does_not_drift() -> None:
    result = simulate(TokenBucket(1, 10.0), [0.0, 0.1, 0.2, 0.3])

    assert result.rejected == 0
    assert result.max_retry_after_s == 0.0


def test_bucket_refill_is_capped_at_capacity() -> None:
    result = simulate(TokenBucket(2, 1.0), [0.0, 0.0, 100.0])

    assert result.decisions[-1].remaining == 1.0


def test_bucket_retry_after_and_partial_tokens() -> None:
    bucket = TokenBucket(1, 2.0)
    bucket.request(0.0)

    assert bucket.request(0.2) == Decision(0.2, False, 0.3, 0.4)
    assert bucket.request(0.5).allowed


def test_bucket_retry_after_rounds_up() -> None:
    bucket = TokenBucket(1, 3.0)
    bucket.request(0.0)
    wait = bucket.request(0.0).retry_after_s

    assert wait == math.nextafter(1 / 3, 1.0)
    assert bucket.request(wait).allowed


@pytest.mark.parametrize(("capacity", "rate"), [(0.5, 1.0), (1, 5e-324)])
def test_bucket_without_finite_wait_reports_infinity(capacity: float, rate: float) -> None:
    bucket = TokenBucket(capacity, rate)
    bucket.request(0.0)

    assert bucket.request(0.0).retry_after_s == math.inf


def test_bucket_capacity_of_exactly_one_allows_one() -> None:
    result = simulate(TokenBucket(1, 1), [-5, -5])

    assert [d.allowed for d in result.decisions] == [True, False]


def test_window_full_current_window_retry() -> None:
    window = SlidingWindowCounter(2, 10.0)
    result = simulate(window, [0.0, 0.0, 0.0])

    assert [d.allowed for d in result.decisions] == [True, True, False]
    assert [d.remaining for d in result.decisions] == [1.0, 0.0, 0.0]
    assert result.decisions[-1].retry_after_s == 15.0
    assert not window.request(14.9).allowed
    assert window.request(15.0).allowed


def test_window_weights_previous_window() -> None:
    result = simulate(SlidingWindowCounter(4, 10.0), [0.0] * 4 + [15.0] * 3)

    tail = result.decisions[4:]
    assert [d.allowed for d in tail] == [True, True, False]
    assert [d.remaining for d in tail] == [1.0, 0.0, 0.0]
    assert tail[-1].retry_after_s == 2.5


def test_window_limit_of_one_waits_two_boundaries() -> None:
    window = SlidingWindowCounter(1, 10.0)
    result = simulate(window, [3.0, 4.0])

    assert result.decisions[-1].retry_after_s == 16.0
    assert window.request(20.0).allowed


def test_window_forgets_after_idle_window() -> None:
    result = simulate(SlidingWindowCounter(2, 10.0), [0.0, 0.0, 20.0])

    assert result.decisions[-1].remaining == 1.0


def test_window_handles_negative_timestamps() -> None:
    result = simulate(SlidingWindowCounter(1, 10.0), [-15.0, -14.0])

    assert [d.allowed for d in result.decisions] == [True, False]
    assert result.decisions[-1].retry_after_s == 14.0


@pytest.mark.parametrize("bad", BAD_TYPES)
def test_constructor_and_timestamp_types(bad: object) -> None:
    with pytest.raises(TypeError):
        TokenBucket(bad, 1.0)
    with pytest.raises(TypeError):
        TokenBucket(1, bad)
    with pytest.raises(TypeError):
        SlidingWindowCounter(bad, 1.0)
    with pytest.raises(TypeError):
        SlidingWindowCounter(1, bad)
    with pytest.raises(TypeError):
        TokenBucket(1, 1).request(bad)
    with pytest.raises(TypeError):
        simulate(TokenBucket(1, 1), [bad])


@pytest.mark.parametrize("bad", [0, -1, -0.0, *NON_FINITE])
def test_non_positive_or_non_finite_parameters(bad: float) -> None:
    with pytest.raises(ValueError):
        TokenBucket(bad, 1.0)
    with pytest.raises(ValueError):
        TokenBucket(1, bad)
    with pytest.raises(ValueError):
        SlidingWindowCounter(1, bad)


@pytest.mark.parametrize("bad", [0, -1, 10**400])
def test_window_limit_out_of_range(bad: int) -> None:
    with pytest.raises(ValueError):
        SlidingWindowCounter(bad, 1.0)


def test_window_limit_must_be_int() -> None:
    with pytest.raises(TypeError):
        SlidingWindowCounter(1.0, 1.0)


@pytest.mark.parametrize("bad", NON_FINITE)
def test_non_finite_timestamps(bad: float) -> None:
    with pytest.raises(ValueError):
        TokenBucket(1, 1).request(bad)
    with pytest.raises(ValueError):
        simulate(SlidingWindowCounter(1, 1), [bad])


@pytest.mark.parametrize("limiter", [TokenBucket(1, 1), SlidingWindowCounter(1, 1)])
def test_non_monotonic_inputs_leave_state_unchanged(
    limiter: TokenBucket | SlidingWindowCounter,
) -> None:
    with pytest.raises(ValueError):
        simulate(limiter, [5.0, 4.0])
    assert limiter.request(1.0).allowed
    with pytest.raises(ValueError):
        limiter.request(0.5)
    with pytest.raises(ValueError):
        simulate(limiter, [0.5])


@pytest.mark.parametrize("trace", [None, 1.0, "12", b"12", {1.0}, iter([1.0])])
def test_trace_type(trace: object) -> None:
    with pytest.raises(TypeError):
        simulate(TokenBucket(1, 1), trace)


@pytest.mark.parametrize("trace", [[], ()])
def test_empty_trace(trace: object) -> None:
    with pytest.raises(ValueError):
        simulate(TokenBucket(1, 1), trace)


def test_unsupported_limiter() -> None:
    with pytest.raises(TypeError):
        simulate(object(), [0.0])
