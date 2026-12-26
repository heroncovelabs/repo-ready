import math

import pytest

from repo_ready.rate_limit_sim_d26o8a_012 import SlidingWindowCounter, TokenBucket, simulate


def test_token_bucket_absorbs_burst_up_to_capacity() -> None:
    result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)

    assert [d.allowed for d in result.decisions] == [True] * 5 + [False] * 2
    assert [d.remaining for d in result.decisions[:5]] == [4.0, 3.0, 2.0, 1.0, 0.0]
    assert (result.total, result.allowed, result.rejected) == (7, 5, 2)
    assert result.rejection_rate == pytest.approx(2 / 7)


def test_token_bucket_retry_after_is_time_to_next_token() -> None:
    bucket = TokenBucket(rate_per_s=4.0, capacity=1)
    assert bucket.allow(0.0).allowed

    denied = bucket.allow(0.1)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(0.15)
    assert denied.remaining == pytest.approx(0.4)

    assert not bucket.allow(0.24).allowed
    assert bucket.allow(0.25).allowed


def test_token_bucket_refill_is_precise_across_float_steps() -> None:
    # Accumulating 0.1 drifts (e.g. 0.30000000000000004 - 0.2 refills 0.99999... tokens).
    trace = [0.0]
    for _ in range(10):
        trace.append(trace[-1] + 0.1)
    result = simulate(TokenBucket(rate_per_s=10.0, capacity=1), trace)

    assert result.rejected == 0
    assert all(d.remaining == pytest.approx(0.0, abs=1e-9) for d in result.decisions)


def test_token_bucket_refill_caps_at_capacity() -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=3)
    for _ in range(3):
        bucket.allow(0.0)

    after_idle = bucket.allow(100.0)
    assert after_idle.allowed
    assert after_idle.remaining == pytest.approx(2.0)


def test_sliding_window_absorbs_burst_then_denies() -> None:
    result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])

    assert [d.allowed for d in result.decisions] == [True, True, True, False]
    assert [d.remaining for d in result.decisions] == [2.0, 1.0, 0.0, 0.0]
    assert result.rejected == 1
    assert result.max_retry_after_s == pytest.approx(40.0 / 3 - 3.0)


def test_sliding_window_retry_after_when_current_window_is_full() -> None:
    limiter = SlidingWindowCounter(limit=3, window_s=10.0)
    for t in (0.0, 1.0, 2.0):
        limiter.allow(t)

    denied = limiter.allow(3.0)
    allowed_at = 3.0 + denied.retry_after_s
    assert allowed_at == pytest.approx(40.0 / 3)
    assert not limiter.allow(13.3).allowed
    assert limiter.allow(13.34).allowed


def test_sliding_window_retry_after_while_previous_window_decays() -> None:
    limiter = SlidingWindowCounter(limit=4, window_s=10.0)
    for t in (0.0, 1.0, 2.0, 3.0):
        assert limiter.allow(t).allowed

    denied = limiter.allow(12.0)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(0.5)
    assert denied.remaining == pytest.approx(0.8)
    assert limiter.allow(12.5).allowed


def test_sliding_window_resets_after_idle_gap() -> None:
    limiter = SlidingWindowCounter(limit=2, window_s=1.0)
    limiter.allow(0.0)
    limiter.allow(0.5)

    decision = limiter.allow(5.0)
    assert decision.allowed
    assert decision.remaining == 1.0


def test_simulate_empty_trace() -> None:
    result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
    assert (result.total, result.rejected, result.rejection_rate, result.max_retry_after_s) == (0, 0, 0.0, 0.0)


@pytest.mark.parametrize(
    "rate, capacity",
    [(0, 1), (-1.0, 1), (math.nan, 1), (math.inf, 1), (1.0, 0), (1.0, -2), (1.0, 0.5), (True, 1), ("1", 1)],
)
def test_token_bucket_rejects_invalid_parameters(rate: object, capacity: object) -> None:
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=rate, capacity=capacity)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "limit, window_s",
    [(0, 1.0), (-3, 1.0), (2.5, 1.0), (True, 1.0), (1, 0.0), (1, -1.0), (1, math.nan), (1, math.inf)],
)
def test_sliding_window_rejects_invalid_parameters(limit: object, window_s: object) -> None:
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=limit, window_s=window_s)  # type: ignore[arg-type]


@pytest.mark.parametrize("trace", [[0.0, 2.0, 1.0], [0.0, math.nan], [math.inf], [0.0, "1"]])
def test_simulate_rejects_invalid_trace_without_touching_limiter(trace: list) -> None:
    bucket = TokenBucket(rate_per_s=1.0, capacity=1)
    with pytest.raises(ValueError):
        simulate(bucket, trace)
    assert bucket.allow(0.0).allowed


def test_limiters_reject_decreasing_timestamps() -> None:
    for limiter in (TokenBucket(rate_per_s=1.0, capacity=1), SlidingWindowCounter(limit=1, window_s=1.0)):
        limiter.allow(5.0)
        with pytest.raises(ValueError):
            limiter.allow(4.0)
