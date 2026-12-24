import math

import pytest

from repo_ready.rate_limit_sim_m23_a06 import (
    RateLimitTypeError,
    RejectionStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

NOT_NUMBERS = ["1", "", None, True, [1.0]]
NOT_FINITE = [math.nan, math.inf, -math.inf, 10**400]


def allowed(result):
    return [d.allowed for d in result.decisions]


def remaining(result):
    return [d.remaining for d in result.decisions]


def test_token_bucket_absorbs_burst_then_rejects():
    result = simulate(TokenBucket(1.0, 3), [0.0, 0.0, 0.0, 0.0, 0.0])
    assert allowed(result) == [True, True, True, False, False]
    assert remaining(result) == [2.0, 1.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert result.stats == RejectionStats(5, 3, 2, 0.4, 1.0)


def test_token_bucket_partial_refill_and_retry_after():
    bucket = TokenBucket(2.0, 1.0)
    assert bucket.allow(0.0).allowed
    early = bucket.allow(0.25)
    assert (early.allowed, early.retry_after_s, early.remaining) == (False, 0.25, 0.5)
    assert bucket.allow(0.5).allowed


def test_token_bucket_refill_is_capped_at_capacity():
    result = simulate(TokenBucket(5.0, 2), [0, 0, 100, 100, 100])
    assert allowed(result) == [True, True, True, True, False]


def test_token_bucket_refill_ignores_float_representation_error():
    result = simulate(TokenBucket(10.0, 1), [0.0, 0.1, 0.2, 0.3, 0.4])
    assert allowed(result) == [True] * 5


@pytest.mark.parametrize(("when", "expected"), [(1 - 1e-6, False), (1 - 1e-10, True), (1.0, True)])
def test_token_bucket_tolerance_limit(when, expected):
    bucket = TokenBucket(1.0, 1)
    bucket.allow(0.0)
    assert bucket.allow(when).allowed is expected


@pytest.mark.parametrize("start", [0.0, 1.7e9, -50.0])
def test_token_bucket_retry_after_is_sufficient(start):
    bucket = TokenBucket(3.0, 1)
    bucket.allow(start)
    denied = bucket.allow(start)
    assert denied.retry_after_s == pytest.approx(1 / 3, abs=1e-6)
    assert bucket.allow(start + denied.retry_after_s).allowed


@pytest.mark.parametrize("capacity", [0.5, 0.999])
def test_token_bucket_capacity_below_one_never_admits(capacity):
    decision = TokenBucket(1.0, capacity).allow(0.0)
    assert (decision.allowed, decision.retry_after_s) == (False, math.inf)
    assert decision.remaining == capacity


def test_retry_after_beyond_float_range_is_infinite():
    bucket = TokenBucket(5e-324, 1)
    bucket.allow(0.0)
    assert bucket.allow(0.0).retry_after_s == math.inf


def test_sliding_window_burst_and_retry_after():
    result = simulate(SlidingWindowCounter(2, 10.0), [0, 0, 0, 10, 15])
    assert allowed(result) == [True, True, False, False, True]
    assert remaining(result) == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 0.0, 15.0, 5.0, 0.0]
    assert result.stats == RejectionStats(5, 3, 2, 0.4, 15.0)


def test_sliding_window_limit_of_one_waits_two_windows():
    result = simulate(SlidingWindowCounter(1, 10), [3, 3, 10, 20])
    assert allowed(result) == [True, False, False, True]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 17.0, 10.0, 0.0]


def test_sliding_window_weights_previous_window():
    result = simulate(SlidingWindowCounter(10, 1.0), [0.0] * 10 + [1.25] * 3)
    assert allowed(result) == [True] * 12 + [False]
    assert remaining(result)[-3:] == [1.5, 0.5, 0.5]
    assert result.decisions[-1].retry_after_s == pytest.approx(0.05)


def test_sliding_window_forgets_after_idle_window():
    result = simulate(SlidingWindowCounter(2, 10), [0, 0, 25])
    assert result.decisions[-1].allowed
    assert result.decisions[-1].remaining == 1.0


def test_sliding_window_handles_negative_timestamps():
    result = simulate(SlidingWindowCounter(1, 1.0), [-0.5, -0.5, 1.0])
    assert allowed(result) == [True, False, True]
    assert result.decisions[1].retry_after_s == 1.5


@pytest.mark.parametrize("start", [0.0, 1.7e9])
def test_sliding_window_retry_after_is_sufficient(start):
    limiter = SlidingWindowCounter(3, 0.7)
    for _ in range(3):
        limiter.allow(start)
    denied = limiter.allow(start)
    assert not denied.allowed
    assert limiter.allow(start + denied.retry_after_s).allowed


def test_simulate_continues_state_and_accepts_generators():
    bucket = TokenBucket(1.0, 1)
    assert simulate(bucket, (t for t in [5.0])).stats == RejectionStats(1, 1, 0, 0.0, 0.0)
    assert allowed(simulate(bucket, (5.0,))) == [False]
    with pytest.raises(ValueError):
        simulate(bucket, [4.0])


@pytest.mark.parametrize("bad", [0, -1, -0.5, *NOT_FINITE])
def test_invalid_numeric_parameters(bad):
    for build in (
        lambda: TokenBucket(bad, 1),
        lambda: TokenBucket(1, bad),
        lambda: SlidingWindowCounter(1, bad),
    ):
        with pytest.raises(ValueError):
            build()


@pytest.mark.parametrize("bad", [0, -1, 10**400])
def test_invalid_limit_value(bad):
    with pytest.raises(ValueError):
        SlidingWindowCounter(bad, 1.0)


@pytest.mark.parametrize("bad", [*NOT_NUMBERS, 1.5, 2.0])
def test_wrong_limit_type(bad):
    with pytest.raises(RateLimitTypeError):
        SlidingWindowCounter(bad, 1.0)


@pytest.mark.parametrize("bad", NOT_NUMBERS)
def test_wrong_parameter_types(bad):
    for build in (
        lambda: TokenBucket(bad, 1),
        lambda: TokenBucket(1, bad),
        lambda: SlidingWindowCounter(1, bad),
    ):
        with pytest.raises(RateLimitTypeError):
            build()


def test_smallest_positive_parameters_are_accepted():
    assert not TokenBucket(5e-324, 5e-324).allow(0).allowed
    assert SlidingWindowCounter(1, 5e-324).allow(0).allowed


def test_type_error_is_both_type_and_value_error():
    assert issubclass(RateLimitTypeError, TypeError)
    assert issubclass(RateLimitTypeError, ValueError)


@pytest.mark.parametrize("make", [lambda: TokenBucket(1, 1), lambda: SlidingWindowCounter(1, 1)])
def test_allow_rejects_bad_timestamps_without_changing_state(make):
    limiter = make()
    limiter.allow(10.0)
    for bad in [9.999, *NOT_FINITE]:
        with pytest.raises(ValueError):
            limiter.allow(bad)
    for bad in NOT_NUMBERS:
        with pytest.raises(RateLimitTypeError):
            limiter.allow(bad)
    assert not limiter.allow(10.0).allowed


@pytest.mark.parametrize("trace", [[], [1.0, 0.5], [0.0, math.nan], [math.inf]])
def test_invalid_trace_raises_and_leaves_limiter_untouched(trace):
    bucket = TokenBucket(1, 1)
    with pytest.raises(ValueError):
        simulate(bucket, trace)
    assert bucket.allow(0.0).allowed


@pytest.mark.parametrize("trace", [None, 1.0, "12", b"12", {1.0}, {1.0: 2}, [0.0, "1"]])
def test_wrong_trace_types(trace):
    with pytest.raises(RateLimitTypeError):
        simulate(TokenBucket(1, 1), trace)


@pytest.mark.parametrize("limiter", [None, "bucket", TokenBucket])
def test_wrong_limiter_type(limiter):
    with pytest.raises(RateLimitTypeError):
        simulate(limiter, [0.0])
