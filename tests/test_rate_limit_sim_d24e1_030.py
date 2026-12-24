import math

import pytest

from repo_ready.rate_limit_sim_d24e1_030 import (
    MAX_CAPACITY,
    RateLimitTypeError,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = (TokenBucket, SlidingWindowCounter)


def test_token_bucket_absorbs_burst_and_reports_stats():
    result = simulate(TokenBucket(3, 1.0), [0.0] * 5)

    assert [d.allowed for d in result.decisions] == [True, True, True, False, False]
    assert [d.remaining for d in result.decisions] == [2.0, 1.0, 0.0, 0.0, 0.0]
    assert [d.retry_after_s for d in result.decisions] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert result.stats.total == 5
    assert result.stats.allowed == 3
    assert result.stats.denied == 2
    assert result.stats.rejection_rate == 0.4
    assert result.stats.max_retry_after_s == 1.0


def test_token_bucket_partial_refill():
    bucket = TokenBucket(1, 2.0)
    assert bucket.check(0.0).allowed

    denied = bucket.check(0.25)
    assert (denied.allowed, denied.remaining, denied.retry_after_s) == (False, 0.5, 0.25)
    assert bucket.check(0.5).allowed


def test_token_bucket_just_before_refill_is_denied():
    bucket = TokenBucket(1, 2.0)
    bucket.check(0.0)

    denied = bucket.check(math.nextafter(0.5, 0.0))

    assert not denied.allowed
    assert denied.remaining < 1.0


def test_token_bucket_refill_does_not_drift():
    trace = [step / 8 for step in range(9)]

    result = simulate(TokenBucket(1, 1.0), trace)

    assert [d.allowed for d in result.decisions] == [True] + [False] * 7 + [True]


def test_token_bucket_refill_is_capped():
    bucket = TokenBucket(2, 1.0)
    bucket.check(0.0)
    bucket.check(0.0)

    assert bucket.check(100.0).remaining == 1.0


@pytest.mark.parametrize("start", [0.0, 0.2, -7.3, 1e9 + 0.1, 1e17])
@pytest.mark.parametrize("parameter", [0.1, 0.3, 3.0, 10.0])
@pytest.mark.parametrize("kind", LIMITERS)
def test_retry_after_is_sufficient(start, parameter, kind):
    limiter = kind(1, parameter)
    limiter.check(start)
    denied = limiter.check(start)

    assert not denied.allowed
    assert limiter.check(start + denied.retry_after_s).allowed


def test_sliding_window_full_window_retry():
    limiter = SlidingWindowCounter(2, 10.0)

    result = simulate(limiter, [0.0, 0.0, 0.0])

    assert [d.allowed for d in result.decisions] == [True, True, False]
    assert [d.remaining for d in result.decisions] == [1.0, 0.0, 0.0]
    assert result.decisions[2].retry_after_s == 15.0
    assert result.stats.denied == 1
    after = limiter.check(15.0)
    assert (after.allowed, after.remaining) == (True, 0.0)


def test_sliding_window_weighted_retry_within_window():
    limiter = SlidingWindowCounter(4, 8.0)
    simulate(limiter, [0.0] * 4)

    first = limiter.check(10.0)
    denied = limiter.check(10.0)

    assert (first.allowed, first.remaining) == (True, 0.0)
    assert (denied.allowed, denied.retry_after_s) == (False, 2.0)
    assert limiter.check(12.0).allowed


def test_sliding_window_forgets_after_idle_window():
    limiter = SlidingWindowCounter(2, 10.0)
    simulate(limiter, [0.0, 0.0])

    assert limiter.check(20.0).remaining == 1.0


def test_sliding_window_negative_timestamps():
    limiter = SlidingWindowCounter(1, 10.0)
    limiter.check(-5.0)

    assert limiter.check(-5.0).retry_after_s == 15.0
    assert limiter.check(10.0).allowed


@pytest.mark.parametrize("kind, parameter", [(TokenBucket, 5e-324), (SlidingWindowCounter, 1e308)])
def test_unreachable_retry_is_infinite(kind, parameter):
    result = simulate(kind(1, parameter), [1e308, 1e308])

    assert result.stats.max_retry_after_s == math.inf


@pytest.mark.parametrize("kind", LIMITERS)
@pytest.mark.parametrize("capacity", [1, MAX_CAPACITY])
def test_capacity_limits_accepted(kind, capacity):
    assert kind(capacity, 1.0).check(0.0).remaining == float(capacity - 1)


@pytest.mark.parametrize("kind", LIMITERS)
@pytest.mark.parametrize("capacity", [0, -1, MAX_CAPACITY + 1])
def test_capacity_out_of_range(kind, capacity):
    with pytest.raises(ValueError):
        kind(capacity, 1.0)


@pytest.mark.parametrize("kind", LIMITERS)
@pytest.mark.parametrize("capacity", [1.0, True, "1", None])
def test_capacity_wrong_type(kind, capacity):
    with pytest.raises(RateLimitTypeError):
        kind(capacity, 1.0)


@pytest.mark.parametrize("kind", LIMITERS)
@pytest.mark.parametrize("value", [0, 0.0, -1.0, math.nan, math.inf, 10**400, 2**53 + 1])
def test_invalid_rate_or_window(kind, value):
    with pytest.raises(ValueError):
        kind(1, value)


@pytest.mark.parametrize("kind", LIMITERS)
@pytest.mark.parametrize("value", [True, "1", None])
def test_rate_or_window_wrong_type(kind, value):
    with pytest.raises(RateLimitTypeError):
        kind(1, value)


@pytest.mark.parametrize("kind", LIMITERS)
def test_smallest_positive_rate_or_window_accepted(kind):
    assert kind(1, 5e-324).check(0.0).allowed


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 10**400, 2**53 + 1])
def test_invalid_timestamp(value):
    with pytest.raises(ValueError):
        TokenBucket(1, 1.0).check(value)
    with pytest.raises(ValueError):
        simulate(TokenBucket(1, 1.0), [value])


@pytest.mark.parametrize("value", [True, "0", None])
def test_timestamp_wrong_type(value):
    with pytest.raises(RateLimitTypeError):
        TokenBucket(1, 1.0).check(value)
    with pytest.raises(RateLimitTypeError):
        simulate(TokenBucket(1, 1.0), [value])


@pytest.mark.parametrize("kind", LIMITERS)
def test_decreasing_timestamp_leaves_state_unchanged(kind):
    limiter = kind(2, 1.0)
    limiter.check(5.0)

    with pytest.raises(ValueError):
        limiter.check(math.nextafter(5.0, 0.0))

    assert limiter.check(5.0).remaining == 0.0


@pytest.mark.parametrize("trace", [[], [6.0, 5.5], [4.0], [6.0, math.nan]])
def test_bad_trace_consumes_nothing(trace):
    bucket = TokenBucket(2, 1.0)
    bucket.check(5.0)

    with pytest.raises(ValueError):
        simulate(bucket, trace)

    assert bucket.check(5.0).remaining == 0.0


@pytest.mark.parametrize("trace", ["0", b"0", bytearray(b"0"), None, 1.0, {0.0}])
def test_trace_wrong_type(trace):
    with pytest.raises(RateLimitTypeError):
        simulate(TokenBucket(1, 1.0), trace)


@pytest.mark.parametrize("limiter", [None, object(), TokenBucket])
def test_limiter_wrong_type(limiter):
    with pytest.raises(RateLimitTypeError):
        simulate(limiter, [0.0])


def test_type_error_is_also_value_error():
    assert issubclass(RateLimitTypeError, TypeError)
    assert issubclass(RateLimitTypeError, ValueError)
