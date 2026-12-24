import math

import pytest

from repo_ready.rate_limit_sim_m23_d06 import (
    RateLimitTypeError,
    SimulationStats,
    SlidingWindowCounter,
    TokenBucket,
)

LIMITERS = [lambda: TokenBucket(1, 2), lambda: SlidingWindowCounter(2, 10)]


def column(result, name):
    return [getattr(decision, name) for decision in result.decisions]


def test_token_bucket_absorbs_burst():
    result = TokenBucket(1.0, 3).simulate([0.0] * 5)
    assert column(result, "allowed") == [True, True, True, False, False]
    assert column(result, "remaining") == [2.0, 1.0, 0.0, 0.0, 0.0]
    assert column(result, "retry_after_s") == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert result.stats == SimulationStats(5, 3, 2, 0.4, 1.0)


def test_token_bucket_refill_is_capped_at_capacity():
    result = TokenBucket(2, 4).simulate([0, 0, 0, 0, 100])
    assert result.decisions[-1].remaining == 3.0
    assert result.stats == SimulationStats(5, 5, 0, 0.0, 0.0)


def test_token_bucket_refill_does_not_drift():
    result = TokenBucket(10, 1).simulate([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    assert all(column(result, "allowed"))


def test_token_bucket_refill_boundary_and_retry_after():
    bucket = TokenBucket(0.1, 1)
    assert bucket.allow(0).allowed
    early = bucket.allow(9.999)
    assert (early.allowed, early.retry_after_s, early.remaining) == (False, 0.001, 0.9999)
    assert bucket.allow(10.0).allowed


def test_retry_after_is_rounded_up():
    bucket = TokenBucket(3, 1)
    bucket.allow(0)
    delay = bucket.allow(0).retry_after_s
    assert delay == 0.33333333333333337
    assert not bucket.allow(0.3333333333333333).allowed
    assert bucket.allow(delay).allowed


def test_sliding_window_burst_and_retry_into_next_window():
    result = SlidingWindowCounter(4, 10).simulate([0.0] * 5 + [12.499, 12.5])
    assert column(result, "allowed") == [True] * 4 + [False, False, True]
    assert column(result, "remaining")[:5] == [3.0, 2.0, 1.0, 0.0, 0.0]
    assert column(result, "retry_after_s")[4:] == [12.5, 0.001, 0.0]
    assert result.decisions[-1].remaining == 0.0
    assert (result.stats.rejected, result.stats.max_retry_after_s) == (2, 12.5)


def test_sliding_window_retry_within_current_window():
    result = SlidingWindowCounter(4, 10).simulate([0, 0, 10, 10, 10, 15])
    assert column(result, "allowed") == [True, True, True, True, False, True]
    assert result.decisions[4].retry_after_s == 5.0


def test_sliding_window_limit_of_one():
    result = SlidingWindowCounter(1, 10).simulate([3, 3, 10, 20])
    assert column(result, "allowed") == [True, False, False, True]
    assert column(result, "retry_after_s") == [0.0, 17.0, 10.0, 0.0]


def test_sliding_window_forgets_after_a_skipped_window():
    result = SlidingWindowCounter(2, 10).simulate([0, 0, 20, 20])
    assert all(column(result, "allowed"))


def test_sliding_window_negative_timestamps_and_fractional_limit():
    result = SlidingWindowCounter(1, 10).simulate([-5, -5])
    assert result.decisions[1].retry_after_s == 15.0
    fractional = SlidingWindowCounter(1.5, 10).simulate([0, 0])
    assert column(fractional, "remaining") == [0.5, 0.5]
    assert fractional.decisions[1].retry_after_s == 15.0


@pytest.mark.parametrize("make", [lambda c: TokenBucket(1, c), lambda c: SlidingWindowCounter(c, 1)])
def test_capacity_around_one(make):
    never = make(0.999).allow(0)
    assert (never.allowed, never.retry_after_s) == (False, math.inf)
    assert make(1).allow(0).allowed


def test_smallest_rate_gives_infinite_retry():
    bucket = TokenBucket(5e-324, 1)
    bucket.allow(0)
    assert bucket.allow(0).retry_after_s == math.inf


@pytest.mark.parametrize("make", LIMITERS)
def test_simulate_is_independent_of_live_state(make):
    limiter = make()
    first = limiter.simulate((0, 0, 0))
    limiter.allow(100)
    assert limiter.simulate([0, 0, 0]) == first


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("bad", [0, 0.0, -5e-324, -1, math.nan, math.inf, -math.inf, 10**400])
def test_invalid_parameter_values(cls, bad):
    with pytest.raises(ValueError):
        cls(bad, 1)
    with pytest.raises(ValueError):
        cls(1, bad)


@pytest.mark.parametrize("cls", [TokenBucket, SlidingWindowCounter])
@pytest.mark.parametrize("bad", [None, "1", True, 1j, []])
def test_invalid_parameter_types(cls, bad):
    for args in ((bad, 1), (1, bad)):
        with pytest.raises(RateLimitTypeError):
            cls(*args)


@pytest.mark.parametrize("make", LIMITERS)
@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (math.nan, ValueError),
        (math.inf, ValueError),
        (10**400, ValueError),
        ("1", RateLimitTypeError),
        (None, RateLimitTypeError),
        (False, RateLimitTypeError),
    ],
)
def test_invalid_timestamps(make, bad, error):
    with pytest.raises(error):
        make().allow(bad)
    with pytest.raises(error):
        make().simulate([0, bad])


@pytest.mark.parametrize("make", LIMITERS)
def test_decreasing_timestamp_is_rejected_without_state_change(make):
    limiter = make()
    limiter.allow(5)
    with pytest.raises(ValueError):
        limiter.allow(4.999)
    assert limiter.allow(5).allowed
    assert not limiter.allow(5).allowed
    with pytest.raises(ValueError):
        limiter.simulate([0, 1, 0.5])


@pytest.mark.parametrize("make", LIMITERS)
def test_empty_trace_is_rejected(make):
    with pytest.raises(ValueError):
        make().simulate([])


@pytest.mark.parametrize("make", LIMITERS)
@pytest.mark.parametrize("bad", [None, 1.0, "12", b"12", {0.0}, {0.0: 1}])
def test_non_sequence_trace_is_rejected(make, bad):
    with pytest.raises(RateLimitTypeError):
        make().simulate(bad)


def test_type_error_is_also_value_error():
    assert issubclass(RateLimitTypeError, TypeError)
    assert issubclass(RateLimitTypeError, ValueError)
