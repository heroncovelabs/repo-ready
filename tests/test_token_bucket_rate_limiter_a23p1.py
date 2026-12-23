import dataclasses
import math

import pytest

from repo_ready.token_bucket_rate_limiter_a23p1 import AcquireResult, TokenBucket


def allowed(remaining: float) -> AcquireResult:
    return AcquireResult(allowed=True, remaining=remaining, retry_after=0.0)


def denied(remaining: float, retry_after: float | None) -> AcquireResult:
    return AcquireResult(allowed=False, remaining=remaining, retry_after=retry_after)


def test_starts_full_and_drains_at_one_instant():
    bucket = TokenBucket(capacity=3, refill_rate=1)
    assert bucket.try_acquire(10.0) == allowed(2.0)
    assert bucket.try_acquire(10.0) == allowed(1.0)
    assert bucket.try_acquire(10.0) == allowed(0.0)
    assert bucket.try_acquire(10.0) == denied(0.0, 1.0)


def test_properties_are_floats():
    bucket = TokenBucket(capacity=5, refill_rate=2)
    assert (bucket.capacity, bucket.refill_rate) == (5.0, 2.0)
    assert isinstance(bucket.capacity, float)
    assert isinstance(bucket.refill_rate, float)


def test_refills_in_proportion_to_elapsed_time():
    bucket = TokenBucket(capacity=10, refill_rate=4)
    bucket.try_acquire(0.0, 10)
    assert bucket.available(0.0) == 0.0
    assert bucket.available(0.5) == 2.0
    assert bucket.try_acquire(1.0, 3) == allowed(1.0)
    assert bucket.available(1.25) == 2.0


def test_refill_is_capped_at_capacity():
    bucket = TokenBucket(capacity=2, refill_rate=1)
    bucket.try_acquire(0.0, 2)
    assert bucket.available(1000.0) == 2.0
    assert bucket.try_acquire(1000.0, 2) == allowed(0.0)


def test_denied_request_consumes_nothing_and_reports_wait():
    bucket = TokenBucket(capacity=4, refill_rate=2)
    bucket.try_acquire(0.0, 3)
    assert bucket.try_acquire(0.0, 4) == denied(1.0, 1.5)
    assert bucket.try_acquire(0.0, 1) == allowed(0.0)


def test_request_succeeds_exactly_after_retry_after():
    bucket = TokenBucket(capacity=4, refill_rate=2)
    bucket.try_acquire(0.0, 4)
    assert bucket.try_acquire(0.0, 3) == denied(0.0, 1.5)
    assert bucket.try_acquire(1.25, 3) == denied(2.5, 0.25)
    assert bucket.try_acquire(1.5, 3) == allowed(0.0)


def test_request_above_capacity_can_never_succeed():
    bucket = TokenBucket(capacity=2, refill_rate=1)
    assert bucket.try_acquire(0.0, 2.5) == denied(2.0, None)
    assert bucket.try_acquire(100.0, 2.5) == denied(2.0, None)
    assert bucket.try_acquire(100.0, 2) == allowed(0.0)


def test_fractional_capacity_and_tokens():
    bucket = TokenBucket(capacity=0.5, refill_rate=0.25)
    assert bucket.try_acquire(0.0) == denied(0.5, None)
    assert bucket.try_acquire(0.0, 0.5) == allowed(0.0)
    assert bucket.try_acquire(1.0, 0.25) == allowed(0.0)


def test_polling_does_not_accumulate_rounding_error():
    bucket = TokenBucket(capacity=1, refill_rate=1)
    bucket.try_acquire(0.0)
    for step in range(1, 10):
        assert not bucket.try_acquire(step / 10).allowed
        bucket.available(step / 10)
    assert bucket.try_acquire(1.0) == allowed(0.0)


@pytest.mark.parametrize("start", [-100.0, 0.0, 1e9])
def test_timestamp_origin_is_arbitrary(start):
    bucket = TokenBucket(capacity=1, refill_rate=1)
    assert bucket.try_acquire(start) == allowed(0.0)
    assert bucket.try_acquire(start + 1.0) == allowed(0.0)


def test_huge_elapsed_time_just_fills_the_bucket():
    bucket = TokenBucket(capacity=2, refill_rate=10)
    bucket.try_acquire(-1e308, 2)
    assert bucket.available(1e308) == 2.0


def test_same_calls_produce_same_results():
    def run() -> list[AcquireResult]:
        bucket = TokenBucket(capacity=3, refill_rate=0.3)
        return [bucket.try_acquire(t * 0.7, 2) for t in range(20)]

    assert run() == run()


def test_result_is_frozen():
    result = TokenBucket(1, 1).try_acquire(0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.allowed = False  # type: ignore[misc]


@pytest.mark.parametrize("name", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [0, -1.0, math.inf, -math.inf, math.nan, 10**400])
def test_invalid_configuration_values(name, value):
    kwargs = {"capacity": 1.0, "refill_rate": 1.0, name: value}
    with pytest.raises(ValueError, match=name):
        TokenBucket(**kwargs)


@pytest.mark.parametrize("name", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [True, "1", None])
def test_invalid_configuration_types(name, value):
    kwargs = {"capacity": 1.0, "refill_rate": 1.0, name: value}
    with pytest.raises(TypeError, match=name):
        TokenBucket(**kwargs)


@pytest.mark.parametrize("tokens", [0, -1, math.inf, math.nan])
def test_invalid_token_values(tokens):
    with pytest.raises(ValueError, match="tokens"):
        TokenBucket(1, 1).try_acquire(0.0, tokens)


@pytest.mark.parametrize("tokens", [True, "1", None])
def test_invalid_token_types(tokens):
    with pytest.raises(TypeError, match="tokens"):
        TokenBucket(1, 1).try_acquire(0.0, tokens)


@pytest.mark.parametrize("method", ["available", "try_acquire"])
@pytest.mark.parametrize(
    ("timestamp", "error"),
    [
        (math.inf, ValueError),
        (math.nan, ValueError),
        (False, TypeError),
        ("0", TypeError),
        (None, TypeError),
    ],
)
def test_invalid_timestamps(method, timestamp, error):
    with pytest.raises(error, match="timestamp"):
        getattr(TokenBucket(1, 1), method)(timestamp)


@pytest.mark.parametrize("first", ["available", "try_acquire"])
@pytest.mark.parametrize("second", ["available", "try_acquire"])
def test_timestamps_must_not_go_backwards(first, second):
    bucket = TokenBucket(1, 1)
    getattr(bucket, first)(5.0)
    with pytest.raises(ValueError, match="timestamp"):
        getattr(bucket, second)(4.999)


def test_denied_request_still_advances_observed_time():
    bucket = TokenBucket(1, 1)
    bucket.try_acquire(0.0)
    assert not bucket.try_acquire(0.5).allowed
    with pytest.raises(ValueError):
        bucket.available(0.25)


def test_failed_calls_leave_state_unchanged():
    bucket = TokenBucket(capacity=2, refill_rate=1)
    bucket.try_acquire(1.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(50.0, -1)
    with pytest.raises(ValueError):
        bucket.try_acquire(0.0)
    assert bucket.try_acquire(1.0) == allowed(0.0)
