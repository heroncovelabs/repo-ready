"""Deterministic unit tests for repo_ready.d29a_token_bucket_001."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d29a_token_bucket_001 import (
    AcquireResult,
    MultiKeyTokenBucket,
    TokenBucketConfig,
    refill_tokens,
    wait_seconds,
)


def make(capacity=3.0, refill_rate=1.0) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(TokenBucketConfig(capacity=capacity, refill_rate=refill_rate))


# --- TokenBucketConfig -----------------------------------------------------


def test_config_accepts_positive_values_and_is_frozen():
    cfg = TokenBucketConfig(capacity=5, refill_rate=0.5)
    assert cfg.capacity == 5
    assert cfg.refill_rate == 0.5
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.capacity = 1  # type: ignore[misc]


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", [0, -1, -0.5])
def test_config_rejects_non_positive(field, bad):
    kwargs = {"capacity": 1.0, "refill_rate": 1.0, field: bad}
    with pytest.raises(ValueError):
        TokenBucketConfig(**kwargs)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_config_rejects_non_finite(field, bad):
    kwargs = {"capacity": 1.0, "refill_rate": 1.0, field: bad}
    with pytest.raises(ValueError):
        TokenBucketConfig(**kwargs)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", ["1", None, True, [1]])
def test_config_rejects_wrong_types(field, bad):
    kwargs = {"capacity": 1.0, "refill_rate": 1.0, field: bad}
    with pytest.raises(TypeError):
        TokenBucketConfig(**kwargs)


def test_bucket_requires_config_instance():
    with pytest.raises(TypeError):
        MultiKeyTokenBucket({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]


def test_bucket_exposes_config():
    cfg = TokenBucketConfig(capacity=2, refill_rate=1)
    assert MultiKeyTokenBucket(cfg).config is cfg


# --- pure refill / wait math ------------------------------------------------


def test_refill_tokens_adds_rate_times_elapsed():
    assert refill_tokens(1.0, 2.0, 0.5, 10.0) == pytest.approx(2.0)


def test_refill_tokens_caps_at_capacity():
    assert refill_tokens(4.0, 100.0, 1.0, 5.0) == 5.0


def test_refill_tokens_zero_elapsed_and_zero_rate_are_identity():
    assert refill_tokens(2.0, 0.0, 1.0, 5.0) == 2.0
    assert refill_tokens(2.0, 10.0, 0.0, 5.0) == 2.0


@pytest.mark.parametrize(
    "args",
    [
        (-1.0, 1.0, 1.0, 5.0),
        (1.0, -1.0, 1.0, 5.0),
        (1.0, 1.0, -1.0, 5.0),
        (1.0, 1.0, 1.0, 0.0),
        (6.0, 1.0, 1.0, 5.0),  # tokens above capacity
        (float("nan"), 1.0, 1.0, 5.0),
        (True, 1.0, 1.0, 5.0),
        ("1", 1.0, 1.0, 5.0),
    ],
)
def test_refill_tokens_rejects_invalid(args):
    with pytest.raises((TypeError, ValueError)):
        refill_tokens(*args)


def test_wait_seconds_zero_when_available():
    assert wait_seconds(3.0, 2.0, 1.0) == 0.0
    assert wait_seconds(2.0, 2.0, 1.0) == 0.0


def test_wait_seconds_proportional_to_deficit():
    assert wait_seconds(0.5, 1.0, 2.0) == pytest.approx(0.25)
    assert wait_seconds(0.0, 3.0, 1.0) == pytest.approx(3.0)


@pytest.mark.parametrize(
    "args",
    [(-1.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0), (1.0, float("inf"), 1.0)],
)
def test_wait_seconds_rejects_invalid(args):
    with pytest.raises(ValueError):
        wait_seconds(*args)


# --- acquisition -------------------------------------------------------------


def test_new_key_starts_full_and_burst_is_limited_to_capacity():
    bucket = make(capacity=3.0, refill_rate=1.0)
    results = [bucket.try_acquire("a", now=0.0) for _ in range(4)]
    assert [r.allowed for r in results] == [True, True, True, False]
    assert [r.remaining for r in results[:3]] == [2.0, 1.0, 0.0]
    assert isinstance(results[0], AcquireResult)


def test_denied_result_reports_retry_after():
    bucket = make(capacity=1.0, refill_rate=2.0)
    assert bucket.try_acquire("k", now=0.0).allowed
    denied = bucket.try_acquire("k", now=0.0)
    assert denied == AcquireResult(key="k", allowed=False, remaining=0.0, retry_after=0.5)


def test_refill_restores_tokens_over_time():
    bucket = make(capacity=2.0, refill_rate=1.0)
    bucket.try_acquire("k", now=0.0)
    bucket.try_acquire("k", now=0.0)
    assert not bucket.try_acquire("k", now=0.5).allowed
    assert bucket.try_acquire("k", now=1.0).allowed


def test_refill_never_exceeds_burst_ceiling():
    bucket = make(capacity=2.0, refill_rate=1.0)
    bucket.try_acquire("k", now=0.0)
    assert bucket.tokens_available("k", now=1000.0) == 2.0


def test_keys_are_independent():
    bucket = make(capacity=1.0, refill_rate=1.0)
    assert bucket.try_acquire("a", now=0.0).allowed
    assert not bucket.try_acquire("a", now=0.0).allowed
    assert bucket.try_acquire("b", now=0.0).allowed


def test_fractional_cost_and_remaining():
    bucket = make(capacity=1.0, refill_rate=1.0)
    result = bucket.try_acquire("k", now=0.0, cost=0.25)
    assert result.allowed
    assert result.remaining == pytest.approx(0.75)


def test_cost_equal_to_capacity_is_allowed_once():
    bucket = make(capacity=2.0, refill_rate=1.0)
    assert bucket.try_acquire("k", now=0.0, cost=2.0).allowed
    assert not bucket.try_acquire("k", now=0.0, cost=2.0).allowed


def test_cost_above_capacity_is_rejected():
    bucket = make(capacity=2.0, refill_rate=1.0)
    with pytest.raises(ValueError):
        bucket.try_acquire("k", now=0.0, cost=2.5)
    with pytest.raises(ValueError):
        bucket.wait_time("k", now=0.0, cost=2.5)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_invalid_cost_values_rejected(bad):
    bucket = make()
    with pytest.raises(ValueError):
        bucket.try_acquire("k", now=0.0, cost=bad)


@pytest.mark.parametrize("bad", ["1", None, True])
def test_invalid_cost_types_rejected(bad):
    bucket = make()
    with pytest.raises(TypeError):
        bucket.try_acquire("k", now=0.0, cost=bad)


# --- key and time validation -------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_key_rejected(bad):
    with pytest.raises(ValueError):
        make().try_acquire(bad, now=0.0)


@pytest.mark.parametrize("bad", [None, 1, b"k"])
def test_non_string_key_rejected(bad):
    with pytest.raises(TypeError):
        make().try_acquire(bad, now=0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, "0", True, float("nan")])
def test_invalid_now_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        make().try_acquire("k", now=bad)  # type: ignore[arg-type]


def test_clock_moving_backwards_is_rejected():
    bucket = make()
    bucket.try_acquire("k", now=10.0)
    with pytest.raises(ValueError):
        bucket.try_acquire("k", now=9.0)
    with pytest.raises(ValueError):
        bucket.tokens_available("k", now=9.0)


def test_same_timestamp_is_allowed():
    bucket = make(capacity=1.0, refill_rate=1.0)
    bucket.try_acquire("k", now=5.0)
    assert not bucket.try_acquire("k", now=5.0).allowed


# --- queries ------------------------------------------------------------------


def test_tokens_available_does_not_consume():
    bucket = make(capacity=2.0, refill_rate=1.0)
    assert bucket.tokens_available("k", now=0.0) == 2.0
    assert bucket.tokens_available("k", now=0.0) == 2.0
    assert bucket.try_acquire("k", now=0.0).allowed


def test_tokens_available_for_unseen_key_is_capacity():
    assert make(capacity=4.0).tokens_available("new", now=123.0) == 4.0


def test_wait_time_zero_when_available_and_positive_when_not():
    bucket = make(capacity=1.0, refill_rate=4.0)
    assert bucket.wait_time("k", now=0.0) == 0.0
    bucket.try_acquire("k", now=0.0)
    assert bucket.wait_time("k", now=0.0) == pytest.approx(0.25)
    assert bucket.wait_time("k", now=0.1) == pytest.approx(0.15)
    assert bucket.wait_time("k", now=0.25) == 0.0


def test_wait_time_does_not_consume_and_matches_retry_after():
    bucket = make(capacity=1.0, refill_rate=2.0)
    bucket.try_acquire("k", now=0.0)
    wait = bucket.wait_time("k", now=0.0)
    denied = bucket.try_acquire("k", now=0.0)
    assert wait == denied.retry_after
    assert bucket.try_acquire("k", now=wait).allowed


def test_wait_time_with_custom_cost():
    bucket = make(capacity=4.0, refill_rate=1.0)
    bucket.try_acquire("k", now=0.0, cost=4.0)
    assert bucket.wait_time("k", now=0.0, cost=3.0) == pytest.approx(3.0)


def test_snapshot_empty_bucket_is_empty_tuple():
    assert make().snapshot(now=0.0) == ()


def test_snapshot_sorted_by_key_and_refilled():
    bucket = make(capacity=2.0, refill_rate=1.0)
    bucket.try_acquire("zeta", now=0.0)
    bucket.try_acquire("alpha", now=0.0, cost=2.0)
    snap = bucket.snapshot(now=1.0)
    assert snap == (("alpha", 1.0), ("zeta", 2.0))


def test_snapshot_rejects_invalid_now():
    with pytest.raises(TypeError):
        make().snapshot(now="0")  # type: ignore[arg-type]


# --- batch processing ----------------------------------------------------------


def test_acquire_many_empty_returns_empty_tuple():
    assert make().acquire_many([], now=0.0) == ()


def test_acquire_many_preserves_input_order():
    bucket = make(capacity=1.0, refill_rate=1.0)
    results = bucket.acquire_many([("b", 1.0), ("a", 1.0), ("b", 1.0)], now=0.0)
    assert [r.key for r in results] == ["b", "a", "b"]
    assert [r.allowed for r in results] == [True, True, False]


def test_acquire_many_accepts_generator():
    bucket = make()
    results = bucket.acquire_many((("k", 1.0) for _ in range(2)), now=0.0)
    assert len(results) == 2


def test_acquire_many_rejects_malformed_record_before_applying_any():
    bucket = make(capacity=5.0)
    with pytest.raises(TypeError):
        bucket.acquire_many([("a", 1.0), "bad"], now=0.0)  # type: ignore[list-item]
    assert bucket.snapshot(now=0.0) == ()


@pytest.mark.parametrize(
    "record",
    [("a",), ("a", 1.0, 2.0), ["a", 1.0], None, 5],
)
def test_acquire_many_rejects_wrong_record_shape(record):
    with pytest.raises(TypeError):
        make().acquire_many([record], now=0.0)  # type: ignore[list-item]


def test_acquire_many_rejects_bad_key_and_cost():
    with pytest.raises(ValueError):
        make().acquire_many([("", 1.0)], now=0.0)
    with pytest.raises(TypeError):
        make().acquire_many([(3, 1.0)], now=0.0)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        make().acquire_many([("a", 0.0)], now=0.0)
    with pytest.raises(TypeError):
        make().acquire_many([("a", "1")], now=0.0)  # type: ignore[list-item]


def test_results_are_deterministic_across_instances():
    def run():
        bucket = make(capacity=2.0, refill_rate=0.5)
        requests = [("x", 1.0), ("y", 1.0), ("x", 1.0), ("x", 1.0), ("y", 2.0)]
        return bucket.acquire_many(requests, now=0.0), bucket.snapshot(now=3.0)

    assert run() == run()
