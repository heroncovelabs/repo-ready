"""Deterministic tests for repo_ready.d29a_token_bucket_241."""

from __future__ import annotations

import math

import pytest

from repo_ready.d29a_token_bucket_241 import (
    AcquireResult,
    BucketSnapshot,
    TokenBucketLimiter,
)


def test_new_bucket_starts_full_and_allows_burst():
    limiter = TokenBucketLimiter(rate=1.0, burst=3)
    results = [limiter.acquire("a", now=0.0) for _ in range(3)]
    assert all(r.allowed for r in results)
    assert [r.tokens for r in results] == [2.0, 1.0, 0.0]
    denied = limiter.acquire("a", now=0.0)
    assert denied.allowed is False
    assert denied.wait_seconds == pytest.approx(1.0)


def test_refill_is_linear_and_capped_at_burst():
    limiter = TokenBucketLimiter(rate=2.0, burst=4)
    for _ in range(4):
        limiter.acquire("k", now=0.0)
    assert limiter.available("k", now=0.25) == pytest.approx(0.5)
    assert limiter.available("k", now=1.0) == pytest.approx(2.0)
    assert limiter.available("k", now=1000.0) == 4.0


def test_acquire_after_refill_spends_refilled_tokens():
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    assert limiter.acquire("k", now=0.0).allowed
    assert not limiter.acquire("k", now=0.5).allowed
    result = limiter.acquire("k", now=1.0)
    assert result == AcquireResult(key="k", allowed=True, tokens=0.0, wait_seconds=0.0)


def test_keys_are_independent():
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    assert limiter.acquire("a", now=0.0).allowed
    assert not limiter.acquire("a", now=0.0).allowed
    assert limiter.acquire("b", now=0.0).allowed


def test_cost_larger_than_one_and_wait_time():
    limiter = TokenBucketLimiter(rate=2.0, burst=5)
    assert limiter.wait_time("k", now=0.0, cost=5) == 0.0
    limiter.acquire("k", now=0.0, cost=4)
    assert limiter.wait_time("k", now=0.0, cost=3) == pytest.approx(1.0)
    assert limiter.wait_time("k", now=0.5, cost=3) == pytest.approx(0.5)
    assert limiter.wait_time("k", now=1.0, cost=3) == pytest.approx(0.0)
    denied = limiter.acquire("k", now=0.0, cost=3)
    assert denied.allowed is False
    assert denied.wait_seconds == pytest.approx(1.0)
    assert denied.tokens == pytest.approx(1.0)


def test_wait_time_and_available_do_not_mutate_state():
    limiter = TokenBucketLimiter(rate=1.0, burst=2)
    limiter.acquire("k", now=0.0, cost=2)
    assert limiter.wait_time("k", now=0.5) == pytest.approx(0.5)
    assert limiter.available("k", now=0.5) == pytest.approx(0.5)
    assert limiter.available("k", now=1.0) == pytest.approx(1.0)


def test_unknown_key_queries_do_not_create_state():
    limiter = TokenBucketLimiter(rate=1.0, burst=2)
    assert limiter.available("ghost", now=0.0) == 2.0
    assert limiter.wait_time("ghost", now=0.0) == 0.0
    assert limiter.keys() == []


def test_reset_restores_full_bucket_and_unknown_reset_is_noop():
    limiter = TokenBucketLimiter(rate=1.0, burst=2)
    limiter.acquire("k", now=0.0, cost=2)
    limiter.reset("k")
    assert limiter.available("k", now=0.0) == 2.0
    limiter.reset("never-seen")
    assert limiter.keys() == []


def test_keys_and_snapshot_are_sorted():
    limiter = TokenBucketLimiter(rate=1.0, burst=3)
    limiter.acquire("zeta", now=0.0)
    limiter.acquire("alpha", now=0.0, cost=2)
    limiter.acquire("mid", now=0.0)
    assert limiter.keys() == ["alpha", "mid", "zeta"]
    assert limiter.snapshot(now=1.0) == [
        BucketSnapshot(key="alpha", tokens=2.0, capacity=3),
        BucketSnapshot(key="mid", tokens=3.0, capacity=3),
        BucketSnapshot(key="zeta", tokens=3.0, capacity=3),
    ]


def test_snapshot_empty_when_no_keys():
    assert TokenBucketLimiter(rate=1.0, burst=1).snapshot(now=0.0) == []


def test_acquire_many_applies_in_order():
    limiter = TokenBucketLimiter(rate=1.0, burst=2)
    results = limiter.acquire_many([("a", 1), ("a", 1), ("a", 1), ("b", 2)], now=0.0)
    assert [r.allowed for r in results] == [True, True, False, True]
    assert [r.key for r in results] == ["a", "a", "a", "b"]


def test_acquire_many_empty_returns_empty_list():
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    assert limiter.acquire_many([], now=0.0) == []
    assert limiter.keys() == []


def test_acquire_many_accepts_lists_as_records():
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    results = limiter.acquire_many([["a", 1]], now=0.0)
    assert results[0].allowed is True


@pytest.mark.parametrize(
    "records",
    [
        [("ok", 1), ("bad",)],
        [("ok", 1), ("bad", 1, 2)],
        [("ok", 1), "bad"],
        [("ok", 1), (3, 1)],
        [("ok", 1), ("", 1)],
        [("ok", 1), ("bad", 0)],
        [("ok", 1), ("bad", 9)],
        [("ok", 1), ("bad", 1.0)],
        [("ok", 1), ("bad", True)],
    ],
)
def test_acquire_many_rejects_malformed_records_without_partial_effects(records):
    limiter = TokenBucketLimiter(rate=1.0, burst=3)
    with pytest.raises((TypeError, ValueError)):
        limiter.acquire_many(records, now=0.0)
    assert limiter.keys() == []
    assert limiter.available("ok", now=0.0) == 3.0


@pytest.mark.parametrize(
    ("rate", "burst"),
    [(0, 1), (-1.0, 1), (math.nan, 1), (math.inf, 1), (1.0, 0), (1.0, -2)],
)
def test_constructor_rejects_invalid_values(rate, burst):
    with pytest.raises(ValueError):
        TokenBucketLimiter(rate=rate, burst=burst)


@pytest.mark.parametrize(
    ("rate", "burst"),
    [("1", 1), (None, 1), (True, 1), (1.0, 1.0), (1.0, True), (1.0, "2")],
)
def test_constructor_rejects_wrong_types(rate, burst):
    with pytest.raises(TypeError):
        TokenBucketLimiter(rate=rate, burst=burst)


def test_properties_expose_configuration():
    limiter = TokenBucketLimiter(rate=3, burst=7)
    assert limiter.rate == 3.0
    assert isinstance(limiter.rate, float)
    assert limiter.burst == 7


@pytest.mark.parametrize("key", ["", None, 1, b"k"])
def test_invalid_keys_are_rejected(key):
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    with pytest.raises((TypeError, ValueError)):
        limiter.acquire(key, now=0.0)
    with pytest.raises((TypeError, ValueError)):
        limiter.available(key, now=0.0)
    with pytest.raises((TypeError, ValueError)):
        limiter.reset(key)


@pytest.mark.parametrize("now", [math.nan, math.inf, -math.inf])
def test_non_finite_time_is_rejected(now):
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    with pytest.raises(ValueError):
        limiter.acquire("k", now=now)


@pytest.mark.parametrize("now", ["0", None, True])
def test_non_numeric_time_is_rejected(now):
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    with pytest.raises(TypeError):
        limiter.acquire("k", now=now)
    with pytest.raises(TypeError):
        limiter.snapshot(now=now)


def test_time_going_backwards_for_a_key_is_rejected():
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    limiter.acquire("k", now=5.0)
    with pytest.raises(ValueError):
        limiter.acquire("k", now=4.0)
    with pytest.raises(ValueError):
        limiter.available("k", now=4.0)
    # Other keys are unaffected by this key's clock.
    assert limiter.acquire("other", now=0.0).allowed


@pytest.mark.parametrize("cost", [0, -1, True, 1.0, "1", None])
def test_invalid_cost_is_rejected(cost):
    limiter = TokenBucketLimiter(rate=1.0, burst=5)
    with pytest.raises((TypeError, ValueError)):
        limiter.acquire("k", now=0.0, cost=cost)
    with pytest.raises((TypeError, ValueError)):
        limiter.wait_time("k", now=0.0, cost=cost)


def test_cost_above_burst_is_rejected_because_it_can_never_succeed():
    limiter = TokenBucketLimiter(rate=1.0, burst=2)
    with pytest.raises(ValueError):
        limiter.acquire("k", now=0.0, cost=3)
    with pytest.raises(ValueError):
        limiter.wait_time("k", now=0.0, cost=3)
    assert limiter.keys() == []


def test_identical_sequences_are_deterministic():
    def run() -> list[tuple[bool, float, float]]:
        limiter = TokenBucketLimiter(rate=0.3, burst=2)
        out = []
        for step, key in enumerate(["a", "b", "a", "a", "b", "a"]):
            r = limiter.acquire(key, now=step * 0.7)
            out.append((r.allowed, round(r.tokens, 9), round(r.wait_seconds, 9)))
        return out

    assert run() == run()


def test_float_rounding_does_not_deny_an_exactly_refilled_token():
    limiter = TokenBucketLimiter(rate=0.1, burst=1)
    assert limiter.acquire("k", now=0.0).allowed
    # Ten steps of 1.0 seconds should refill exactly one token at rate 0.1.
    assert limiter.acquire("k", now=10.0).allowed


def test_results_are_frozen_dataclasses():
    limiter = TokenBucketLimiter(rate=1.0, burst=1)
    result = limiter.acquire("k", now=0.0)
    with pytest.raises(AttributeError):
        result.allowed = False  # type: ignore[misc]
