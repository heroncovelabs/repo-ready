"""Deterministic unit tests for repo_ready.d29a_token_bucket_151."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d29a_token_bucket_151 import (
    AcquireResult,
    BucketSpec,
    MultiKeyTokenBucket,
    estimate_wait,
    refill_tokens,
    simulate_requests,
)


def _spec(capacity: float = 3, refill_rate: float = 1) -> BucketSpec:
    return BucketSpec(capacity=capacity, refill_rate=refill_rate)


# --- BucketSpec -------------------------------------------------------------


def test_spec_normalises_numbers_to_float():
    spec = BucketSpec(capacity=4, refill_rate=2)
    assert spec.capacity == 4.0 and isinstance(spec.capacity, float)
    assert spec.refill_rate == 2.0 and isinstance(spec.refill_rate, float)


@pytest.mark.parametrize("capacity", [0, -1, 0.0])
def test_spec_rejects_non_positive_capacity(capacity):
    with pytest.raises(ValueError, match="capacity must be positive"):
        BucketSpec(capacity=capacity, refill_rate=1)


@pytest.mark.parametrize("refill_rate", [0, -0.5])
def test_spec_rejects_non_positive_refill_rate(refill_rate):
    with pytest.raises(ValueError, match="refill_rate must be positive"):
        BucketSpec(capacity=1, refill_rate=refill_rate)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_spec_rejects_non_finite(value):
    with pytest.raises(ValueError, match="must be finite"):
        BucketSpec(capacity=value, refill_rate=1)
    with pytest.raises(ValueError, match="must be finite"):
        BucketSpec(capacity=1, refill_rate=value)


@pytest.mark.parametrize("value", ["3", None, True, [1]])
def test_spec_rejects_non_numbers(value):
    with pytest.raises(TypeError, match="must be a real number"):
        BucketSpec(capacity=value, refill_rate=1)


def test_spec_is_frozen():
    spec = _spec()
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.capacity = 10  # type: ignore[misc]


# --- refill_tokens ----------------------------------------------------------


def test_refill_adds_elapsed_times_rate():
    assert refill_tokens(0, 1.5, _spec(10, 2)) == 3.0


def test_refill_caps_at_capacity():
    assert refill_tokens(2, 100, _spec(3, 1)) == 3.0


def test_refill_zero_elapsed_is_identity():
    assert refill_tokens(1.25, 0, _spec()) == 1.25


def test_refill_rejects_negative_elapsed():
    with pytest.raises(ValueError, match="elapsed must not be negative"):
        refill_tokens(1, -0.1, _spec())


@pytest.mark.parametrize("tokens", [-1, 4])
def test_refill_rejects_tokens_outside_range(tokens):
    with pytest.raises(ValueError, match="tokens must be within"):
        refill_tokens(tokens, 1, _spec(3, 1))


def test_refill_rejects_wrong_spec_type():
    with pytest.raises(TypeError, match="spec must be a BucketSpec"):
        refill_tokens(1, 1, {"capacity": 3})  # type: ignore[arg-type]


# --- estimate_wait ----------------------------------------------------------


def test_estimate_wait_zero_when_affordable():
    assert estimate_wait(2, 2, _spec(3, 1)) == 0.0


def test_estimate_wait_is_deficit_over_rate():
    assert estimate_wait(0.5, 2, _spec(3, 0.5)) == 3.0


def test_estimate_wait_rejects_cost_above_capacity():
    with pytest.raises(ValueError, match="exceeds burst capacity"):
        estimate_wait(0, 4, _spec(3, 1))


def test_estimate_wait_rejects_non_positive_cost():
    with pytest.raises(ValueError, match="cost must be positive"):
        estimate_wait(1, 0, _spec())


def test_estimate_wait_rejects_bad_balance():
    with pytest.raises(ValueError, match="tokens must be within"):
        estimate_wait(5, 1, _spec(3, 1))


# --- MultiKeyTokenBucket construction ---------------------------------------


def test_limiter_requires_bucket_spec():
    with pytest.raises(TypeError, match="spec must be a BucketSpec"):
        MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]


def test_limiter_exposes_spec_and_no_keys_initially():
    spec = _spec()
    limiter = MultiKeyTokenBucket(spec)
    assert limiter.spec is spec
    assert limiter.keys() == ()


# --- try_acquire ------------------------------------------------------------


def test_new_key_starts_full_and_burst_is_allowed():
    limiter = MultiKeyTokenBucket(_spec(capacity=3, refill_rate=1))
    results = [limiter.try_acquire("a", 0) for _ in range(3)]
    assert all(r.allowed for r in results)
    assert [r.tokens_after for r in results] == [2.0, 1.0, 0.0]
    assert all(r.retry_after == 0.0 for r in results)


def test_denied_request_reports_retry_after_without_consuming():
    limiter = MultiKeyTokenBucket(_spec(capacity=1, refill_rate=0.5))
    assert limiter.try_acquire("a", 0).allowed
    denied = limiter.try_acquire("a", 0)
    assert denied == AcquireResult("a", False, 0.0, 2.0)
    # Still empty, so the next denial reports the same wait.
    assert limiter.try_acquire("a", 0).retry_after == 2.0


def test_tokens_refill_over_time():
    limiter = MultiKeyTokenBucket(_spec(capacity=2, refill_rate=1))
    limiter.try_acquire("a", 0)
    limiter.try_acquire("a", 0)
    assert not limiter.try_acquire("a", 0.5).allowed
    result = limiter.try_acquire("a", 1.0)
    assert result.allowed
    assert result.tokens_after == pytest.approx(0.0)


def test_refill_never_exceeds_burst_ceiling():
    limiter = MultiKeyTokenBucket(_spec(capacity=2, refill_rate=10))
    limiter.try_acquire("a", 0)
    assert limiter.available("a", 1000) == 2.0


def test_keys_are_independent():
    limiter = MultiKeyTokenBucket(_spec(capacity=1, refill_rate=1))
    assert limiter.try_acquire("a", 0).allowed
    assert not limiter.try_acquire("a", 0).allowed
    assert limiter.try_acquire("b", 0).allowed
    assert limiter.keys() == ("a", "b")


def test_custom_cost_consumes_multiple_tokens():
    limiter = MultiKeyTokenBucket(_spec(capacity=5, refill_rate=1))
    result = limiter.try_acquire("a", 0, cost=3)
    assert result == AcquireResult("a", True, 2.0, 0.0)
    denied = limiter.try_acquire("a", 0, cost=3)
    assert not denied.allowed
    assert denied.retry_after == pytest.approx(1.0)


def test_boundary_cost_equal_to_capacity_is_accepted():
    limiter = MultiKeyTokenBucket(_spec(capacity=2, refill_rate=1))
    assert limiter.try_acquire("a", 0, cost=2).allowed


def test_cost_above_capacity_is_rejected():
    limiter = MultiKeyTokenBucket(_spec(capacity=2, refill_rate=1))
    with pytest.raises(ValueError, match="exceeds burst capacity"):
        limiter.try_acquire("a", 0, cost=2.5)


@pytest.mark.parametrize("cost", [0, -1])
def test_non_positive_cost_is_rejected(cost):
    limiter = MultiKeyTokenBucket(_spec())
    with pytest.raises(ValueError, match="cost must be positive"):
        limiter.try_acquire("a", 0, cost=cost)


def test_non_numeric_cost_is_rejected():
    limiter = MultiKeyTokenBucket(_spec())
    with pytest.raises(TypeError, match="cost must be a real number"):
        limiter.try_acquire("a", 0, cost="1")  # type: ignore[arg-type]


def test_rejected_cost_does_not_create_key_state():
    limiter = MultiKeyTokenBucket(_spec(capacity=1))
    with pytest.raises(ValueError):
        limiter.try_acquire("ghost", 0, cost=5)
    assert limiter.keys() == ()


# --- key and time validation ------------------------------------------------


@pytest.mark.parametrize("key", ["", "   "])
def test_empty_key_is_rejected(key):
    with pytest.raises(ValueError, match="non-empty"):
        MultiKeyTokenBucket(_spec()).try_acquire(key, 0)


@pytest.mark.parametrize("key", [None, 1, b"a"])
def test_non_string_key_is_rejected(key):
    with pytest.raises(TypeError, match="key must be a string"):
        MultiKeyTokenBucket(_spec()).try_acquire(key, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("now", [float("nan"), float("inf")])
def test_non_finite_now_is_rejected(now):
    with pytest.raises(ValueError, match="now must be finite"):
        MultiKeyTokenBucket(_spec()).try_acquire("a", now)


def test_bool_now_is_rejected():
    with pytest.raises(TypeError, match="now must be a real number"):
        MultiKeyTokenBucket(_spec()).try_acquire("a", True)  # type: ignore[arg-type]


def test_time_going_backwards_for_a_key_is_rejected():
    limiter = MultiKeyTokenBucket(_spec())
    limiter.try_acquire("a", 5)
    with pytest.raises(ValueError, match="must not be before"):
        limiter.try_acquire("a", 4)
    with pytest.raises(ValueError, match="must not be before"):
        limiter.available("a", 4)


def test_time_going_backwards_is_allowed_for_other_keys():
    limiter = MultiKeyTokenBucket(_spec())
    limiter.try_acquire("a", 5)
    assert limiter.try_acquire("b", 1).allowed


# --- available and wait_time ------------------------------------------------


def test_available_does_not_consume():
    limiter = MultiKeyTokenBucket(_spec(capacity=2, refill_rate=1))
    assert limiter.available("a", 0) == 2.0
    assert limiter.available("a", 0) == 2.0
    assert limiter.keys() == ()


def test_wait_time_is_zero_when_affordable_and_does_not_consume():
    limiter = MultiKeyTokenBucket(_spec(capacity=1, refill_rate=2))
    assert limiter.wait_time("a", 0) == 0.0
    assert limiter.try_acquire("a", 0).allowed
    assert limiter.wait_time("a", 0) == pytest.approx(0.5)
    assert limiter.wait_time("a", 0.25) == pytest.approx(0.25)
    assert limiter.wait_time("a", 0.5) == 0.0
    assert limiter.keys() == ("a",)


def test_wait_time_matches_retry_after():
    limiter = MultiKeyTokenBucket(_spec(capacity=4, refill_rate=2))
    limiter.try_acquire("a", 0, cost=4)
    predicted = limiter.wait_time("a", 0, cost=3)
    result = limiter.try_acquire("a", 0, cost=3)
    assert result.retry_after == pytest.approx(predicted) == pytest.approx(1.5)


def test_wait_time_validates_cost():
    limiter = MultiKeyTokenBucket(_spec(capacity=2))
    with pytest.raises(ValueError, match="exceeds burst capacity"):
        limiter.wait_time("a", 0, cost=3)


# --- simulate_requests ------------------------------------------------------


def test_simulate_empty_records_returns_empty_tuple():
    assert simulate_requests(_spec(), []) == ()


def test_simulate_returns_results_in_input_order():
    records = [
        {"key": "a", "at": 0},
        {"key": "a", "at": 0},
        {"key": "a", "at": 0},
        {"key": "a", "at": 0},
    ]
    results = simulate_requests(_spec(capacity=3, refill_rate=1), records)
    assert [r.allowed for r in results] == [True, True, True, False]
    assert results[3].retry_after == pytest.approx(1.0)


def test_simulate_processes_by_time_then_key_regardless_of_input_order():
    spec = _spec(capacity=1, refill_rate=1)
    forward = [{"key": "a", "at": 0}, {"key": "b", "at": 0}, {"key": "a", "at": 1}]
    shuffled = [forward[2], forward[1], forward[0]]
    first = simulate_requests(spec, forward)
    second = simulate_requests(spec, shuffled)
    assert [r.allowed for r in first] == [True, True, True]
    assert [r.allowed for r in second] == [True, True, True]
    assert second == tuple(reversed(first))


def test_simulate_same_time_same_key_uses_input_position_for_ties():
    spec = _spec(capacity=1, refill_rate=1)
    records = [
        {"key": "a", "at": 0, "cost": 1},
        {"key": "a", "at": 0, "cost": 1},
    ]
    results = simulate_requests(spec, records)
    assert [r.allowed for r in results] == [True, False]


def test_simulate_uses_default_and_explicit_cost():
    spec = _spec(capacity=3, refill_rate=1)
    records = [{"key": "a", "at": 0, "cost": 2}, {"key": "a", "at": 0}]
    results = simulate_requests(spec, records)
    assert [r.allowed for r in results] == [True, True]
    assert results[1].tokens_after == 0.0


def test_simulate_accepts_any_iterable_of_mappings():
    spec = _spec(capacity=1)
    records = iter([{"key": "a", "at": 0}])
    assert simulate_requests(spec, records)[0].allowed


def test_simulate_rejects_non_mapping_record():
    with pytest.raises(TypeError, match="record 1 must be a mapping"):
        simulate_requests(_spec(), [{"key": "a", "at": 0}, ("a", 0)])


def test_simulate_rejects_missing_fields():
    with pytest.raises(ValueError, match="record 0 is missing 'key'"):
        simulate_requests(_spec(), [{"at": 0}])
    with pytest.raises(ValueError, match="record 0 is missing 'at'"):
        simulate_requests(_spec(), [{"key": "a"}])


def test_simulate_rejects_unknown_fields():
    with pytest.raises(ValueError, match="unknown fields"):
        simulate_requests(_spec(), [{"key": "a", "at": 0, "weight": 2}])


def test_simulate_rejects_malformed_values():
    with pytest.raises(ValueError, match="key must be a non-empty string"):
        simulate_requests(_spec(), [{"key": " ", "at": 0}])
    with pytest.raises(TypeError, match="key must be a string"):
        simulate_requests(_spec(), [{"key": 7, "at": 0}])
    with pytest.raises(TypeError, match="record 0 at must be a real number"):
        simulate_requests(_spec(), [{"key": "a", "at": "0"}])
    with pytest.raises(ValueError, match="record 0 at must be finite"):
        simulate_requests(_spec(), [{"key": "a", "at": float("nan")}])
    with pytest.raises(TypeError, match="record 0 cost must be a real number"):
        simulate_requests(_spec(), [{"key": "a", "at": 0, "cost": None}])


def test_simulate_rejects_non_positive_and_oversized_cost():
    with pytest.raises(ValueError, match="cost must be positive"):
        simulate_requests(_spec(), [{"key": "a", "at": 0, "cost": 0}])
    with pytest.raises(ValueError, match="exceeds burst capacity"):
        simulate_requests(_spec(capacity=2), [{"key": "a", "at": 0, "cost": 3}])


def test_simulate_rejects_string_records_and_bad_spec():
    with pytest.raises(TypeError, match="records must be an iterable of mappings"):
        simulate_requests(_spec(), "abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="records must be an iterable of mappings"):
        simulate_requests(_spec(), {"key": "a", "at": 0})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="spec must be a BucketSpec"):
        simulate_requests("nope", [])  # type: ignore[arg-type]


def test_simulate_sorts_out_of_order_records_for_same_key():
    # Records are replayed by time, so the earlier request at t=1 runs first
    # and the t=2 request is refilled by one token; results keep input order.
    records = [{"key": "a", "at": 2}, {"key": "a", "at": 1}]
    results = simulate_requests(_spec(capacity=1, refill_rate=1), records)
    assert [r.allowed for r in results] == [True, True]
    assert results[0].tokens_after == 0.0
