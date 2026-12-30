from __future__ import annotations

import math

import pytest

from repo_ready.d30a_token_bucket_221 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    process_requests,
    refill,
    wait_time,
)

CONFIG = BucketConfig(capacity=5, refill_rate=2)


# --- BucketConfig ---------------------------------------------------------


def test_config_accepts_ints_and_floats():
    assert BucketConfig(capacity=1, refill_rate=0.5).capacity == 1
    assert BucketConfig(capacity=2.5, refill_rate=3).refill_rate == 3


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [0, -1, -0.5])
def test_config_rejects_non_positive(field, value):
    kwargs = {"capacity": 5, "refill_rate": 1, field: value}
    with pytest.raises(ValueError, match=field):
        BucketConfig(**kwargs)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_config_rejects_non_finite(field, value):
    kwargs = {"capacity": 5, "refill_rate": 1, field: value}
    with pytest.raises(ValueError, match="finite"):
        BucketConfig(**kwargs)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [True, False, "5", None, [5]])
def test_config_rejects_non_numbers(field, value):
    kwargs = {"capacity": 5, "refill_rate": 1, field: value}
    with pytest.raises(TypeError, match=field):
        BucketConfig(**kwargs)


# --- refill / wait_time ---------------------------------------------------


def test_refill_adds_rate_times_elapsed():
    assert refill(1.0, 1.5, CONFIG) == 4.0


def test_refill_caps_at_capacity():
    result = refill(4.0, 100, CONFIG)
    assert result == 5.0
    assert isinstance(result, float)


def test_refill_zero_elapsed_is_identity():
    assert refill(0.0, 0, CONFIG) == 0.0
    assert refill(5.0, 0, CONFIG) == 5.0


@pytest.mark.parametrize(
    ("tokens", "elapsed", "error"),
    [
        (-1, 1, ValueError),
        (1, -1, ValueError),
        (6, 0, ValueError),
        (math.nan, 1, ValueError),
        (1, math.inf, ValueError),
        (True, 1, TypeError),
        (1, "1", TypeError),
    ],
)
def test_refill_rejects_invalid(tokens, elapsed, error):
    with pytest.raises(error):
        refill(tokens, elapsed, CONFIG)


def test_wait_time_zero_when_enough_tokens():
    assert wait_time(3.0, 3, CONFIG) == 0.0
    assert wait_time(5.0, 1, CONFIG) == 0.0


def test_wait_time_is_deficit_over_rate():
    assert wait_time(0.0, 5, CONFIG) == 2.5
    assert wait_time(1.0, 2, CONFIG) == 0.5


@pytest.mark.parametrize(
    ("tokens", "cost", "error"),
    [
        (1, 0, ValueError),
        (1, -1, ValueError),
        (1, 5.0001, ValueError),
        (1, math.nan, ValueError),
        (-0.1, 1, ValueError),
        (5.5, 1, ValueError),
        (1, True, TypeError),
        (None, 1, TypeError),
    ],
)
def test_wait_time_rejects_invalid(tokens, cost, error):
    with pytest.raises(error):
        wait_time(tokens, cost, CONFIG)


# --- TokenBucketLimiter ---------------------------------------------------


def test_limiter_requires_config():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 5, "refill_rate": 1})


def test_new_key_starts_full_and_snapshot_empty():
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.config is CONFIG
    assert limiter.snapshot() == ()
    assert limiter.peek("a", 0) == 5.0
    assert limiter.snapshot() == ()


def test_burst_up_to_capacity_then_denied():
    limiter = TokenBucketLimiter(CONFIG)
    decisions = [limiter.acquire("a", 0) for _ in range(6)]
    assert [d.allowed for d in decisions] == [True] * 5 + [False]
    assert decisions[4].remaining == 0.0
    assert decisions[5] == Decision(
        key="a", at=0.0, cost=1.0, allowed=False, remaining=0.0, wait_seconds=0.5
    )


def test_waiting_reported_time_allows_request():
    limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=3))
    assert limiter.acquire("a", 0).allowed
    wait = limiter.wait_time("a", 0)
    assert wait == pytest.approx(1 / 3)
    assert not limiter.acquire("a", wait / 2).allowed
    assert limiter.acquire("a", wait).allowed


def test_full_capacity_cost_allowed():
    limiter = TokenBucketLimiter(CONFIG)
    decision = limiter.acquire("a", 0, cost=5)
    assert decision.allowed
    assert decision.remaining == 0.0
    assert limiter.wait_time("a", 0, cost=5) == 2.5


def test_denied_request_keeps_tokens_but_records_refill():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=5)
    denied = limiter.acquire("a", 1, cost=3)
    assert not denied.allowed
    assert denied.remaining == 2.0
    assert denied.wait_seconds == 0.5
    assert limiter.snapshot() == (("a", BucketState(tokens=2.0, updated_at=1.0)),)


def test_refill_never_exceeds_burst_ceiling():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0)
    assert limiter.peek("a", 1000) == 5.0


def test_keys_are_independent_and_snapshot_sorted():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("zeta", 0, cost=5)
    limiter.acquire("alpha", 0, cost=2)
    limiter.acquire("mid", 0)
    assert [key for key, _ in limiter.snapshot()] == ["alpha", "mid", "zeta"]
    assert limiter.peek("zeta", 0) == 0.0
    assert limiter.peek("alpha", 0) == 3.0


def test_reset_restores_full_bucket():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 10, cost=5)
    limiter.reset("a")
    limiter.reset("never-used")
    assert limiter.snapshot() == ()
    assert limiter.acquire("a", 0, cost=5).allowed


def test_time_going_backwards_rejected():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.acquire("a", 4.999)
    assert limiter.acquire("b", 0).allowed


@pytest.mark.parametrize(
    ("key", "error"),
    [
        ("", ValueError),
        (" a", ValueError),
        ("a\n", ValueError),
        ("\t", ValueError),
        (1, TypeError),
        (None, TypeError),
        (b"a", TypeError),
    ],
)
def test_invalid_keys_rejected(key, error):
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(error):
        limiter.acquire(key, 0)
    with pytest.raises(error):
        limiter.peek(key, 0)
    with pytest.raises(error):
        limiter.reset(key)


@pytest.mark.parametrize(
    ("now", "error"),
    [
        (-1, ValueError),
        (math.inf, ValueError),
        (math.nan, ValueError),
        (10**400, ValueError),
        (True, TypeError),
        ("0", TypeError),
    ],
)
def test_invalid_now_rejected(now, error):
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(error):
        limiter.acquire("a", now)
    assert limiter.snapshot() == ()


@pytest.mark.parametrize(
    ("cost", "error"),
    [
        (0, ValueError),
        (-1, ValueError),
        (6, ValueError),
        (math.inf, ValueError),
        (False, TypeError),
    ],
)
def test_invalid_cost_rejected_without_state_change(cost, error):
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(error):
        limiter.acquire("a", 0, cost=cost)
    with pytest.raises(error):
        limiter.wait_time("a", 0, cost=cost)
    assert limiter.snapshot() == ()


# --- process_requests -----------------------------------------------------


def test_process_requests_empty():
    assert process_requests(CONFIG, []) == []
    assert process_requests(CONFIG, iter(())) == []


def test_process_requests_orders_by_time_with_stable_ties():
    records = [
        {"key": "b", "at": 1},
        {"key": "a", "at": 0, "cost": 5},
        {"key": "a", "at": 1, "cost": 2},
        {"key": "a", "at": 1, "cost": 1},
    ]
    decisions = process_requests(CONFIG, records)
    assert [(d.key, d.at, d.cost, d.allowed) for d in decisions] == [
        ("a", 0.0, 5.0, True),
        ("b", 1.0, 1.0, True),
        ("a", 1.0, 2.0, True),
        ("a", 1.0, 1.0, False),
    ]
    assert decisions[3].wait_seconds == 0.5


def test_process_requests_is_deterministic():
    records = [{"key": f"k{i % 3}", "at": i * 0.25, "cost": 1 + i % 2} for i in range(20)]
    assert process_requests(CONFIG, records) == process_requests(CONFIG, list(records))


@pytest.mark.parametrize(
    ("record", "error", "message"),
    [
        ("a", TypeError, "record 1 must be a mapping"),
        ({"key": "a"}, ValueError, "missing field 'at'"),
        ({"at": 0}, ValueError, "missing field 'key'"),
        ({"key": "a", "at": 0, "extra": 1}, ValueError, "unknown fields"),
        ({"key": "", "at": 0}, ValueError, "record 1: key"),
        ({"key": 3, "at": 0}, TypeError, "record 1: key"),
        ({"key": "a", "at": -1}, ValueError, "record 1: at"),
        ({"key": "a", "at": "0"}, TypeError, "record 1: at"),
        ({"key": "a", "at": math.nan}, ValueError, "record 1: at"),
        ({"key": "a", "at": 0, "cost": 0}, ValueError, "record 1: cost"),
        ({"key": "a", "at": 0, "cost": 9}, ValueError, "record 1: cost"),
        ({"key": "a", "at": 0, "cost": True}, TypeError, "record 1: cost"),
    ],
)
def test_process_requests_rejects_malformed_records(record, error, message):
    with pytest.raises(error, match=message):
        process_requests(CONFIG, [{"key": "ok", "at": 0}, record])


@pytest.mark.parametrize("records", ["abc", b"abc", {"key": "a", "at": 0}])
def test_process_requests_rejects_non_list_input(records):
    with pytest.raises(TypeError):
        process_requests(CONFIG, records)
