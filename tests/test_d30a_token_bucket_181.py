from __future__ import annotations

import math

import pytest

from repo_ready.d30a_token_bucket_181 import (
    BucketConfig,
    BucketState,
    Decision,
    Request,
    TokenBucketLimiter,
    parse_requests,
    refill,
    simulate,
    wait_time,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)


# --- BucketConfig / BucketState -------------------------------------------------


def test_config_accepts_ints_and_floats() -> None:
    config = BucketConfig(capacity=2.5, refill_rate=0.5)
    assert config.capacity == 2.5
    assert config.refill_rate == 0.5


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [0, -1, -0.5])
def test_config_rejects_non_positive(field: str, value: float) -> None:
    kwargs = {"capacity": 1, "refill_rate": 1, field: value}
    with pytest.raises(ValueError, match=field):
        BucketConfig(**kwargs)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_config_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        BucketConfig(capacity=value, refill_rate=1)


@pytest.mark.parametrize("value", [True, "1", None, [1]])
def test_config_rejects_non_numbers(value: object) -> None:
    with pytest.raises(TypeError, match="refill_rate"):
        BucketConfig(capacity=1, refill_rate=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("tokens", "updated_at", "error"),
    [(-1, 0, ValueError), (0, -0.5, ValueError), (math.nan, 0, ValueError), (False, 0, TypeError)],
)
def test_state_rejects_invalid_values(tokens: object, updated_at: object, error: type) -> None:
    with pytest.raises(error):
        BucketState(tokens=tokens, updated_at=updated_at)  # type: ignore[arg-type]


# --- refill ---------------------------------------------------------------------


def test_refill_adds_elapsed_tokens() -> None:
    assert refill(CONFIG, BucketState(tokens=1, updated_at=10), 11) == BucketState(3, 11)


def test_refill_caps_at_capacity() -> None:
    assert refill(CONFIG, BucketState(tokens=3, updated_at=0), 100).tokens == 4


def test_refill_zero_elapsed_is_identity() -> None:
    assert refill(CONFIG, BucketState(tokens=1.5, updated_at=5), 5) == BucketState(1.5, 5)


def test_refill_rejects_time_going_backwards() -> None:
    with pytest.raises(ValueError, match="earlier"):
        refill(CONFIG, BucketState(tokens=1, updated_at=5), 4.5)


def test_refill_rejects_bad_config_and_now() -> None:
    with pytest.raises(TypeError, match="BucketConfig"):
        refill({"capacity": 1}, BucketState(0, 0), 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BucketState"):
        refill(CONFIG, {"tokens": 0, "updated_at": 0}, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="now"):
        refill(CONFIG, BucketState(0, 0), -1)
    with pytest.raises(TypeError, match="now"):
        refill(CONFIG, BucketState(0, 0), "1")  # type: ignore[arg-type]


# --- wait_time ------------------------------------------------------------------


def test_wait_time_is_zero_when_affordable() -> None:
    assert wait_time(CONFIG, 4, 4) == 0.0
    assert wait_time(CONFIG, 1, 1) == 0.0


def test_wait_time_for_deficit() -> None:
    assert wait_time(CONFIG, 0, 1) == 0.5
    assert wait_time(CONFIG, 1, 4) == 1.5


@pytest.mark.parametrize("cost", [0, -1, 4.5, math.inf, math.nan])
def test_wait_time_rejects_bad_cost(cost: float) -> None:
    with pytest.raises(ValueError, match="cost"):
        wait_time(CONFIG, 0, cost)


@pytest.mark.parametrize("tokens", [-0.1, 4.5])
def test_wait_time_rejects_tokens_out_of_range(tokens: float) -> None:
    with pytest.raises(ValueError, match="tokens"):
        wait_time(CONFIG, tokens, 1)


# --- TokenBucketLimiter ---------------------------------------------------------


def test_new_key_starts_full_and_allows_burst() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    decisions = [limiter.acquire("a", 0) for _ in range(5)]
    assert [d.allowed for d in decisions] == [True, True, True, True, False]
    assert decisions[3].remaining == 0
    assert decisions[4] == Decision("a", 0, 1, False, 0, 0.5)


def test_acquire_refills_over_time() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.acquire("a", 0, cost=4).allowed
    assert not limiter.acquire("a", 0.25).allowed
    decision = limiter.acquire("a", 0.5)
    assert decision.allowed
    assert decision.remaining == 0


def test_denied_request_consumes_nothing() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=3)
    denied = limiter.acquire("a", 0, cost=2)
    assert not denied.allowed
    assert denied.remaining == 1
    assert denied.wait_seconds == 0.5
    assert limiter.acquire("a", 0.5, cost=2).allowed


def test_keys_are_independent() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=4)
    assert limiter.acquire("b", 0, cost=4).allowed
    assert limiter.peek("a", 0) == 0
    assert limiter.peek("c", 0) == 4


def test_peek_does_not_consume_or_create() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.peek("a", 1) == 4
    assert limiter.snapshot(1) == ()


def test_snapshot_is_sorted_and_refilled() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("zeta", 0, cost=4)
    limiter.acquire("alpha", 0, cost=1)
    limiter.acquire("Mid", 0, cost=2)
    assert limiter.snapshot(0.5) == (("Mid", 3), ("alpha", 4), ("zeta", 1))


def test_reset_restores_full_bucket() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=4)
    limiter.reset("a")
    limiter.reset("unknown")
    assert limiter.peek("a", 0) == 4
    assert limiter.snapshot(0) == ()


def test_limiter_rejects_clock_going_backwards() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.acquire("b", 4)
    with pytest.raises(ValueError, match="earlier"):
        limiter.peek("a", 4.9)
    with pytest.raises(ValueError, match="earlier"):
        limiter.snapshot(1)


def test_limiter_rejects_cost_above_burst_ceiling() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError, match="capacity"):
        limiter.acquire("a", 0, cost=5)
    assert limiter.snapshot(0) == ()


def test_limiter_requires_config() -> None:
    with pytest.raises(TypeError, match="BucketConfig"):
        TokenBucketLimiter(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "key",
    ["", " a", "a ", "a\n", "-a", "a b", "a,b", "é", "x" * 129],
)
def test_limiter_rejects_malformed_keys(key: str) -> None:
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError, match="key"):
        limiter.acquire(key, 0)


@pytest.mark.parametrize("key", ["a", "user:42", "api/v1.get", "A_b-c", "x" * 128])
def test_limiter_accepts_valid_keys(key: str) -> None:
    assert TokenBucketLimiter(CONFIG).acquire(key, 0).allowed


def test_limiter_rejects_non_string_key() -> None:
    with pytest.raises(TypeError, match="key"):
        TokenBucketLimiter(CONFIG).acquire(1, 0)  # type: ignore[arg-type]


# --- parse_requests / simulate --------------------------------------------------


def test_parse_requests_empty() -> None:
    assert parse_requests([]) == []
    assert simulate(CONFIG, []) == []


def test_parse_requests_orders_by_time_stably() -> None:
    records = [
        {"key": "b", "at": 2},
        {"key": "a", "at": 1, "cost": 2},
        {"key": "c", "at": 2, "cost": 0.5},
        {"key": "d", "at": 0},
    ]
    assert parse_requests(records) == [
        Request("d", 0),
        Request("a", 1, 2),
        Request("b", 2),
        Request("c", 2, 0.5),
    ]


@pytest.mark.parametrize(
    ("record", "error", "match"),
    [
        ("key", TypeError, "record 1 must be a mapping"),
        ({"at": 0}, ValueError, "missing 'key'"),
        ({"key": "a"}, ValueError, "missing 'at'"),
        ({"key": "a", "at": 0, "extra": 1}, ValueError, "unknown fields"),
        ({"key": "", "at": 0}, ValueError, "record 1: key"),
        ({"key": 3, "at": 0}, TypeError, "record 1: key"),
        ({"key": "a", "at": -1}, ValueError, "record 1: at"),
        ({"key": "a", "at": "0"}, TypeError, "record 1: at"),
        ({"key": "a", "at": math.nan}, ValueError, "record 1: at"),
        ({"key": "a", "at": 0, "cost": 0}, ValueError, "record 1: cost"),
        ({"key": "a", "at": 0, "cost": True}, TypeError, "record 1: cost"),
    ],
)
def test_parse_requests_rejects_malformed_records(
    record: object, error: type, match: str
) -> None:
    with pytest.raises(error, match=match):
        parse_requests([{"key": "ok", "at": 0}, record])  # type: ignore[list-item]


@pytest.mark.parametrize("records", ["abc", b"abc", {"key": "a", "at": 0}])
def test_parse_requests_rejects_non_list_input(records: object) -> None:
    with pytest.raises(TypeError, match="iterable of mappings"):
        parse_requests(records)  # type: ignore[arg-type]


def test_simulate_is_deterministic_across_keys() -> None:
    config = BucketConfig(capacity=2, refill_rate=1)
    records = [
        {"key": "a", "at": 1},
        {"key": "a", "at": 0},
        {"key": "b", "at": 0, "cost": 2},
        {"key": "a", "at": 0},
        {"key": "a", "at": 0},
        {"key": "b", "at": 0.5},
    ]
    decisions = simulate(config, records)
    summary = [(d.key, d.at, d.allowed, d.remaining, d.wait_seconds) for d in decisions]
    assert summary == [
        ("a", 0, True, 1, 0.0),
        ("b", 0, True, 0, 0.0),
        ("a", 0, True, 0, 0.0),
        ("a", 0, False, 0, 1.0),
        ("b", 0.5, False, 0.5, 0.5),
        ("a", 1, True, 0, 0.0),
    ]
    assert simulate(config, records) == decisions


def test_simulate_rejects_cost_above_capacity() -> None:
    with pytest.raises(ValueError, match="capacity"):
        simulate(CONFIG, [{"key": "a", "at": 0, "cost": 5}])
