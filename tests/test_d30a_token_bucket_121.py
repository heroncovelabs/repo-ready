from __future__ import annotations

import math

import pytest

from repo_ready.d30a_token_bucket_121 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    process_requests,
    refill,
    wait_time,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)

BAD_NUMBERS = [
    (True, TypeError),
    ("1", TypeError),
    (None, TypeError),
    (math.nan, ValueError),
    (math.inf, ValueError),
    (-math.inf, ValueError),
    (10**400, ValueError),
]


# --- BucketConfig / BucketState ---------------------------------------------


def test_config_accepts_int_and_float() -> None:
    config = BucketConfig(capacity=2.5, refill_rate=1)
    assert config.capacity == 2.5
    assert config.refill_rate == 1


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize(("value", "error"), [*BAD_NUMBERS, (0, ValueError), (-1, ValueError)])
def test_config_rejects_bad_values(field: str, value: object, error: type[Exception]) -> None:
    kwargs: dict[str, object] = {"capacity": 1, "refill_rate": 1, field: value}
    with pytest.raises(error):
        BucketConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["tokens", "updated_at"])
@pytest.mark.parametrize(("value", "error"), [*BAD_NUMBERS, (-0.5, ValueError)])
def test_state_rejects_bad_values(field: str, value: object, error: type[Exception]) -> None:
    kwargs: dict[str, object] = {"tokens": 0, "updated_at": 0, field: value}
    with pytest.raises(error):
        BucketState(**kwargs)  # type: ignore[arg-type]


def test_state_accepts_zero_boundary() -> None:
    assert BucketState(tokens=0, updated_at=0) == BucketState(0.0, 0.0)


# --- refill ------------------------------------------------------------------


def test_refill_adds_tokens_for_elapsed_time() -> None:
    state = refill(BucketState(tokens=1, updated_at=10), CONFIG, 11)
    assert state == BucketState(tokens=3, updated_at=11)


def test_refill_caps_at_burst_ceiling() -> None:
    state = refill(BucketState(tokens=1, updated_at=0), CONFIG, 100)
    assert state.tokens == 4


def test_refill_with_zero_elapsed_is_identity() -> None:
    state = BucketState(tokens=1.5, updated_at=3)
    assert refill(state, CONFIG, 3) == state


def test_refill_rejects_time_going_backwards() -> None:
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(tokens=1, updated_at=5), CONFIG, 4.5)


@pytest.mark.parametrize(("now", "error"), [*BAD_NUMBERS, (-1, ValueError)])
def test_refill_rejects_bad_now(now: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        refill(BucketState(tokens=0, updated_at=0), CONFIG, now)  # type: ignore[arg-type]


# --- wait_time ---------------------------------------------------------------


def test_wait_time_zero_when_tokens_suffice() -> None:
    assert wait_time(4, 4, CONFIG) == 0.0
    assert wait_time(1, 1, CONFIG) == 0.0


def test_wait_time_for_deficit() -> None:
    assert wait_time(0, 1, CONFIG) == 0.5
    assert wait_time(1, 4, CONFIG) == 1.5


def test_wait_time_rejects_cost_above_capacity() -> None:
    with pytest.raises(ValueError, match="capacity"):
        wait_time(0, 4.5, CONFIG)


def test_wait_time_rejects_tokens_above_capacity() -> None:
    with pytest.raises(ValueError, match="capacity"):
        wait_time(5, 1, CONFIG)


@pytest.mark.parametrize(("cost", "error"), [*BAD_NUMBERS, (0, ValueError), (-1, ValueError)])
def test_wait_time_rejects_bad_cost(cost: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        wait_time(0, cost, CONFIG)  # type: ignore[arg-type]


@pytest.mark.parametrize(("tokens", "error"), [*BAD_NUMBERS, (-1, ValueError)])
def test_wait_time_rejects_bad_tokens(tokens: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        wait_time(tokens, 1, CONFIG)  # type: ignore[arg-type]


# --- TokenBucketLimiter ------------------------------------------------------


def test_new_key_starts_full_and_burst_is_capped() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    decisions = [limiter.acquire("api", 0) for _ in range(5)]
    assert [d.allowed for d in decisions] == [True, True, True, True, False]
    assert decisions[3].tokens_remaining == 0
    assert decisions[4] == Decision(
        key="api", at=0, cost=1, allowed=False, tokens_remaining=0, wait_seconds=0.5
    )


def test_acquire_after_wait_succeeds() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.acquire("api", 0, cost=4).allowed
    denied = limiter.acquire("api", 0.25, cost=1)
    assert not denied.allowed
    assert denied.tokens_remaining == 0.5
    assert denied.wait_seconds == 0.25
    allowed = limiter.acquire("api", 0.25 + denied.wait_seconds, cost=1)
    assert allowed.allowed
    assert allowed.tokens_remaining == 0
    assert allowed.wait_seconds == 0.0


def test_denied_request_does_not_consume_tokens() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("api", 0, cost=3)
    assert not limiter.acquire("api", 0, cost=2).allowed
    assert limiter.available("api", 0) == 1


def test_keys_are_independent() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=4)
    assert limiter.acquire("b", 0, cost=4).allowed
    assert limiter.available("a", 0) == 0


def test_overrides_apply_per_key() -> None:
    small = BucketConfig(capacity=1, refill_rate=0.5)
    limiter = TokenBucketLimiter(CONFIG, {"slow": small})
    assert limiter.config_for("slow") is small
    assert limiter.config_for("other") is CONFIG
    assert limiter.acquire("slow", 0).allowed
    assert limiter.estimate_wait("slow", 0) == 2.0
    with pytest.raises(ValueError, match="capacity"):
        limiter.acquire("slow", 0, cost=2)


def test_available_and_estimate_wait_do_not_consume() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.available("k", 0) == 4
    assert limiter.estimate_wait("k", 0, cost=4) == 0.0
    limiter.acquire("k", 0, cost=4)
    assert limiter.estimate_wait("k", 1, cost=4) == 1.0
    assert limiter.available("k", 1) == 2
    assert limiter.available("k", 10) == 4


def test_snapshot_is_sorted_by_key() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    for key in ["zeta", "alpha", "mid"]:
        limiter.acquire(key, 0)
    assert [key for key, _ in limiter.snapshot()] == ["alpha", "mid", "zeta"]
    assert limiter.snapshot()[0][1] == BucketState(tokens=3, updated_at=0)


def test_snapshot_empty_for_fresh_limiter() -> None:
    assert TokenBucketLimiter(CONFIG).snapshot() == ()


def test_limiter_rejects_time_going_backwards_without_mutation() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("k", 5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.acquire("k", 4)
    assert limiter.snapshot() == (("k", BucketState(tokens=3, updated_at=5)),)


def test_invalid_cost_does_not_create_bucket() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError):
        limiter.acquire("k", 0, cost=0)
    assert limiter.snapshot() == ()


@pytest.mark.parametrize(
    ("key", "error"),
    [
        ("", ValueError),
        (" api", ValueError),
        ("api ", ValueError),
        ("api\n", ValueError),
        ("-api", ValueError),
        ("a b", ValueError),
        ("a" * 129, ValueError),
        (None, TypeError),
        (7, TypeError),
        (b"api", TypeError),
    ],
)
def test_limiter_rejects_bad_keys(key: object, error: type[Exception]) -> None:
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(error):
        limiter.acquire(key, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("key", ["a", "A" * 128, "user:42", "svc/api_v1.read@eu-1"])
def test_limiter_accepts_valid_keys(key: str) -> None:
    assert TokenBucketLimiter(CONFIG).acquire(key, 0).allowed


@pytest.mark.parametrize(
    ("cost", "error"),
    [*BAD_NUMBERS, (0, ValueError), (-1, ValueError), (5, ValueError)],
)
def test_limiter_rejects_bad_cost(cost: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        TokenBucketLimiter(CONFIG).acquire("k", 0, cost=cost)  # type: ignore[arg-type]


@pytest.mark.parametrize(("now", "error"), [*BAD_NUMBERS, (-0.1, ValueError)])
def test_limiter_rejects_bad_now(now: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        TokenBucketLimiter(CONFIG).available("k", now)  # type: ignore[arg-type]


def test_limiter_rejects_bad_construction() -> None:
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG, [("k", CONFIG)])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG, {"k": {"capacity": 1}})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        TokenBucketLimiter(CONFIG, {"bad key": CONFIG})


# --- process_requests --------------------------------------------------------


def test_process_requests_empty_input() -> None:
    assert process_requests([], CONFIG) == ()


def test_process_requests_orders_by_time_and_keeps_ties_stable() -> None:
    records = [
        {"key": "b", "at": 1, "cost": 4},
        {"key": "a", "at": 0, "cost": 3},
        {"key": "a", "at": 0, "cost": 2},
        {"key": "a", "at": 0},
    ]
    decisions = process_requests(records, CONFIG)
    assert [(d.key, d.at, d.cost, d.allowed) for d in decisions] == [
        ("a", 0, 3, True),
        ("a", 0, 2, False),
        ("a", 0, 1, True),
        ("b", 1, 4, True),
    ]
    assert decisions[1].wait_seconds == 0.5


def test_process_requests_is_deterministic() -> None:
    records = [{"key": f"k{i % 3}", "at": i / 4, "cost": 1 + i % 2} for i in range(20)]
    assert process_requests(records, CONFIG) == process_requests(list(records), CONFIG)


def test_process_requests_accepts_generators_and_overrides() -> None:
    small = BucketConfig(capacity=1, refill_rate=1)
    records = ({"key": "s", "at": t} for t in (0, 0, 1))
    decisions = process_requests(records, CONFIG, {"s": small})
    assert [d.allowed for d in decisions] == [True, False, True]


@pytest.mark.parametrize(
    ("record", "error", "message"),
    [
        (["k", 0], TypeError, "record 1 must be a mapping"),
        ("k", TypeError, "record 1 must be a mapping"),
        ({"key": "k"}, ValueError, "missing field 'at'"),
        ({"at": 0}, ValueError, "missing field 'key'"),
        ({"key": "k", "at": 0, "extra": 1}, ValueError, "unknown fields"),
        ({"key": "", "at": 0}, ValueError, "record 1: key"),
        ({"key": 3, "at": 0}, TypeError, "record 1: key"),
        ({"key": "k", "at": -1}, ValueError, "record 1: at"),
        ({"key": "k", "at": "0"}, TypeError, "record 1: at"),
        ({"key": "k", "at": math.nan}, ValueError, "record 1: at"),
        ({"key": "k", "at": 0, "cost": 0}, ValueError, "record 1: cost"),
        ({"key": "k", "at": 0, "cost": True}, TypeError, "record 1: cost"),
        ({"key": "k", "at": 0, "cost": 5}, ValueError, "record 1: cost"),
    ],
)
def test_process_requests_rejects_malformed_records(
    record: object, error: type[Exception], message: str
) -> None:
    records = [{"key": "ok", "at": 0}, record]
    with pytest.raises(error, match=message):
        process_requests(records, CONFIG)  # type: ignore[arg-type]


@pytest.mark.parametrize("records", ["abc", b"abc", {"key": "k", "at": 0}])
def test_process_requests_rejects_non_list_records(records: object) -> None:
    with pytest.raises(TypeError):
        process_requests(records, CONFIG)  # type: ignore[arg-type]
