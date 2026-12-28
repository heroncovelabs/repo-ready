"""Tests for the deterministic multi-key token bucket limiter (variant d28f-241)."""

from __future__ import annotations

import math

import pytest

from repo_ready.d28f_token_bucket_241 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    simulate,
    wait_time,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)


# --- BucketConfig / BucketState validation -------------------------------


def test_config_coerces_to_float() -> None:
    config = BucketConfig(capacity=3, refill_rate=1)
    assert config.capacity == 3.0 and isinstance(config.capacity, float)
    assert config.refill_rate == 1.0 and isinstance(config.refill_rate, float)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan])
def test_config_rejects_out_of_range_values(field: str, bad: float) -> None:
    values = {"capacity": 1.0, "refill_rate": 1.0, field: bad}
    with pytest.raises(ValueError, match=field):
        BucketConfig(**values)


@pytest.mark.parametrize("bad", [True, "1", None, [1]])
def test_config_rejects_non_numbers(bad: object) -> None:
    with pytest.raises(TypeError, match="capacity"):
        BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]


def test_state_allows_zero_but_rejects_negative() -> None:
    assert BucketState(tokens=0, updated_at=0) == BucketState(0.0, 0.0)
    with pytest.raises(ValueError, match="tokens"):
        BucketState(tokens=-0.5, updated_at=0)
    with pytest.raises(ValueError, match="updated_at"):
        BucketState(tokens=1, updated_at=-1)


# --- refill ---------------------------------------------------------------


def test_refill_adds_elapsed_tokens() -> None:
    state = refill(CONFIG, BucketState(tokens=1, updated_at=10), 10.5)
    assert state == BucketState(tokens=2.0, updated_at=10.5)


def test_refill_caps_at_burst_ceiling() -> None:
    state = refill(CONFIG, BucketState(tokens=3, updated_at=0), 100)
    assert state.tokens == CONFIG.capacity


def test_refill_with_no_elapsed_time_is_identity() -> None:
    state = BucketState(tokens=1.5, updated_at=7)
    assert refill(CONFIG, state, 7) == state


def test_refill_rejects_time_going_backwards() -> None:
    with pytest.raises(ValueError, match="earlier"):
        refill(CONFIG, BucketState(tokens=1, updated_at=5), 4.5)


@pytest.mark.parametrize("bad", [math.nan, -1])
def test_refill_rejects_invalid_now(bad: float) -> None:
    with pytest.raises(ValueError, match="now"):
        refill(CONFIG, BucketState(tokens=1, updated_at=0), bad)


# --- wait_time --------------------------------------------------------------


def test_wait_time_is_zero_when_tokens_suffice() -> None:
    assert wait_time(CONFIG, BucketState(tokens=2, updated_at=0), 2, 0) == 0.0


def test_wait_time_covers_deficit() -> None:
    assert wait_time(CONFIG, BucketState(tokens=0, updated_at=0), 3, 0) == 1.5


def test_wait_time_accounts_for_refill_since_update() -> None:
    assert wait_time(CONFIG, BucketState(tokens=0, updated_at=0), 3, 1) == 0.5


def test_wait_time_accepts_cost_equal_to_capacity() -> None:
    assert wait_time(CONFIG, BucketState(tokens=0, updated_at=0), 4, 0) == 2.0


def test_wait_time_rejects_cost_above_capacity() -> None:
    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        wait_time(CONFIG, BucketState(tokens=4, updated_at=0), 4.5, 0)


@pytest.mark.parametrize("bad", [0, -1, math.inf])
def test_wait_time_rejects_non_positive_cost(bad: float) -> None:
    with pytest.raises(ValueError, match="cost"):
        wait_time(CONFIG, BucketState(tokens=4, updated_at=0), bad, 0)


# --- TokenBucketLimiter -------------------------------------------------------


def test_limiter_allows_burst_then_denies() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    decisions = [limiter.try_acquire("a", 0) for _ in range(5)]
    assert [d.allowed for d in decisions] == [True, True, True, True, False]
    assert [d.remaining for d in decisions] == [3.0, 2.0, 1.0, 0.0, 0.0]
    assert decisions[-1] == Decision(
        key="a", cost=1.0, at=0.0, allowed=False, remaining=0.0, retry_after=0.5
    )


def test_limiter_refills_between_calls() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.try_acquire("a", 0, cost=4).allowed
    assert not limiter.try_acquire("a", 0.25).allowed
    decision = limiter.try_acquire("a", 0.5)
    assert decision.allowed and decision.remaining == 0.0


def test_denied_request_does_not_consume_tokens() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", 0, cost=3)
    denied = limiter.try_acquire("a", 0, cost=2)
    assert not denied.allowed and denied.remaining == 1.0
    assert limiter.try_acquire("a", 0, cost=1).allowed


def test_limiter_keys_are_independent() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", 0, cost=4)
    assert limiter.try_acquire("b", 0, cost=4).allowed
    assert not limiter.try_acquire("a", 0).allowed


def test_limiter_overrides_apply_per_key() -> None:
    small = BucketConfig(capacity=1, refill_rate=1)
    limiter = TokenBucketLimiter(CONFIG, overrides={"vip": small})
    assert limiter.config_for("vip") == small
    assert limiter.config_for("other") == CONFIG
    assert limiter.try_acquire("vip", 0).allowed
    assert limiter.try_acquire("vip", 0).retry_after == 1.0
    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        limiter.try_acquire("vip", 0, cost=2)


def test_limiter_wait_time_reflects_state_without_consuming() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.wait_time("a", 0, cost=4) == 0.0
    limiter.try_acquire("a", 0, cost=4)
    assert limiter.wait_time("a", 1, cost=4) == 1.0
    assert limiter.wait_time("a", 2, cost=4) == 0.0
    assert limiter.try_acquire("a", 2, cost=4).allowed


def test_limiter_snapshot_is_sorted_by_key() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.snapshot() == ()
    for key in ("zeta", "alpha", "mid"):
        limiter.try_acquire(key, 1)
    assert [key for key, _ in limiter.snapshot()] == ["alpha", "mid", "zeta"]
    assert limiter.snapshot()[0][1] == BucketState(tokens=3.0, updated_at=1.0)


def test_limiter_rejects_clock_going_backwards() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", 5)
    with pytest.raises(ValueError, match="earlier than the last call"):
        limiter.try_acquire("b", 4)


def test_invalid_request_leaves_limiter_untouched() -> None:
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        limiter.try_acquire("a", 10, cost=5)
    assert limiter.snapshot() == ()
    assert limiter.try_acquire("a", 1).allowed


@pytest.mark.parametrize(("key", "error"), [("", ValueError), (3, TypeError), (None, TypeError)])
def test_limiter_rejects_bad_keys(key: object, error: type[Exception]) -> None:
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(error, match="key"):
        limiter.try_acquire(key, 0)  # type: ignore[arg-type]


def test_limiter_rejects_bad_configuration() -> None:
    with pytest.raises(TypeError, match="default"):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="override"):
        TokenBucketLimiter(CONFIG, overrides={"a": 1})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="key"):
        TokenBucketLimiter(CONFIG, overrides={"": CONFIG})


# --- simulate -------------------------------------------------------------------


def test_simulate_empty_records() -> None:
    assert simulate(CONFIG, []) == ()


def test_simulate_orders_by_time_then_input_order() -> None:
    records = [
        {"key": "a", "at": 1, "cost": 4},
        {"key": "b", "at": 0},
        {"key": "a", "at": 0, "cost": 4},
        {"key": "c", "at": 0},
    ]
    decisions = simulate(CONFIG, records)
    assert [(d.key, d.at) for d in decisions] == [("b", 0.0), ("a", 0.0), ("c", 0.0), ("a", 1.0)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert decisions[-1].remaining == 2.0
    assert decisions[-1].retry_after == 1.0


def test_simulate_is_deterministic() -> None:
    records = [{"key": f"k{i % 3}", "at": i / 4, "cost": 1 + i % 2} for i in range(20)]
    assert simulate(CONFIG, records) == simulate(CONFIG, list(records))


def test_simulate_uses_overrides() -> None:
    decisions = simulate(
        CONFIG,
        [{"key": "slow", "at": 0}, {"key": "slow", "at": 0}],
        overrides={"slow": BucketConfig(capacity=1, refill_rate=0.5)},
    )
    assert [d.allowed for d in decisions] == [True, False]
    assert decisions[1].retry_after == 2.0


@pytest.mark.parametrize(
    ("record", "error", "message"),
    [
        (["a", 0], TypeError, "record 0 must be a mapping"),
        ({"at": 0}, ValueError, "missing 'key'"),
        ({"key": "a"}, ValueError, "missing 'at'"),
        ({"key": "a", "at": 0, "extra": 1}, ValueError, "unknown fields"),
        ({"key": "", "at": 0}, ValueError, "record 0: key must not be empty"),
        ({"key": "a", "at": "0"}, TypeError, "record 0: at must be a number"),
        ({"key": "a", "at": -1}, ValueError, "record 0: at must not be negative"),
        ({"key": "a", "at": 0, "cost": 0}, ValueError, "record 0: cost must be greater"),
        ({"key": "a", "at": 0, "cost": True}, TypeError, "record 0: cost must be a number"),
    ],
)
def test_simulate_rejects_malformed_records(
    record: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        simulate(CONFIG, [record])  # type: ignore[list-item]


def test_simulate_validates_all_records_before_processing() -> None:
    with pytest.raises(ValueError, match="record 1"):
        simulate(CONFIG, [{"key": "a", "at": 0}, {"key": "a", "at": math.nan}])


def test_simulate_reports_oversized_cost() -> None:
    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        simulate(CONFIG, [{"key": "a", "at": 0, "cost": 5}])
