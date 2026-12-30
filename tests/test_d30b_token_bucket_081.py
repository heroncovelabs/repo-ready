import math

import pytest

from repo_ready.d30b_token_bucket_081 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    simulate_requests,
    wait_time,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)


# --- BucketConfig / BucketState validation ---------------------------------


def test_config_normalises_to_float():
    config = BucketConfig(capacity=3, refill_rate=1)
    assert config.capacity == 3.0 and isinstance(config.capacity, float)
    assert config.refill_rate == 1.0 and isinstance(config.refill_rate, float)


@pytest.mark.parametrize("value", [0, -1, -0.5])
def test_config_rejects_non_positive(value):
    with pytest.raises(ValueError):
        BucketConfig(capacity=value, refill_rate=1)
    with pytest.raises(ValueError):
        BucketConfig(capacity=1, refill_rate=value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_config_rejects_non_finite(value):
    with pytest.raises(ValueError):
        BucketConfig(capacity=value, refill_rate=1)
    with pytest.raises(ValueError):
        BucketConfig(capacity=1, refill_rate=value)


@pytest.mark.parametrize("value", [True, False, "1", None, [1]])
def test_config_rejects_non_numbers(value):
    with pytest.raises(TypeError):
        BucketConfig(capacity=value, refill_rate=1)
    with pytest.raises(TypeError):
        BucketConfig(capacity=1, refill_rate=value)


def test_state_accepts_zero_boundaries():
    state = BucketState(tokens=0, updated_at=0)
    assert state == BucketState(tokens=0.0, updated_at=0.0)


@pytest.mark.parametrize("field", ["tokens", "updated_at"])
@pytest.mark.parametrize("value", [-1, math.nan, math.inf])
def test_state_rejects_bad_values(field, value):
    kwargs = {"tokens": 1.0, "updated_at": 1.0, field: value}
    with pytest.raises(ValueError):
        BucketState(**kwargs)


def test_state_rejects_bool():
    with pytest.raises(TypeError):
        BucketState(tokens=True, updated_at=0)


# --- refill ----------------------------------------------------------------


def test_refill_adds_tokens_linearly():
    state = refill(CONFIG, BucketState(tokens=0, updated_at=1), now=1.5)
    assert state == BucketState(tokens=1.0, updated_at=1.5)


def test_refill_caps_at_burst_ceiling():
    state = refill(CONFIG, BucketState(tokens=3, updated_at=0), now=100)
    assert state.tokens == 4.0
    assert state.updated_at == 100.0


def test_refill_zero_elapsed_is_identity():
    state = BucketState(tokens=2.5, updated_at=7)
    assert refill(CONFIG, state, now=7) == state


def test_refill_rejects_time_going_backwards():
    with pytest.raises(ValueError):
        refill(CONFIG, BucketState(tokens=1, updated_at=5), now=4.999)


def test_refill_rejects_tokens_above_capacity():
    with pytest.raises(ValueError):
        refill(CONFIG, BucketState(tokens=4.5, updated_at=0), now=1)


@pytest.mark.parametrize("now", [-1, math.nan, math.inf])
def test_refill_rejects_bad_now(now):
    with pytest.raises(ValueError):
        refill(CONFIG, BucketState(tokens=1, updated_at=0), now=now)


# --- wait_time -------------------------------------------------------------


def test_wait_time_zero_when_tokens_available():
    assert wait_time(CONFIG, BucketState(tokens=1, updated_at=0), now=0) == 0.0


def test_wait_time_for_deficit():
    state = BucketState(tokens=0.5, updated_at=0)
    assert wait_time(CONFIG, state, now=0, cost=3) == 1.25


def test_wait_time_accounts_for_elapsed_refill():
    state = BucketState(tokens=0, updated_at=0)
    assert wait_time(CONFIG, state, now=0.5, cost=2) == 0.5


def test_wait_time_cost_equal_to_capacity_is_allowed():
    state = BucketState(tokens=0, updated_at=0)
    assert wait_time(CONFIG, state, now=0, cost=4) == 2.0


def test_wait_time_rejects_cost_above_capacity():
    with pytest.raises(ValueError):
        wait_time(CONFIG, BucketState(tokens=4, updated_at=0), now=0, cost=4.5)


@pytest.mark.parametrize("cost", [0, -1, math.nan, math.inf])
def test_wait_time_rejects_bad_cost(cost):
    with pytest.raises(ValueError):
        wait_time(CONFIG, BucketState(tokens=4, updated_at=0), now=0, cost=cost)


def test_wait_time_rejects_bool_cost():
    with pytest.raises(TypeError):
        wait_time(CONFIG, BucketState(tokens=4, updated_at=0), now=0, cost=True)


# --- TokenBucketLimiter ----------------------------------------------------


def test_new_key_starts_full():
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.tokens("a", now=10) == 4.0
    assert limiter.last_update("a") == 10.0
    assert limiter.last_update("b") is None


def test_burst_then_reject_then_refill():
    limiter = TokenBucketLimiter(CONFIG)
    decisions = [limiter.try_acquire("a", now=0) for _ in range(5)]
    assert [d.allowed for d in decisions] == [True, True, True, True, False]
    assert decisions[3] == Decision("a", True, 0.0, 0.0)
    assert decisions[4] == Decision("a", False, 0.0, 0.5)
    assert limiter.try_acquire("a", now=0.5) == Decision("a", True, 0.0, 0.0)


def test_rejected_attempt_does_not_spend_tokens():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", now=0, cost=3)
    rejected = limiter.try_acquire("a", now=0, cost=2)
    assert rejected == Decision("a", False, 1.0, 0.5)
    assert limiter.tokens("a", now=0) == 1.0


def test_keys_are_independent():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", now=0, cost=4)
    assert limiter.try_acquire("b", now=0, cost=4).allowed
    assert not limiter.try_acquire("a", now=0).allowed


def test_overrides_apply_per_key():
    limiter = TokenBucketLimiter(
        CONFIG, overrides={"vip": BucketConfig(capacity=10, refill_rate=5)}
    )
    assert limiter.config_for("vip").capacity == 10.0
    assert limiter.config_for("other") is CONFIG
    assert limiter.try_acquire("vip", now=0, cost=10).allowed
    assert limiter.wait_time("vip", now=0, cost=5) == 1.0


def test_limiter_wait_time_matches_function():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", now=0, cost=4)
    assert limiter.wait_time("a", now=0.25, cost=3) == 1.25


def test_keys_and_snapshot_are_sorted():
    limiter = TokenBucketLimiter(CONFIG)
    for key in ["zeta", "alpha", "mid"]:
        limiter.try_acquire(key, now=0, cost=2)
    assert limiter.keys() == ("alpha", "mid", "zeta")
    assert limiter.snapshot(now=0.5) == (("alpha", 3.0), ("mid", 3.0), ("zeta", 3.0))


def test_empty_limiter_snapshot():
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.keys() == ()
    assert limiter.snapshot(now=0) == ()


def test_limiter_rejects_time_going_backwards():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", now=5)
    with pytest.raises(ValueError):
        limiter.try_acquire("a", now=4)


def test_limiter_rejects_cost_above_capacity():
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError):
        limiter.try_acquire("a", now=0, cost=5)
    with pytest.raises(ValueError):
        limiter.wait_time("a", now=0, cost=5)
    assert limiter.keys() == ()


@pytest.mark.parametrize("key", ["", " ", " a", "a ", "a\n"])
def test_limiter_rejects_bad_keys(key):
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError):
        limiter.try_acquire(key, now=0)


@pytest.mark.parametrize("key", [None, 1, b"a"])
def test_limiter_rejects_non_string_keys(key):
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(TypeError):
        limiter.tokens(key, now=0)


def test_limiter_rejects_bad_config_and_overrides():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG, overrides=[("a", CONFIG)])
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG, overrides={"a": {"capacity": 1}})
    with pytest.raises(ValueError):
        TokenBucketLimiter(CONFIG, overrides={"": CONFIG})


# --- simulate_requests -----------------------------------------------------


def test_simulate_empty_records():
    limiter = TokenBucketLimiter(CONFIG)
    assert simulate_requests(limiter, []) == ()
    assert limiter.keys() == ()


def test_simulate_replays_in_order():
    limiter = TokenBucketLimiter(CONFIG)
    records = [
        {"key": "a", "at": 0, "cost": 4},
        {"key": "b", "at": 0},
        {"key": "a", "at": 0.25},
        {"key": "a", "at": 0.5},
    ]
    assert simulate_requests(limiter, records) == (
        Decision("a", True, 0.0, 0.0),
        Decision("b", True, 3.0, 0.0),
        Decision("a", False, 0.5, 0.25),
        Decision("a", True, 0.0, 0.0),
    )


def test_simulate_is_deterministic():
    records = [
        {"key": key, "at": i * 0.1, "cost": 1.5} for i, key in enumerate("abcabcabc")
    ]
    first = simulate_requests(TokenBucketLimiter(CONFIG), records)
    second = simulate_requests(TokenBucketLimiter(CONFIG), records)
    assert first == second


@pytest.mark.parametrize(
    "record",
    [
        None,
        "key=a",
        {},
        {"key": "a"},
        {"at": 0},
        {"key": "a", "at": 0, "extra": 1},
        {"key": "", "at": 0},
        {"key": 1, "at": 0},
        {"key": "a", "at": -1},
        {"key": "a", "at": "0"},
        {"key": "a", "at": math.nan},
        {"key": "a", "at": True},
        {"key": "a", "at": 0, "cost": 0},
        {"key": "a", "at": 0, "cost": -1},
        {"key": "a", "at": 0, "cost": math.inf},
        {"key": "a", "at": 0, "cost": None},
        {"key": "a", "at": 0, "cost": 5},
    ],
)
def test_simulate_rejects_malformed_records(record):
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError, match="record 1"):
        simulate_requests(limiter, [{"key": "a", "at": 0}, record])
    assert limiter.keys() == ()


def test_simulate_rejects_decreasing_timestamps():
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError, match="record 1"):
        simulate_requests(limiter, [{"key": "a", "at": 2}, {"key": "b", "at": 1}])
    assert limiter.keys() == ()


def test_simulate_rejects_records_before_existing_state():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", now=5, cost=2)
    with pytest.raises(ValueError, match="record 0"):
        simulate_requests(limiter, [{"key": "a", "at": 4}])
    assert limiter.tokens("a", now=5) == 2.0


@pytest.mark.parametrize("records", ["abc", b"abc", {"key": "a", "at": 0}])
def test_simulate_rejects_non_sequence_records(records):
    with pytest.raises(TypeError):
        simulate_requests(TokenBucketLimiter(CONFIG), records)
