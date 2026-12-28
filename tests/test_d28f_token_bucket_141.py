import math

import pytest

from repo_ready.d28f_token_bucket_141 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    replay,
    wait_time,
)


@pytest.fixture
def config() -> BucketConfig:
    return BucketConfig(capacity=5, refill_rate=2)


def test_config_normalises_to_float(config):
    assert config.capacity == 5.0
    assert isinstance(config.capacity, float)
    assert isinstance(config.refill_rate, float)


@pytest.mark.parametrize(
    "capacity, rate, error",
    [
        (0, 1, ValueError),
        (-1, 1, ValueError),
        (1, 0, ValueError),
        (1, -0.5, ValueError),
        (math.inf, 1, ValueError),
        (1, math.nan, ValueError),
        (True, 1, TypeError),
        ("5", 1, TypeError),
        (5, None, TypeError),
    ],
)
def test_config_rejects_invalid_values(capacity, rate, error):
    with pytest.raises(error):
        BucketConfig(capacity=capacity, refill_rate=rate)


def test_state_rejects_negative_values():
    with pytest.raises(ValueError):
        BucketState(tokens=-1, updated_at=0)
    with pytest.raises(ValueError):
        BucketState(tokens=0, updated_at=-1)


def test_refill_adds_tokens_and_caps_at_capacity(config):
    state = BucketState(tokens=1, updated_at=10)
    assert refill(state, config, 11) == BucketState(3, 11)
    assert refill(state, config, 100) == BucketState(5, 100)
    assert refill(state, config, 10) == state


def test_refill_rejects_time_going_backwards(config):
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(1, 10), config, 9.5)


def test_refill_rejects_tokens_above_capacity(config):
    with pytest.raises(ValueError, match="exceed capacity"):
        refill(BucketState(6, 0), config, 1)


def test_wait_time_math(config):
    state = BucketState(tokens=0, updated_at=0)
    assert wait_time(state, config, 0) == 0.5
    assert wait_time(state, config, 0, cost=5) == 2.5
    assert wait_time(state, config, 1, cost=3) == 0.5
    assert wait_time(state, config, 2, cost=3) == 0.0


@pytest.mark.parametrize("cost", [0, -1, 5.5, True, "1"])
def test_wait_time_rejects_bad_cost(config, cost):
    with pytest.raises((TypeError, ValueError)):
        wait_time(BucketState(0, 0), config, 0, cost=cost)


def test_new_key_starts_full_and_bursts_to_ceiling(config):
    limiter = TokenBucketLimiter(config)
    results = [limiter.try_acquire("a", 0) for _ in range(6)]
    assert [d.allowed for d in results] == [True] * 5 + [False]
    assert results[4] == Decision("a", True, 0.0, 0.0)
    assert results[5] == Decision("a", False, 0.0, 0.5)


def test_denied_request_does_not_consume_tokens(config):
    limiter = TokenBucketLimiter(config)
    assert limiter.try_acquire("a", 0, cost=4).allowed
    denied = limiter.try_acquire("a", 0, cost=3)
    assert not denied.allowed
    assert denied.remaining == 1.0
    assert denied.retry_after == 1.0
    assert limiter.try_acquire("a", 1, cost=3) == Decision("a", True, 0.0, 0.0)


def test_keys_are_independent(config):
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("a", 0, cost=5)
    assert not limiter.try_acquire("a", 0).allowed
    assert limiter.try_acquire("b", 0).allowed


def test_limiter_wait_time_is_read_only(config):
    limiter = TokenBucketLimiter(config)
    assert limiter.wait_time("unknown", 0, cost=5) == 0.0
    limiter.try_acquire("a", 0, cost=5)
    assert limiter.wait_time("a", 0, cost=2) == 1.0
    assert limiter.wait_time("a", 0.5, cost=2) == 0.5
    assert limiter.snapshot(0) == [("a", BucketState(0, 0))]


def test_limiter_rejects_time_going_backwards(config):
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("a", 10)
    with pytest.raises(ValueError):
        limiter.try_acquire("a", 9)


@pytest.mark.parametrize("key, error", [("", ValueError), (1, TypeError), (None, TypeError)])
def test_limiter_rejects_bad_keys(config, key, error):
    with pytest.raises(error):
        TokenBucketLimiter(config).try_acquire(key, 0)


def test_limiter_rejects_cost_above_capacity(config):
    with pytest.raises(ValueError, match="exceeds burst capacity"):
        TokenBucketLimiter(config).try_acquire("a", 0, cost=6)


def test_limiter_requires_config():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})


def test_snapshot_is_sorted_and_refilled(config):
    limiter = TokenBucketLimiter(config)
    assert limiter.snapshot(0) == []
    for key in ("zeta", "alpha", "mid"):
        limiter.try_acquire(key, 0, cost=5)
    snap = limiter.snapshot(1)
    assert [key for key, _ in snap] == ["alpha", "mid", "zeta"]
    assert all(state == BucketState(2, 1) for _, state in snap)


def test_replay_empty_input(config):
    assert replay(config, []) == []


def test_replay_is_deterministic(config):
    records = [
        {"key": "a", "at": 0, "cost": 5},
        {"key": "b", "at": 0},
        {"key": "a", "at": 0.25},
        {"key": "a", "at": 0.5},
    ]
    expected = [
        Decision("a", True, 0.0, 0.0),
        Decision("b", True, 4.0, 0.0),
        Decision("a", False, 0.5, 0.25),
        Decision("a", True, 0.0, 0.0),
    ]
    assert replay(config, records) == expected
    assert replay(config, iter(records)) == expected


@pytest.mark.parametrize(
    "record, message",
    [
        ("a", "expected a mapping"),
        ({"key": "a"}, "missing fields \\['at'\\]"),
        ({"at": 0}, "missing fields \\['key'\\]"),
        ({"key": "a", "at": 0, "extra": 1}, "unknown fields \\['extra'\\]"),
        ({"key": "", "at": 0}, "non-empty"),
        ({"key": "a", "at": "0"}, "must be a number"),
        ({"key": "a", "at": -1}, ">= 0"),
        ({"key": "a", "at": 0, "cost": 0}, "> 0"),
        ({"key": "a", "at": 0, "cost": 9}, "exceeds burst capacity"),
    ],
)
def test_replay_rejects_malformed_records(config, record, message):
    records = [{"key": "ok", "at": 0}, record]
    with pytest.raises(ValueError, match=f"record 1: .*{message}"):
        replay(config, records)


def test_replay_rejects_time_going_backwards_per_key(config):
    records = [{"key": "a", "at": 5}, {"key": "b", "at": 1}, {"key": "a", "at": 4}]
    with pytest.raises(ValueError, match="record 2: .*earlier"):
        replay(config, records)
