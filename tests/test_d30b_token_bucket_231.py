import math

import pytest

from repo_ready.d30b_token_bucket_231 import (
    BucketConfig,
    BucketState,
    TokenBucketLimiter,
    refill,
    wait_time,
)


@pytest.fixture
def config() -> BucketConfig:
    return BucketConfig(capacity=5, refill_rate=2)


# --- BucketConfig / BucketState validation ---------------------------------


def test_config_normalises_to_float():
    cfg = BucketConfig(capacity=3, refill_rate=1)
    assert cfg.capacity == 3.0 and isinstance(cfg.capacity, float)
    assert cfg.refill_rate == 1.0 and isinstance(cfg.refill_rate, float)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", [0, -1, -0.5, math.inf, -math.inf, math.nan, 10**400])
def test_config_rejects_bad_values(field, bad):
    kwargs = {"capacity": 5, "refill_rate": 1, field: bad}
    with pytest.raises(ValueError):
        BucketConfig(**kwargs)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", [True, False, "5", None, [5]])
def test_config_rejects_non_numbers(field, bad):
    kwargs = {"capacity": 5, "refill_rate": 1, field: bad}
    with pytest.raises(TypeError):
        BucketConfig(**kwargs)


def test_state_accepts_zero_boundaries():
    state = BucketState(tokens=0, updated_at=0)
    assert state == BucketState(tokens=0.0, updated_at=0.0)


@pytest.mark.parametrize("field", ["tokens", "updated_at"])
@pytest.mark.parametrize("bad", [-1, -1e-9, math.inf, math.nan])
def test_state_rejects_bad_values(field, bad):
    kwargs = {"tokens": 1, "updated_at": 0, field: bad}
    with pytest.raises(ValueError):
        BucketState(**kwargs)


@pytest.mark.parametrize("bad", [True, "1", None])
def test_state_rejects_non_numbers(bad):
    with pytest.raises(TypeError):
        BucketState(tokens=bad, updated_at=0)


# --- refill ----------------------------------------------------------------


def test_refill_adds_tokens_linearly(config):
    state = BucketState(tokens=1, updated_at=10)
    assert refill(state, config, 11.5) == BucketState(tokens=4.0, updated_at=11.5)


def test_refill_caps_at_burst_ceiling(config):
    state = BucketState(tokens=4, updated_at=0)
    assert refill(state, config, 100).tokens == 5.0


def test_refill_same_instant_is_identity(config):
    state = BucketState(tokens=2, updated_at=3)
    assert refill(state, config, 3) == state


def test_refill_rejects_time_going_backwards(config):
    with pytest.raises(ValueError, match="precedes"):
        refill(BucketState(tokens=1, updated_at=5), config, 4.999)


def test_refill_rejects_tokens_above_capacity(config):
    with pytest.raises(ValueError, match="exceed capacity"):
        refill(BucketState(tokens=6, updated_at=0), config, 1)


@pytest.mark.parametrize("bad", [-1, math.nan, math.inf])
def test_refill_rejects_bad_now(config, bad):
    with pytest.raises(ValueError):
        refill(BucketState(tokens=1, updated_at=0), config, bad)


def test_refill_rejects_non_numeric_now(config):
    with pytest.raises(TypeError):
        refill(BucketState(tokens=1, updated_at=0), config, "1")


# --- wait_time -------------------------------------------------------------


def test_wait_time_zero_when_tokens_available(config):
    assert wait_time(BucketState(tokens=3, updated_at=0), config, 0, cost=3) == 0.0


def test_wait_time_for_deficit(config):
    assert wait_time(BucketState(tokens=0, updated_at=0), config, 0, cost=3) == 1.5


def test_wait_time_accounts_for_elapsed_refill(config):
    assert wait_time(BucketState(tokens=0, updated_at=0), config, 1, cost=3) == 0.5


def test_wait_time_full_capacity_from_empty(config):
    assert wait_time(BucketState(tokens=0, updated_at=0), config, 0, cost=5) == 2.5


def test_wait_time_default_cost_is_one(config):
    assert wait_time(BucketState(tokens=0, updated_at=0), config, 0) == 0.5


@pytest.mark.parametrize("bad", [0, -1, math.nan, math.inf])
def test_wait_time_rejects_bad_cost(config, bad):
    with pytest.raises(ValueError):
        wait_time(BucketState(tokens=1, updated_at=0), config, 0, cost=bad)


def test_wait_time_rejects_cost_above_capacity(config):
    with pytest.raises(ValueError, match="exceeds capacity"):
        wait_time(BucketState(tokens=5, updated_at=0), config, 0, cost=5.0001)


@pytest.mark.parametrize("bad", [True, "1", None])
def test_wait_time_rejects_non_numeric_cost(config, bad):
    with pytest.raises(TypeError):
        wait_time(BucketState(tokens=1, updated_at=0), config, 0, cost=bad)


# --- TokenBucketLimiter ----------------------------------------------------


def test_limiter_rejects_non_config():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 5, "refill_rate": 1})


def test_new_key_starts_full(config):
    limiter = TokenBucketLimiter(config)
    assert limiter.available("alice", 0) == 5.0
    assert limiter.wait_time("alice", 0, cost=5) == 0.0
    assert limiter.keys() == []


def test_burst_then_throttle(config):
    limiter = TokenBucketLimiter(config)
    assert [limiter.try_acquire("alice", 0) for _ in range(6)] == [True] * 5 + [False]
    assert limiter.available("alice", 0) == 0.0
    assert limiter.wait_time("alice", 0) == 0.5
    assert limiter.try_acquire("alice", 0.5) is True
    assert limiter.try_acquire("alice", 0.5) is False


def test_failed_acquire_does_not_spend(config):
    limiter = TokenBucketLimiter(config)
    assert limiter.try_acquire("alice", 0, cost=4) is True
    assert limiter.try_acquire("alice", 0, cost=2) is False
    assert limiter.available("alice", 0) == 1.0


def test_keys_are_independent(config):
    limiter = TokenBucketLimiter(config)
    assert limiter.try_acquire("alice", 0, cost=5) is True
    assert limiter.try_acquire("bob", 0, cost=5) is True
    assert limiter.try_acquire("alice", 0) is False
    assert limiter.available("carol", 0) == 5.0


def test_refill_never_exceeds_ceiling_after_idle(config):
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("alice", 0, cost=5)
    assert limiter.available("alice", 1_000_000) == 5.0


def test_read_only_queries_do_not_mutate(config):
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("alice", 10, cost=5)
    limiter.available("alice", 11)
    limiter.wait_time("alice", 11)
    assert limiter.snapshot(10) == [("alice", 0.0)]


def test_acquire_rejects_time_going_backwards(config):
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("alice", 10)
    with pytest.raises(ValueError, match="precedes"):
        limiter.try_acquire("alice", 9)


def test_acquire_rejects_cost_above_capacity(config):
    limiter = TokenBucketLimiter(config)
    with pytest.raises(ValueError, match="exceeds capacity"):
        limiter.try_acquire("alice", 0, cost=6)
    assert limiter.keys() == []


@pytest.mark.parametrize("bad", [0, -1, math.nan, math.inf])
def test_acquire_rejects_bad_cost(config, bad):
    with pytest.raises(ValueError):
        TokenBucketLimiter(config).try_acquire("alice", 0, cost=bad)


@pytest.mark.parametrize("bad", ["", " ", " alice", "alice\n", "\t"])
def test_rejects_malformed_keys(config, bad):
    limiter = TokenBucketLimiter(config)
    with pytest.raises(ValueError):
        limiter.try_acquire(bad, 0)
    with pytest.raises(ValueError):
        limiter.available(bad, 0)
    assert limiter.keys() == []


@pytest.mark.parametrize("bad", [None, 1, b"alice", ("a",)])
def test_rejects_non_string_keys(config, bad):
    with pytest.raises(TypeError):
        TokenBucketLimiter(config).try_acquire(bad, 0)


@pytest.mark.parametrize("bad", [-1, math.nan, math.inf])
def test_rejects_bad_now_for_new_key(config, bad):
    with pytest.raises(ValueError):
        TokenBucketLimiter(config).available("alice", bad)


def test_snapshot_and_keys_sorted(config):
    limiter = TokenBucketLimiter(config)
    for key in ["zed", "alice", "Mallory", "bob"]:
        limiter.try_acquire(key, 0, cost=2)
    assert limiter.keys() == ["Mallory", "alice", "bob", "zed"]
    assert limiter.snapshot(1) == [
        ("Mallory", 5.0),
        ("alice", 5.0),
        ("bob", 5.0),
        ("zed", 5.0),
    ]


def test_snapshot_empty(config):
    assert TokenBucketLimiter(config).snapshot(0) == []


def test_fractional_rates_and_costs():
    limiter = TokenBucketLimiter(BucketConfig(capacity=1.5, refill_rate=0.25))
    assert limiter.try_acquire("k", 0, cost=1.5) is True
    assert limiter.wait_time("k", 0, cost=0.5) == 2.0
    assert limiter.try_acquire("k", 1.99, cost=0.5) is False
    assert limiter.try_acquire("k", 2, cost=0.5) is True


# --- from_records ----------------------------------------------------------


def test_from_records_restores_state(config):
    limiter = TokenBucketLimiter.from_records(
        config,
        [
            {"key": "bob", "tokens": 0, "updated_at": 4},
            {"key": "alice", "tokens": 5, "updated_at": 0},
        ],
    )
    assert limiter.keys() == ["alice", "bob"]
    assert limiter.snapshot(5) == [("alice", 5.0), ("bob", 2.0)]
    assert limiter.wait_time("bob", 4, cost=3) == 1.5


def test_from_records_empty(config):
    assert TokenBucketLimiter.from_records(config, []).keys() == []


@pytest.mark.parametrize(
    "record",
    [
        {"key": "a", "tokens": 1},
        {"key": "a", "updated_at": 0},
        {"tokens": 1, "updated_at": 0},
        {"key": "a", "tokens": 1, "updated_at": 0, "extra": 1},
        {},
    ],
)
def test_from_records_rejects_wrong_fields(config, record):
    with pytest.raises(ValueError, match="fields"):
        TokenBucketLimiter.from_records(config, [record])


@pytest.mark.parametrize(
    "record",
    [
        {"key": "", "tokens": 1, "updated_at": 0},
        {"key": "a ", "tokens": 1, "updated_at": 0},
        {"key": "a", "tokens": -1, "updated_at": 0},
        {"key": "a", "tokens": 5.5, "updated_at": 0},
        {"key": "a", "tokens": 1, "updated_at": -1},
        {"key": "a", "tokens": math.nan, "updated_at": 0},
        {"key": "a", "tokens": 1, "updated_at": math.inf},
    ],
)
def test_from_records_rejects_bad_values(config, record):
    with pytest.raises(ValueError):
        TokenBucketLimiter.from_records(config, [record])


@pytest.mark.parametrize(
    "record",
    [
        ["a", 1, 0],
        "a",
        None,
        {"key": 1, "tokens": 1, "updated_at": 0},
        {"key": "a", "tokens": "1", "updated_at": 0},
        {"key": "a", "tokens": True, "updated_at": 0},
    ],
)
def test_from_records_rejects_wrong_types(config, record):
    with pytest.raises(TypeError):
        TokenBucketLimiter.from_records(config, [record])


def test_from_records_rejects_duplicate_keys(config):
    records = [
        {"key": "a", "tokens": 1, "updated_at": 0},
        {"key": "a", "tokens": 2, "updated_at": 0},
    ]
    with pytest.raises(ValueError, match="duplicates"):
        TokenBucketLimiter.from_records(config, records)
