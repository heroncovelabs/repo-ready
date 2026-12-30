import math

import pytest

from repo_ready.d30b_token_bucket_201 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    parse_configs,
    refill,
    wait_time,
)


CONFIG = BucketConfig(capacity=4, refill_rate=2)


# --- BucketConfig / BucketState validation ---------------------------------


def test_config_coerces_to_float():
    config = BucketConfig(capacity=3, refill_rate=1)
    assert config.capacity == 3.0 and isinstance(config.capacity, float)
    assert config.refill_rate == 1.0 and isinstance(config.refill_rate, float)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", [0, -1, -0.5, math.inf, -math.inf, math.nan])
def test_config_rejects_out_of_range(field, bad):
    kwargs = {"capacity": 1, "refill_rate": 1, field: bad}
    with pytest.raises(ValueError):
        BucketConfig(**kwargs)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", [True, False, "1", None, [1]])
def test_config_rejects_non_numbers(field, bad):
    kwargs = {"capacity": 1, "refill_rate": 1, field: bad}
    with pytest.raises(TypeError):
        BucketConfig(**kwargs)


def test_state_allows_zero_boundaries():
    state = BucketState(tokens=0, updated_at=0)
    assert state == BucketState(tokens=0.0, updated_at=0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tokens": -1, "updated_at": 0},
        {"tokens": 0, "updated_at": -1},
        {"tokens": math.nan, "updated_at": 0},
        {"tokens": 0, "updated_at": math.inf},
    ],
)
def test_state_rejects_out_of_range(kwargs):
    with pytest.raises(ValueError):
        BucketState(**kwargs)


def test_state_rejects_bool():
    with pytest.raises(TypeError):
        BucketState(tokens=True, updated_at=0)


# --- refill ------------------------------------------------------------------


def test_refill_adds_elapsed_tokens():
    state = refill(CONFIG, BucketState(tokens=1, updated_at=10), 10.5)
    assert state == BucketState(tokens=2.0, updated_at=10.5)


def test_refill_caps_at_burst_ceiling():
    state = refill(CONFIG, BucketState(tokens=3, updated_at=0), 100)
    assert state.tokens == 4.0


def test_refill_zero_elapsed_is_identity():
    state = BucketState(tokens=1.5, updated_at=7)
    assert refill(CONFIG, state, 7) == state


def test_refill_rejects_time_going_backwards():
    with pytest.raises(ValueError, match="earlier"):
        refill(CONFIG, BucketState(tokens=1, updated_at=5), 4.999)


def test_refill_rejects_tokens_over_capacity():
    with pytest.raises(ValueError, match="exceed capacity"):
        refill(CONFIG, BucketState(tokens=5, updated_at=0), 1)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1])
def test_refill_rejects_bad_now(bad):
    with pytest.raises(ValueError):
        refill(CONFIG, BucketState(tokens=1, updated_at=0), bad)


def test_refill_rejects_non_numeric_now():
    with pytest.raises(TypeError):
        refill(CONFIG, BucketState(tokens=1, updated_at=0), "1")


# --- wait_time ---------------------------------------------------------------


def test_wait_time_zero_when_tokens_available():
    assert wait_time(CONFIG, BucketState(tokens=1, updated_at=0), 0) == 0.0


def test_wait_time_for_deficit():
    assert wait_time(CONFIG, BucketState(tokens=0, updated_at=0), 0, cost=3) == 1.5


def test_wait_time_accounts_for_refill_since_update():
    state = BucketState(tokens=0, updated_at=0)
    assert wait_time(CONFIG, state, 1, cost=3) == 0.5


def test_wait_time_cost_equal_to_capacity_is_allowed():
    assert wait_time(CONFIG, BucketState(tokens=0, updated_at=0), 0, cost=4) == 2.0


def test_wait_time_rejects_cost_over_burst_ceiling():
    with pytest.raises(ValueError, match="burst ceiling"):
        wait_time(CONFIG, BucketState(tokens=4, updated_at=0), 0, cost=4.5)


@pytest.mark.parametrize("bad", [0, -1, math.nan, math.inf])
def test_wait_time_rejects_bad_cost(bad):
    with pytest.raises(ValueError):
        wait_time(CONFIG, BucketState(tokens=4, updated_at=0), 0, cost=bad)


def test_wait_time_rejects_bool_cost():
    with pytest.raises(TypeError):
        wait_time(CONFIG, BucketState(tokens=4, updated_at=0), 0, cost=True)


# --- parse_configs -------------------------------------------------------------


def test_parse_configs_empty():
    assert parse_configs([]) == {}


def test_parse_configs_orders_by_key():
    configs = parse_configs(
        [
            {"key": "zeta", "capacity": 2, "refill_rate": 1},
            {"key": "alpha", "capacity": 5, "refill_rate": 0.5},
        ]
    )
    assert list(configs) == ["alpha", "zeta"]
    assert configs["alpha"] == BucketConfig(capacity=5, refill_rate=0.5)


@pytest.mark.parametrize(
    "record",
    [
        {"key": "a", "capacity": 1},
        {"key": "a", "capacity": 1, "refill_rate": 1, "extra": 0},
        {},
    ],
)
def test_parse_configs_rejects_wrong_fields(record):
    with pytest.raises(ValueError, match="fields"):
        parse_configs([record])


@pytest.mark.parametrize("record", ["key=a", None, ["a", 1, 1]])
def test_parse_configs_rejects_non_mapping(record):
    with pytest.raises(TypeError, match="mapping"):
        parse_configs([record])


def test_parse_configs_rejects_duplicate_keys():
    record = {"key": "a", "capacity": 1, "refill_rate": 1}
    with pytest.raises(ValueError, match="duplicates"):
        parse_configs([record, dict(record)])


@pytest.mark.parametrize("key", ["", " a", "a ", "a\n", "a b", "ключ"])
def test_parse_configs_rejects_malformed_keys(key):
    with pytest.raises(ValueError, match="key"):
        parse_configs([{"key": key, "capacity": 1, "refill_rate": 1}])


def test_parse_configs_rejects_non_string_key():
    with pytest.raises(TypeError):
        parse_configs([{"key": 1, "capacity": 1, "refill_rate": 1}])


def test_parse_configs_rejects_bad_values():
    with pytest.raises(ValueError):
        parse_configs([{"key": "a", "capacity": 0, "refill_rate": 1}])
    with pytest.raises(TypeError):
        parse_configs([{"key": "a", "capacity": 1, "refill_rate": "1"}])


# --- TokenBucketLimiter --------------------------------------------------------


def test_limiter_burst_then_deny():
    limiter = TokenBucketLimiter(default=CONFIG)
    results = [limiter.try_acquire("user", now=0) for _ in range(5)]
    assert [d.allowed for d in results] == [True, True, True, True, False]
    assert results[3] == Decision(allowed=True, remaining=0.0, retry_after=0.0)
    assert results[4] == Decision(allowed=False, remaining=0.0, retry_after=0.5)


def test_limiter_refills_over_time():
    limiter = TokenBucketLimiter(default=CONFIG)
    assert limiter.try_acquire("user", now=0, cost=4).allowed
    assert not limiter.try_acquire("user", now=0.25).allowed
    decision = limiter.try_acquire("user", now=0.5)
    assert decision == Decision(allowed=True, remaining=0.0, retry_after=0.0)


def test_limiter_keys_are_independent():
    limiter = TokenBucketLimiter(default=CONFIG)
    limiter.try_acquire("a", now=0, cost=4)
    assert limiter.try_acquire("b", now=0, cost=4).allowed


def test_limiter_per_key_configs_override_default():
    limiter = TokenBucketLimiter(
        default=CONFIG, configs={"vip": BucketConfig(capacity=10, refill_rate=5)}
    )
    assert limiter.config_for("vip").capacity == 10.0
    assert limiter.config_for("other") is CONFIG
    assert limiter.try_acquire("vip", now=0, cost=10).allowed


def test_limiter_without_default_rejects_unknown_key():
    limiter = TokenBucketLimiter(configs=parse_configs([]))
    with pytest.raises(KeyError):
        limiter.try_acquire("anyone", now=0)


def test_limiter_wait_time_does_not_consume():
    limiter = TokenBucketLimiter(default=CONFIG)
    limiter.try_acquire("k", now=0, cost=3)
    assert limiter.wait_time("k", now=0, cost=2) == 0.5
    assert limiter.wait_time("k", now=0, cost=2) == 0.5
    assert limiter.wait_time("k", now=1, cost=2) == 0.0
    assert limiter.snapshot(now=0) == (("k", 1.0),)


def test_limiter_denied_attempt_keeps_tokens():
    limiter = TokenBucketLimiter(default=CONFIG)
    limiter.try_acquire("k", now=0, cost=3)
    decision = limiter.try_acquire("k", now=0, cost=4)
    assert decision == Decision(allowed=False, remaining=1.0, retry_after=1.5)
    assert limiter.snapshot(now=0) == (("k", 1.0),)


def test_limiter_rejects_cost_over_ceiling_without_tracking_key():
    limiter = TokenBucketLimiter(default=CONFIG)
    with pytest.raises(ValueError, match="burst ceiling"):
        limiter.try_acquire("k", now=0, cost=5)
    assert limiter.snapshot(now=0) == ()


def test_limiter_rejects_time_going_backwards():
    limiter = TokenBucketLimiter(default=CONFIG)
    limiter.try_acquire("k", now=5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.try_acquire("k", now=4)
    with pytest.raises(ValueError, match="earlier"):
        limiter.snapshot(now=4)


def test_limiter_snapshot_empty_and_sorted():
    limiter = TokenBucketLimiter(default=CONFIG)
    assert limiter.snapshot(now=0) == ()
    for key in ["m", "a", "z"]:
        limiter.try_acquire(key, now=0, cost=2)
    assert limiter.snapshot(now=0.5) == (("a", 3.0), ("m", 3.0), ("z", 3.0))


@pytest.mark.parametrize("key", ["", "a b", "a\n", "x/y"])
def test_limiter_rejects_malformed_keys(key):
    limiter = TokenBucketLimiter(default=CONFIG)
    with pytest.raises(ValueError, match="key"):
        limiter.try_acquire(key, now=0)


def test_limiter_rejects_non_string_key():
    limiter = TokenBucketLimiter(default=CONFIG)
    with pytest.raises(TypeError):
        limiter.try_acquire(None, now=0)


def test_limiter_rejects_bad_constructor_args():
    with pytest.raises(TypeError):
        TokenBucketLimiter(default={"capacity": 1, "refill_rate": 1})
    with pytest.raises(TypeError):
        TokenBucketLimiter(configs={"a": (1, 1)})
    with pytest.raises(ValueError):
        TokenBucketLimiter(configs={"bad key": CONFIG})


def test_limiter_is_deterministic():
    def run():
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=3, refill_rate=1.5))
        timeline = [("a", 0), ("b", 0.1), ("a", 0.2), ("a", 0.3), ("a", 0.4), ("b", 2)]
        return [limiter.try_acquire(key, now) for key, now in timeline]

    assert run() == run()
