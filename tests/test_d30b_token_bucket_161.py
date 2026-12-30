import math

import pytest

from repo_ready.d30b_token_bucket_161 import (
    BucketConfig,
    BucketState,
    TokenBucketLimiter,
    parse_bucket_records,
    refill,
    wait_time,
)


# --- BucketConfig / BucketState validation -------------------------------


def test_config_normalises_to_float():
    config = BucketConfig(capacity=5, refill_rate=2)
    assert config.capacity == 5.0 and isinstance(config.capacity, float)
    assert config.refill_rate == 2.0 and isinstance(config.refill_rate, float)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [0, -1, -0.5, math.inf, -math.inf, math.nan, 10**400])
def test_config_rejects_out_of_range(field, value):
    kwargs = {"capacity": 1, "refill_rate": 1, field: value}
    with pytest.raises(ValueError):
        BucketConfig(**kwargs)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [True, False, "1", None, [1]])
def test_config_rejects_non_numbers(field, value):
    kwargs = {"capacity": 1, "refill_rate": 1, field: value}
    with pytest.raises(TypeError):
        BucketConfig(**kwargs)


def test_config_is_frozen():
    config = BucketConfig(capacity=1, refill_rate=1)
    with pytest.raises(AttributeError):
        config.capacity = 2  # type: ignore[misc]


def test_state_accepts_zero_tokens():
    assert BucketState(tokens=0, updated_at=0).tokens == 0.0


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"tokens": -0.1, "updated_at": 0}, ValueError),
        ({"tokens": math.nan, "updated_at": 0}, ValueError),
        ({"tokens": 1, "updated_at": math.inf}, ValueError),
        ({"tokens": "1", "updated_at": 0}, TypeError),
        ({"tokens": 1, "updated_at": True}, TypeError),
    ],
)
def test_state_rejects_invalid(kwargs, error):
    with pytest.raises(error):
        BucketState(**kwargs)


# --- refill ----------------------------------------------------------------


def test_refill_adds_elapsed_tokens():
    config = BucketConfig(capacity=10, refill_rate=2)
    state = refill(BucketState(tokens=1, updated_at=5), config, 7.5)
    assert state == BucketState(tokens=6, updated_at=7.5)


def test_refill_caps_at_burst_ceiling():
    config = BucketConfig(capacity=4, refill_rate=1)
    assert refill(BucketState(tokens=3, updated_at=0), config, 100).tokens == 4


def test_refill_zero_elapsed_is_identity():
    config = BucketConfig(capacity=4, refill_rate=1)
    state = BucketState(tokens=2.5, updated_at=3)
    assert refill(state, config, 3) == state


def test_refill_rejects_time_going_backwards():
    config = BucketConfig(capacity=4, refill_rate=1)
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(tokens=1, updated_at=10), config, 9.999)


@pytest.mark.parametrize("now, error", [(math.nan, ValueError), ("10", TypeError), (None, TypeError)])
def test_refill_rejects_invalid_now(now, error):
    config = BucketConfig(capacity=4, refill_rate=1)
    with pytest.raises(error):
        refill(BucketState(tokens=1, updated_at=0), config, now)


# --- wait_time ---------------------------------------------------------------


def test_wait_time_zero_when_enough_tokens():
    config = BucketConfig(capacity=5, refill_rate=1)
    assert wait_time(BucketState(tokens=3, updated_at=0), config, 3) == 0.0


def test_wait_time_computes_deficit():
    config = BucketConfig(capacity=5, refill_rate=4)
    assert wait_time(BucketState(tokens=1, updated_at=0), config, 3) == 0.5


def test_wait_time_for_full_capacity_from_empty():
    config = BucketConfig(capacity=8, refill_rate=2)
    assert wait_time(BucketState(tokens=0, updated_at=0), config, 8) == 4.0


@pytest.mark.parametrize("cost, error", [(0, ValueError), (-1, ValueError), (5.5, ValueError),
                                         (math.nan, ValueError), (True, TypeError), ("1", TypeError)])
def test_wait_time_rejects_invalid_cost(cost, error):
    config = BucketConfig(capacity=5, refill_rate=1)
    with pytest.raises(error):
        wait_time(BucketState(tokens=0, updated_at=0), config, cost)


# --- parse_bucket_records ------------------------------------------------------


def test_parse_records_empty():
    assert parse_bucket_records([]) == {}


def test_parse_records_sorted_by_key():
    configs = parse_bucket_records(
        [
            {"key": "zeta", "capacity": 2, "refill_rate": 1},
            {"key": "alpha", "capacity": 10, "refill_rate": 0.5},
        ]
    )
    assert list(configs) == ["alpha", "zeta"]
    assert configs["alpha"] == BucketConfig(capacity=10, refill_rate=0.5)


@pytest.mark.parametrize(
    "record, error, message",
    [
        ({"key": "a", "capacity": 1}, ValueError, "missing fields: refill_rate"),
        ({"key": "a", "capacity": 1, "refill_rate": 1, "extra": 0}, ValueError, "unknown fields: extra"),
        ({"key": "", "capacity": 1, "refill_rate": 1}, ValueError, "key"),
        ({"key": " a", "capacity": 1, "refill_rate": 1}, ValueError, "key"),
        ({"key": "a\n", "capacity": 1, "refill_rate": 1}, ValueError, "key"),
        ({"key": 7, "capacity": 1, "refill_rate": 1}, TypeError, "key"),
        ({"key": "a", "capacity": 0, "refill_rate": 1}, ValueError, "capacity"),
        ({"key": "a", "capacity": 1, "refill_rate": "fast"}, TypeError, "refill_rate"),
        (["a", 1, 1], TypeError, "record 0"),
    ],
)
def test_parse_records_rejects_malformed(record, error, message):
    with pytest.raises(error, match=message):
        parse_bucket_records([record])


def test_parse_records_rejects_duplicate_keys():
    record = {"key": "a", "capacity": 1, "refill_rate": 1}
    with pytest.raises(ValueError, match="record 1 duplicates key 'a'"):
        parse_bucket_records([record, dict(record)])


@pytest.mark.parametrize("records", ["abc", b"abc", {"key": "a", "capacity": 1, "refill_rate": 1}])
def test_parse_records_rejects_non_list_input(records):
    with pytest.raises(TypeError):
        parse_bucket_records(records)


# --- TokenBucketLimiter --------------------------------------------------------


def make_limiter(**overrides):
    return TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1), overrides or None)


def test_new_key_starts_full_and_is_untracked():
    limiter = make_limiter()
    assert limiter.available("user", 0) == 3
    assert limiter.wait_time("user", 0, 3) == 0.0
    assert limiter.keys() == []
    assert limiter.snapshot(0) == []


def test_burst_then_throttle_then_refill():
    limiter = make_limiter()
    assert [limiter.try_acquire("user", 0) for _ in range(4)] == [True, True, True, False]
    assert limiter.available("user", 0) == 0
    assert limiter.wait_time("user", 0) == 1.0
    assert limiter.wait_time("user", 0.25, 2) == 1.75
    assert limiter.try_acquire("user", 0.5) is False
    assert limiter.try_acquire("user", 1.0) is True
    assert limiter.available("user", 1.0) == 0


def test_refill_never_exceeds_burst_ceiling():
    limiter = make_limiter()
    limiter.try_acquire("user", 0, 3)
    assert limiter.available("user", 1000) == 3


def test_failed_acquire_does_not_consume():
    limiter = make_limiter()
    assert limiter.try_acquire("user", 0, 2) is True
    assert limiter.try_acquire("user", 0, 2) is False
    assert limiter.available("user", 0) == 1


def test_keys_are_independent():
    limiter = make_limiter()
    limiter.try_acquire("a", 0, 3)
    assert limiter.available("a", 0) == 0
    assert limiter.available("b", 0) == 3


def test_overrides_apply_per_key():
    limiter = make_limiter(vip=BucketConfig(capacity=10, refill_rate=5))
    assert limiter.config_for("vip") == BucketConfig(capacity=10, refill_rate=5)
    assert limiter.config_for("other") == BucketConfig(capacity=3, refill_rate=1)
    assert limiter.try_acquire("vip", 0, 10) is True
    assert limiter.wait_time("vip", 0, 10) == 2.0
    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        limiter.try_acquire("other", 0, 10)


def test_keys_and_snapshot_are_sorted():
    limiter = make_limiter()
    for key in ["mike", "alpha", "zulu"]:
        limiter.try_acquire(key, 0)
    assert limiter.keys() == ["alpha", "mike", "zulu"]
    assert limiter.snapshot(0.5) == [("alpha", 2.5), ("mike", 2.5), ("zulu", 2.5)]


def test_limiter_rejects_time_going_backwards():
    limiter = make_limiter()
    limiter.try_acquire("user", 10)
    with pytest.raises(ValueError, match="earlier"):
        limiter.try_acquire("user", 9)
    with pytest.raises(ValueError, match="earlier"):
        limiter.wait_time("user", 9)


def test_limiter_invalid_cost_leaves_state_untouched():
    limiter = make_limiter()
    with pytest.raises(ValueError):
        limiter.try_acquire("user", 0, 0)
    assert limiter.keys() == []


@pytest.mark.parametrize("key, error", [("", ValueError), (" user", ValueError), (None, TypeError), (1, TypeError)])
def test_limiter_rejects_invalid_keys(key, error):
    limiter = make_limiter()
    with pytest.raises(error):
        limiter.try_acquire(key, 0)


def test_limiter_rejects_invalid_now_for_new_key():
    limiter = make_limiter()
    with pytest.raises(ValueError):
        limiter.available("user", math.nan)
    with pytest.raises(TypeError):
        limiter.try_acquire("user", "0")


def test_limiter_rejects_invalid_construction():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TokenBucketLimiter(BucketConfig(1, 1), {"a": {"capacity": 1}})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        TokenBucketLimiter(BucketConfig(1, 1), [("a", BucketConfig(1, 1))])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TokenBucketLimiter(BucketConfig(1, 1), {"": BucketConfig(1, 1)})
