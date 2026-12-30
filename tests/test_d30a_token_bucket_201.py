import math

import pytest

from repo_ready.d30a_token_bucket_201 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    parse_bucket_record,
    parse_bucket_records,
    refill,
    validate_key,
    wait_time,
)


def make_limiter(**overrides: BucketConfig) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketConfig(capacity=4, refill_rate=2), overrides)


# --- configuration and state -------------------------------------------------


def test_config_coerces_to_float():
    config = BucketConfig(capacity=5, refill_rate=1)
    assert config == BucketConfig(5.0, 1.0)
    assert isinstance(config.capacity, float)


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("value", [0, -1, -0.5])
def test_config_rejects_non_positive(field, value):
    kwargs = {"capacity": 1, "refill_rate": 1, field: value}
    with pytest.raises(ValueError, match=field):
        BucketConfig(**kwargs)


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, 10**400])
def test_config_rejects_non_finite(value):
    with pytest.raises(ValueError, match="finite"):
        BucketConfig(capacity=value, refill_rate=1)


@pytest.mark.parametrize("value", [True, "5", None, [5]])
def test_config_rejects_non_numbers(value):
    with pytest.raises(TypeError, match="refill_rate"):
        BucketConfig(capacity=1, refill_rate=value)


def test_state_rejects_negative_tokens_and_time():
    with pytest.raises(ValueError, match="tokens"):
        BucketState(tokens=-0.1, updated_at=0)
    with pytest.raises(ValueError, match="updated_at"):
        BucketState(tokens=0, updated_at=-1)


# --- keys ---------------------------------------------------------------------


@pytest.mark.parametrize("key", ["a", "user:42", "api.v1-read_x", "k" * 128])
def test_validate_key_accepts(key):
    assert validate_key(key) == key


@pytest.mark.parametrize("key", ["", " a", "a ", "a\n", "a/b", "k" * 129, "ключ"])
def test_validate_key_rejects_malformed(key):
    with pytest.raises(ValueError, match="key"):
        validate_key(key)


def test_validate_key_rejects_non_string():
    with pytest.raises(TypeError, match="key"):
        validate_key(7)


# --- refill math --------------------------------------------------------------


def test_refill_adds_elapsed_tokens():
    config = BucketConfig(capacity=10, refill_rate=2)
    assert refill(BucketState(1, 3), config, 5) == BucketState(5, 5)


def test_refill_caps_at_burst_ceiling():
    config = BucketConfig(capacity=10, refill_rate=2)
    assert refill(BucketState(9, 0), config, 100) == BucketState(10, 100)


def test_refill_with_zero_elapsed_is_identity():
    config = BucketConfig(capacity=10, refill_rate=2)
    assert refill(BucketState(3, 7), config, 7) == BucketState(3, 7)


def test_refill_rejects_time_going_backwards():
    config = BucketConfig(capacity=10, refill_rate=2)
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(3, 7), config, 6.999)


@pytest.mark.parametrize("now", [-1, math.nan, math.inf])
def test_refill_rejects_invalid_now(now):
    config = BucketConfig(capacity=10, refill_rate=2)
    with pytest.raises(ValueError, match="now"):
        refill(BucketState(0, 0), config, now)


# --- wait-time estimates ------------------------------------------------------


def test_wait_time_zero_when_enough_tokens():
    config = BucketConfig(capacity=10, refill_rate=2)
    assert wait_time(BucketState(3, 0), config, 3) == 0.0


def test_wait_time_for_deficit():
    config = BucketConfig(capacity=10, refill_rate=4)
    assert wait_time(BucketState(1, 0), config, 3) == 0.5


def test_wait_time_allows_cost_equal_to_capacity():
    config = BucketConfig(capacity=10, refill_rate=5)
    assert wait_time(BucketState(0, 0), config, 10) == 2.0


@pytest.mark.parametrize("cost", [0, -1, 10.5, math.nan, math.inf])
def test_wait_time_rejects_invalid_cost(cost):
    config = BucketConfig(capacity=10, refill_rate=5)
    with pytest.raises(ValueError, match="cost"):
        wait_time(BucketState(0, 0), config, cost)


def test_wait_time_rejects_bool_cost():
    config = BucketConfig(capacity=10, refill_rate=5)
    with pytest.raises(TypeError, match="cost"):
        wait_time(BucketState(0, 0), config, True)


# --- records ------------------------------------------------------------------


def test_parse_bucket_record():
    record = {"key": "api", "capacity": 10, "refill_rate": 2.5}
    assert parse_bucket_record(record) == ("api", BucketConfig(10, 2.5))


def test_parse_bucket_records_sorted_by_key():
    records = [
        {"key": "b", "capacity": 2, "refill_rate": 1},
        {"key": "a", "capacity": 1, "refill_rate": 1},
    ]
    assert list(parse_bucket_records(records)) == ["a", "b"]


def test_parse_bucket_records_empty():
    assert parse_bucket_records([]) == {}


def test_parse_bucket_records_rejects_duplicates():
    record = {"key": "a", "capacity": 1, "refill_rate": 1}
    with pytest.raises(ValueError, match="duplicate"):
        parse_bucket_records([record, dict(record)])


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"capacity": 1, "refill_rate": 1}, "missing fields: key"),
        ({"key": "a"}, "missing fields: capacity, refill_rate"),
        ({"key": "a", "capacity": 1, "refill_rate": 1, "x": 1}, "unknown fields: x"),
        ({"key": "", "capacity": 1, "refill_rate": 1}, "key"),
        ({"key": "a", "capacity": 0, "refill_rate": 1}, "capacity"),
        ({"key": "a", "capacity": 1, "refill_rate": -2}, "refill_rate"),
    ],
)
def test_parse_bucket_record_rejects_malformed(record, message):
    with pytest.raises(ValueError, match=message):
        parse_bucket_record(record)


@pytest.mark.parametrize(
    "record",
    [
        None,
        [("key", "a")],
        {"key": 1, "capacity": 1, "refill_rate": 1},
        {"key": "a", "capacity": "1", "refill_rate": 1},
    ],
)
def test_parse_bucket_record_rejects_wrong_types(record):
    with pytest.raises(TypeError):
        parse_bucket_record(record)


# --- limiter ------------------------------------------------------------------


def test_new_key_starts_full():
    assert make_limiter().available("a", 10) == 4.0


def test_burst_then_deny_with_retry_after():
    limiter = make_limiter()
    for expected in (3.0, 2.0, 1.0, 0.0):
        assert limiter.try_acquire("a", 0) == Decision(True, expected, 0.0)
    assert limiter.try_acquire("a", 0) == Decision(False, 0.0, 0.5)


def test_denied_request_does_not_spend_tokens():
    limiter = make_limiter()
    limiter.try_acquire("a", 0, cost=3)
    assert limiter.try_acquire("a", 0, cost=2) == Decision(False, 1.0, 0.5)
    assert limiter.available("a", 0) == 1.0


def test_refill_allows_request_after_wait():
    limiter = make_limiter()
    limiter.try_acquire("a", 0, cost=4)
    wait = limiter.wait_time("a", 0, cost=3)
    assert wait == 1.5
    assert limiter.try_acquire("a", wait, cost=3) == Decision(True, 0.0, 0.0)


def test_keys_are_independent():
    limiter = make_limiter()
    limiter.try_acquire("a", 0, cost=4)
    assert limiter.available("b", 0) == 4.0
    assert limiter.available("a", 0) == 0.0


def test_overrides_apply_per_key():
    limiter = make_limiter(vip=BucketConfig(capacity=10, refill_rate=5))
    assert limiter.config_for("vip") == BucketConfig(10, 5)
    assert limiter.config_for("other") == BucketConfig(4, 2)
    assert limiter.try_acquire("vip", 0, cost=10).allowed


def test_cost_above_burst_ceiling_rejected():
    limiter = make_limiter()
    with pytest.raises(ValueError, match="capacity"):
        limiter.try_acquire("a", 0, cost=5)


def test_time_going_backwards_rejected_and_state_kept():
    limiter = make_limiter()
    limiter.try_acquire("a", 5, cost=4)
    with pytest.raises(ValueError, match="earlier"):
        limiter.try_acquire("a", 4)
    assert limiter.snapshot() == (("a", BucketState(0, 5)),)


@pytest.mark.parametrize("now", [-0.1, math.nan])
def test_limiter_rejects_invalid_now(now):
    with pytest.raises(ValueError, match="now"):
        make_limiter().available("a", now)
    with pytest.raises(ValueError, match="now"):
        make_limiter().wait_time("a", now)


def test_limiter_rejects_invalid_key():
    with pytest.raises(ValueError, match="key"):
        make_limiter().try_acquire("bad key", 0)


def test_snapshot_empty_and_sorted():
    limiter = make_limiter()
    assert limiter.snapshot() == ()
    for key in ("c", "a", "b"):
        limiter.try_acquire(key, 1)
    assert [key for key, _ in limiter.snapshot()] == ["a", "b", "c"]


def test_limiter_rejects_bad_construction():
    with pytest.raises(TypeError, match="default"):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})
    with pytest.raises(TypeError, match="override"):
        make_limiter(a={"capacity": 1, "refill_rate": 1})
    with pytest.raises(ValueError, match="key"):
        TokenBucketLimiter(BucketConfig(1, 1), {"bad key": BucketConfig(1, 1)})


def test_identical_call_sequences_are_deterministic():
    def run() -> list[Decision]:
        limiter = make_limiter()
        return [limiter.try_acquire("k", t / 4, cost=1.5) for t in range(12)]

    assert run() == run()
