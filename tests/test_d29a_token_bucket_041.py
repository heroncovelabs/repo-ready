import math

import pytest

from repo_ready.d29a_token_bucket_041 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    process_requests,
    refill,
    wait_time,
)

CONFIG = BucketConfig(capacity=3, refill_rate=1)


# --- BucketConfig / BucketState validation ---------------------------------


def test_config_coerces_to_float():
    config = BucketConfig(capacity=2, refill_rate=0.5)
    assert config.capacity == 2.0 and isinstance(config.capacity, float)
    assert config.refill_rate == 0.5


@pytest.mark.parametrize("field", ["capacity", "refill_rate"])
@pytest.mark.parametrize("bad", [0, -1, -0.0, math.inf, -math.inf, math.nan])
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


def test_config_is_frozen():
    with pytest.raises(AttributeError):
        CONFIG.capacity = 10


@pytest.mark.parametrize(
    "tokens, updated_at", [(-0.1, 0), (0, -1), (math.nan, 0), (0, math.inf)]
)
def test_state_rejects_bad_values(tokens, updated_at):
    with pytest.raises(ValueError):
        BucketState(tokens=tokens, updated_at=updated_at)


def test_state_rejects_bool():
    with pytest.raises(TypeError):
        BucketState(tokens=True, updated_at=0)


# --- refill ------------------------------------------------------------------


def test_refill_adds_elapsed_tokens():
    state = refill(BucketState(tokens=0, updated_at=10), CONFIG, 12)
    assert state == BucketState(tokens=2.0, updated_at=12.0)


def test_refill_caps_at_capacity():
    state = refill(BucketState(tokens=2, updated_at=0), CONFIG, 100)
    assert state.tokens == 3.0


def test_refill_zero_elapsed_is_identity():
    state = BucketState(tokens=1.5, updated_at=4)
    assert refill(state, CONFIG, 4) == state


def test_refill_fractional_rate():
    config = BucketConfig(capacity=10, refill_rate=0.25)
    state = refill(BucketState(tokens=0, updated_at=0), config, 6)
    assert state.tokens == pytest.approx(1.5)


def test_refill_rejects_backwards_time():
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(tokens=0, updated_at=5), CONFIG, 4.999)


@pytest.mark.parametrize("now", [-1, math.nan, math.inf])
def test_refill_rejects_bad_now(now):
    with pytest.raises(ValueError):
        refill(BucketState(tokens=0, updated_at=0), CONFIG, now)


# --- wait_time ---------------------------------------------------------------


def test_wait_time_zero_when_enough_tokens():
    assert wait_time(3, 3, CONFIG) == 0.0
    assert wait_time(2.5, 1, CONFIG) == 0.0


def test_wait_time_deficit_over_rate():
    config = BucketConfig(capacity=4, refill_rate=2)
    assert wait_time(1, 4, config) == pytest.approx(1.5)
    assert wait_time(0, 1, config) == pytest.approx(0.5)


@pytest.mark.parametrize("cost", [0, -1, 3.0001, math.nan, math.inf])
def test_wait_time_rejects_bad_cost(cost):
    with pytest.raises(ValueError):
        wait_time(0, cost, CONFIG)


def test_wait_time_rejects_negative_tokens():
    with pytest.raises(ValueError):
        wait_time(-1, 1, CONFIG)


@pytest.mark.parametrize("bad", ["1", None, True])
def test_wait_time_rejects_non_numbers(bad):
    with pytest.raises(TypeError):
        wait_time(0, bad, CONFIG)


# --- TokenBucketLimiter ------------------------------------------------------


def test_new_key_starts_full():
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.peek("a", 0) == 3.0
    assert limiter.snapshot() == ()


def test_burst_then_deny_with_wait():
    limiter = TokenBucketLimiter(CONFIG)
    results = [limiter.acquire("a", 0) for _ in range(4)]
    assert [d.allowed for d in results] == [True, True, True, False]
    assert results[2].tokens_remaining == 0.0
    denied = results[3]
    assert denied == Decision(
        key="a", at=0.0, cost=1.0, allowed=False,
        tokens_remaining=0.0, wait_seconds=1.0,
    )


def test_wait_estimate_is_accurate():
    limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=0.5))
    limiter.acquire("a", 0, cost=2)
    denied = limiter.acquire("a", 1, cost=2)
    assert not denied.allowed
    assert denied.tokens_remaining == pytest.approx(0.5)
    assert denied.wait_seconds == pytest.approx(3.0)
    assert limiter.wait_time("a", 1, cost=2) == pytest.approx(3.0)
    assert limiter.acquire("a", 1 + denied.wait_seconds, cost=2).allowed


def test_exact_capacity_cost_allowed():
    limiter = TokenBucketLimiter(CONFIG)
    decision = limiter.acquire("a", 0, cost=3)
    assert decision.allowed and decision.tokens_remaining == 0.0


def test_cost_above_capacity_rejected():
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError, match="exceeds"):
        limiter.acquire("a", 0, cost=3.5)
    assert limiter.snapshot() == ()


def test_refill_never_exceeds_burst_ceiling():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=1)
    assert limiter.peek("a", 1000) == 3.0


def test_keys_are_independent():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=3)
    assert limiter.peek("a", 0) == 0.0
    assert limiter.peek("b", 0) == 3.0
    assert limiter.acquire("b", 0).allowed


def test_overrides_apply_per_key():
    big = BucketConfig(capacity=10, refill_rate=5)
    limiter = TokenBucketLimiter(CONFIG, overrides={"vip": big})
    assert limiter.config_for("vip") is big
    assert limiter.config_for("other") is CONFIG
    assert limiter.acquire("vip", 0, cost=10).allowed
    with pytest.raises(ValueError):
        limiter.acquire("other", 0, cost=10)


def test_peek_and_wait_time_do_not_mutate():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=3)
    before = limiter.snapshot()
    limiter.peek("a", 1)
    limiter.wait_time("a", 1, cost=2)
    assert limiter.snapshot() == before


def test_denied_attempt_records_refill():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=3)
    limiter.acquire("a", 0.5, cost=1)
    assert limiter.snapshot() == (("a", BucketState(tokens=0.5, updated_at=0.5)),)


def test_snapshot_sorted_by_key():
    limiter = TokenBucketLimiter(CONFIG)
    for key in ["zeta", "alpha", "Mid"]:
        limiter.acquire(key, 0)
    assert [key for key, _ in limiter.snapshot()] == ["Mid", "alpha", "zeta"]


def test_backwards_time_rejected_per_key():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.acquire("a", 4)
    # Other keys keep their own clocks.
    assert limiter.acquire("b", 1).allowed


@pytest.mark.parametrize("key", ["", " a", "a ", "a\n", "\t"])
def test_bad_key_value(key):
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError):
        limiter.acquire(key, 0)
    with pytest.raises(ValueError):
        limiter.peek(key, 0)


@pytest.mark.parametrize("key", [None, 1, b"a"])
def test_bad_key_type(key):
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG).acquire(key, 0)


@pytest.mark.parametrize("now", [-0.001, math.nan, math.inf])
def test_bad_now(now):
    with pytest.raises(ValueError):
        TokenBucketLimiter(CONFIG).acquire("a", now)


def test_limiter_rejects_bad_config():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG, overrides={"a": (1, 1)})
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG, overrides=[("a", CONFIG)])
    with pytest.raises(ValueError):
        TokenBucketLimiter(CONFIG, overrides={"": CONFIG})


# --- process_requests --------------------------------------------------------


def test_process_empty():
    assert process_requests(CONFIG, []) == []


def test_process_orders_by_time_then_position():
    records = [
        {"key": "a", "at": 2},
        {"key": "a", "at": 0, "cost": 3},
        {"key": "b", "at": 0},
        {"key": "a", "at": 0},
    ]
    decisions = process_requests(CONFIG, records)
    assert [(d.key, d.at, d.allowed) for d in decisions] == [
        ("a", 0.0, True),
        ("b", 0.0, True),
        ("a", 0.0, False),
        ("a", 2.0, True),
    ]
    assert decisions[2].wait_seconds == 1.0
    assert decisions[3].tokens_remaining == 1.0


def test_process_is_deterministic():
    records = [{"key": k, "at": t} for t in (0, 0.5, 1) for k in ("y", "x")]
    assert process_requests(CONFIG, records) == process_requests(CONFIG, records)


def test_process_uses_overrides():
    records = [{"key": "vip", "at": 0, "cost": 5}]
    overrides = {"vip": BucketConfig(capacity=5, refill_rate=1)}
    assert process_requests(CONFIG, records, overrides)[0].allowed


def test_process_accepts_generator():
    decisions = process_requests(CONFIG, ({"key": "a", "at": t} for t in range(2)))
    assert len(decisions) == 2


@pytest.mark.parametrize(
    "record, error, message",
    [
        (["a", 0], TypeError, "record 1 must be a mapping"),
        ({"at": 0}, ValueError, "missing 'key'"),
        ({"key": "a"}, ValueError, "missing 'at'"),
        ({"key": "a", "at": 0, "extra": 1}, ValueError, "unknown fields"),
        ({"key": "", "at": 0}, ValueError, "record 1: key"),
        ({"key": 3, "at": 0}, TypeError, "record 1: key"),
        ({"key": "a", "at": -1}, ValueError, "record 1: at"),
        ({"key": "a", "at": "0"}, TypeError, "record 1: at"),
        ({"key": "a", "at": math.nan}, ValueError, "record 1: at"),
        ({"key": "a", "at": 0, "cost": 0}, ValueError, "record 1: cost"),
        ({"key": "a", "at": 0, "cost": 4}, ValueError, "record 1: cost"),
        ({"key": "a", "at": 0, "cost": True}, TypeError, "record 1: cost"),
        ({"key": "a", "at": 0, "cost": None}, TypeError, "record 1: cost"),
    ],
)
def test_process_rejects_malformed_records(record, error, message):
    with pytest.raises(error, match=message):
        process_requests(CONFIG, [{"key": "ok", "at": 0}, record])
