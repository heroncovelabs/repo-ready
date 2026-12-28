import math

import pytest

from repo_ready.d28f_token_bucket_161 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    evaluate_requests,
    refill,
    wait_time,
)


def test_config_normalises_to_float():
    config = BucketConfig(capacity=5, refill_rate=2)
    assert config.capacity == 5.0
    assert isinstance(config.capacity, float)
    assert isinstance(config.refill_rate, float)


@pytest.mark.parametrize(
    ("capacity", "refill_rate", "error"),
    [
        (0, 1, ValueError),
        (-1, 1, ValueError),
        (1, -0.5, ValueError),
        (math.inf, 1, ValueError),
        (1, math.nan, ValueError),
        (True, 1, TypeError),
        ("5", 1, TypeError),
        (1, None, TypeError),
    ],
)
def test_config_rejects_invalid_values(capacity, refill_rate, error):
    with pytest.raises(error):
        BucketConfig(capacity=capacity, refill_rate=refill_rate)


def test_state_rejects_negative_tokens_and_bad_time():
    with pytest.raises(ValueError):
        BucketState(tokens=-1, updated_at=0)
    with pytest.raises(ValueError):
        BucketState(tokens=1, updated_at=math.inf)


def test_refill_adds_tokens_and_caps_at_capacity():
    config = BucketConfig(capacity=4, refill_rate=0.5)
    state = BucketState(tokens=1, updated_at=10)
    assert refill(state, config, 12) == BucketState(tokens=2.0, updated_at=12.0)
    assert refill(state, config, 100) == BucketState(tokens=4.0, updated_at=100.0)


def test_refill_with_zero_elapsed_is_identity():
    config = BucketConfig(capacity=4, refill_rate=1)
    state = BucketState(tokens=1.5, updated_at=3)
    assert refill(state, config, 3) == state


def test_refill_rejects_time_going_backwards():
    config = BucketConfig(capacity=4, refill_rate=1)
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(tokens=1, updated_at=5), config, 4)


def test_wait_time_values():
    config = BucketConfig(capacity=4, refill_rate=2)
    state = BucketState(tokens=1, updated_at=0)
    assert wait_time(state, config, 0) == 0.0
    assert wait_time(state, config, 0, cost=4) == 1.5
    assert wait_time(state, config, 0.5, cost=4) == 1.0
    assert wait_time(state, config, 10, cost=4) == 0.0


def test_wait_time_is_infinite_without_refill():
    config = BucketConfig(capacity=2, refill_rate=0)
    state = BucketState(tokens=0, updated_at=0)
    assert wait_time(state, config, 0) == math.inf


@pytest.mark.parametrize("cost", [0, -1, 5, math.nan, "1", False])
def test_wait_time_rejects_invalid_cost(cost):
    config = BucketConfig(capacity=4, refill_rate=1)
    with pytest.raises((TypeError, ValueError)):
        wait_time(BucketState(tokens=4, updated_at=0), config, 0, cost=cost)


def test_limiter_allows_burst_then_denies():
    limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1))
    decisions = [limiter.acquire("a", 0) for _ in range(4)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert [d.tokens_remaining for d in decisions] == [2.0, 1.0, 0.0, 0.0]
    assert decisions[-1].wait_seconds == 1.0


def test_limiter_refills_over_time():
    limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=0.5))
    limiter.acquire("a", 0, cost=2)
    assert not limiter.acquire("a", 1).allowed
    assert limiter.wait_time("a", 1) == 1.0
    decision = limiter.acquire("a", 2)
    assert decision == Decision(
        key="a", at=2.0, cost=1.0, allowed=True, tokens_remaining=0.0, wait_seconds=0.0
    )


def test_denied_request_spends_nothing():
    limiter = TokenBucketLimiter(BucketConfig(capacity=4, refill_rate=1))
    limiter.acquire("a", 0, cost=3)
    denied = limiter.acquire("a", 0, cost=2)
    assert not denied.allowed
    assert denied.tokens_remaining == 1.0
    assert limiter.peek("a", 0) == 1.0


def test_keys_are_independent_and_overrides_apply():
    limiter = TokenBucketLimiter(
        BucketConfig(capacity=1, refill_rate=1),
        overrides={"vip": BucketConfig(capacity=5, refill_rate=1)},
    )
    assert limiter.acquire("a", 0).allowed
    assert not limiter.acquire("a", 0).allowed
    assert limiter.acquire("b", 0).allowed
    assert limiter.acquire("vip", 0, cost=5).allowed
    assert limiter.config_for("vip").capacity == 5.0
    assert limiter.config_for("other").capacity == 1.0


def test_unseen_key_starts_full_and_peek_does_not_mutate():
    limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1))
    assert limiter.peek("new", 7) == 3.0
    assert limiter.wait_time("new", 7, cost=3) == 0.0
    assert limiter.snapshot() == ()


def test_snapshot_is_sorted_by_key():
    limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
    for key in ("zeta", "alpha", "mid"):
        limiter.acquire(key, 0)
    assert [key for key, _ in limiter.snapshot()] == ["alpha", "mid", "zeta"]
    assert limiter.snapshot()[0][1] == BucketState(tokens=1.0, updated_at=0.0)


def test_limiter_rejects_invalid_arguments():
    limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
    with pytest.raises(ValueError):
        limiter.acquire("", 0)
    with pytest.raises(TypeError):
        limiter.acquire(1, 0)
    with pytest.raises(ValueError):
        limiter.acquire("a", math.nan)
    with pytest.raises(ValueError, match="exceeds"):
        limiter.acquire("a", 0, cost=3)
    limiter.acquire("a", 5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.acquire("a", 4)


def test_limiter_rejects_invalid_configs():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})
    with pytest.raises(TypeError):
        TokenBucketLimiter(BucketConfig(1, 1), overrides={"a": (1, 1)})
    with pytest.raises(ValueError):
        TokenBucketLimiter(BucketConfig(1, 1), overrides={"": BucketConfig(1, 1)})


def test_evaluate_requests_empty_input():
    assert evaluate_requests([], BucketConfig(capacity=1, refill_rate=1)) == []


def test_evaluate_requests_orders_by_time_then_input_index():
    records = [
        {"key": "a", "at": 2},
        {"key": "a", "at": 0, "cost": 2},
        {"key": "b", "at": 0},
        {"key": "a", "at": 0},
    ]
    decisions = evaluate_requests(records, BucketConfig(capacity=2, refill_rate=0.5))
    assert [(d.key, d.at, d.allowed) for d in decisions] == [
        ("a", 0.0, True),
        ("b", 0.0, True),
        ("a", 0.0, False),
        ("a", 2.0, True),
    ]
    assert decisions[2].wait_seconds == 2.0


def test_evaluate_requests_is_deterministic():
    records = [{"key": f"k{i % 3}", "at": i * 0.25} for i in range(12)]
    config = BucketConfig(capacity=2, refill_rate=1)
    assert evaluate_requests(records, config) == evaluate_requests(records, config)


@pytest.mark.parametrize(
    ("record", "error", "message"),
    [
        (["a", 0], TypeError, "mapping"),
        ({"at": 0}, ValueError, "missing 'key'"),
        ({"key": "a"}, ValueError, "missing 'at'"),
        ({"key": "a", "at": 0, "extra": 1}, ValueError, "unknown fields: extra"),
        ({"key": "", "at": 0}, ValueError, "record 0"),
        ({"key": "a", "at": "0"}, TypeError, "record 0"),
        ({"key": "a", "at": 0, "cost": math.inf}, ValueError, "record 0"),
        ({"key": "a", "at": 0, "cost": 0}, ValueError, "positive"),
    ],
)
def test_evaluate_requests_rejects_malformed_records(record, error, message):
    with pytest.raises(error, match=message):
        evaluate_requests([record], BucketConfig(capacity=1, refill_rate=1))
