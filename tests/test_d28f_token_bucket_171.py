import math

import pytest

from repo_ready.d28f_token_bucket_171 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    simulate,
    wait_time,
)


def make_limiter(capacity: float = 3, refill_rate: float = 1, **overrides: BucketConfig):
    return TokenBucketLimiter(BucketConfig(capacity, refill_rate), overrides or None)


# --- BucketConfig / BucketState validation ---------------------------------


def test_config_normalizes_to_float():
    config = BucketConfig(5, 2)
    assert config.capacity == 5.0 and isinstance(config.capacity, float)
    assert config.refill_rate == 2.0 and isinstance(config.refill_rate, float)


def test_config_allows_zero_refill_rate():
    assert BucketConfig(1, 0).refill_rate == 0.0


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
        BucketConfig(capacity, refill_rate)


@pytest.mark.parametrize(
    ("tokens", "updated_at", "error"),
    [(-0.1, 0, ValueError), (1, math.inf, ValueError), ("1", 0, TypeError)],
)
def test_state_rejects_invalid_values(tokens, updated_at, error):
    with pytest.raises(error):
        BucketState(tokens, updated_at)


# --- refill ----------------------------------------------------------------


def test_refill_adds_tokens_for_elapsed_time():
    state = refill(BucketState(1, 10), BucketConfig(10, 2), 12.5)
    assert state == BucketState(6.0, 12.5)


def test_refill_caps_at_burst_ceiling():
    assert refill(BucketState(1, 0), BucketConfig(4, 1), 100).tokens == 4.0


def test_refill_with_zero_elapsed_is_identity():
    state = BucketState(2, 5)
    assert refill(state, BucketConfig(4, 1), 5) == state


def test_refill_rejects_time_going_backwards():
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(1, 10), BucketConfig(4, 1), 9.999)


def test_refill_rejects_non_numeric_now():
    with pytest.raises(TypeError):
        refill(BucketState(1, 0), BucketConfig(4, 1), "1")


# --- wait_time ---------------------------------------------------------------


def test_wait_time_is_zero_when_affordable():
    assert wait_time(2, 2, BucketConfig(5, 1)) == 0.0


def test_wait_time_for_deficit():
    assert wait_time(0.5, 2, BucketConfig(5, 0.5)) == pytest.approx(3.0)


def test_wait_time_is_infinite_without_refill():
    assert wait_time(0, 1, BucketConfig(5, 0)) == math.inf


def test_wait_time_allows_cost_equal_to_capacity():
    assert wait_time(0, 5, BucketConfig(5, 1)) == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("cost", "error"),
    [(0, ValueError), (-1, ValueError), (6, ValueError), (False, TypeError)],
)
def test_wait_time_rejects_invalid_cost(cost, error):
    with pytest.raises(error):
        wait_time(1, cost, BucketConfig(5, 1))


# --- TokenBucketLimiter ------------------------------------------------------


def test_new_key_starts_full_and_burst_is_capped():
    limiter = make_limiter(capacity=3, refill_rate=1)
    results = [limiter.try_acquire("a", 0).allowed for _ in range(4)]
    assert results == [True, True, True, False]


def test_rejection_reports_wait_and_does_not_consume():
    limiter = make_limiter(capacity=2, refill_rate=0.5)
    limiter.try_acquire("a", 0, cost=2)
    decision = limiter.try_acquire("a", 1)
    assert decision == Decision("a", False, 0.5, 1.0)
    assert limiter.available("a", 1) == 0.5


def test_tokens_refill_over_time():
    limiter = make_limiter(capacity=3, refill_rate=1)
    limiter.try_acquire("a", 0, cost=3)
    assert limiter.try_acquire("a", 0.5).allowed is False
    decision = limiter.try_acquire("a", 1.5)
    assert decision.allowed is True
    assert decision.tokens_remaining == pytest.approx(0.5)


def test_keys_are_independent():
    limiter = make_limiter(capacity=1, refill_rate=0)
    assert limiter.try_acquire("a", 0).allowed
    assert not limiter.try_acquire("a", 1).allowed
    assert limiter.try_acquire("b", 1).allowed


def test_zero_refill_rate_reports_infinite_wait():
    limiter = make_limiter(capacity=1, refill_rate=0)
    limiter.try_acquire("a", 0)
    decision = limiter.try_acquire("a", 1000)
    assert decision.allowed is False
    assert decision.wait_seconds == math.inf


def test_overrides_apply_per_key():
    limiter = make_limiter(capacity=1, refill_rate=1, vip=BucketConfig(5, 10))
    assert limiter.config_for("vip") == BucketConfig(5, 10)
    assert limiter.config_for("other") == BucketConfig(1, 1)
    assert limiter.try_acquire("vip", 0, cost=5).allowed
    with pytest.raises(ValueError, match="capacity"):
        limiter.try_acquire("other", 0, cost=5)


def test_available_and_wait_time_do_not_mutate_state():
    limiter = make_limiter(capacity=2, refill_rate=1)
    assert limiter.available("a", 0) == 2.0
    assert limiter.wait_time("a", 0, cost=2) == 0.0
    assert limiter.snapshot() == ()
    limiter.try_acquire("a", 0, cost=2)
    assert limiter.wait_time("a", 0.5, cost=2) == pytest.approx(1.5)
    assert limiter.snapshot() == (("a", BucketState(0.0, 0.0)),)


def test_snapshot_is_sorted_by_key():
    limiter = make_limiter()
    for key in ("zeta", "alpha", "mid"):
        limiter.try_acquire(key, 0)
    assert [key for key, _ in limiter.snapshot()] == ["alpha", "mid", "zeta"]


def test_limiter_rejects_time_going_backwards():
    limiter = make_limiter()
    limiter.try_acquire("a", 5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.try_acquire("a", 4)


@pytest.mark.parametrize(
    ("key", "error"),
    [("", ValueError), ("   ", ValueError), (None, TypeError), (1, TypeError)],
)
def test_limiter_rejects_invalid_keys(key, error):
    with pytest.raises(error):
        make_limiter().try_acquire(key, 0)


@pytest.mark.parametrize(
    ("cost", "error"),
    [(0, ValueError), (-1, ValueError), (math.nan, ValueError), ("1", TypeError)],
)
def test_limiter_rejects_invalid_cost(cost, error):
    with pytest.raises(error):
        make_limiter().try_acquire("a", 0, cost=cost)


def test_limiter_rejects_invalid_config_and_overrides():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})
    with pytest.raises(TypeError):
        TokenBucketLimiter(BucketConfig(1, 1), {"a": (1, 1)})
    with pytest.raises(ValueError):
        TokenBucketLimiter(BucketConfig(1, 1), {"": BucketConfig(1, 1)})


# --- simulate ----------------------------------------------------------------


def test_simulate_empty_input():
    limiter = make_limiter()
    assert simulate(limiter, []) == []
    assert limiter.snapshot() == ()


def test_simulate_orders_by_time_with_stable_ties():
    limiter = make_limiter(capacity=1, refill_rate=1)
    decisions = simulate(
        limiter,
        [
            {"key": "a", "at": 2},
            {"key": "a", "at": 0},
            {"key": "b", "at": 0},
            {"key": "a", "at": 0},
        ],
    )
    assert [(d.key, d.allowed) for d in decisions] == [
        ("a", True),
        ("b", True),
        ("a", False),
        ("a", True),
    ]
    assert decisions[2].wait_seconds == pytest.approx(1.0)


def test_simulate_is_deterministic():
    requests = [{"key": k, "at": t * 0.25, "cost": 1.5} for t in range(20) for k in ("x", "y")]
    first = simulate(make_limiter(capacity=3, refill_rate=2), requests)
    second = simulate(make_limiter(capacity=3, refill_rate=2), requests)
    assert first == second


@pytest.mark.parametrize(
    ("record", "error", "match"),
    [
        ("a@0", TypeError, "request 1 must be a mapping"),
        ({"at": 0}, ValueError, "missing 'key'"),
        ({"key": "a"}, ValueError, "missing 'at'"),
        ({"key": "a", "at": 0, "extra": 1}, ValueError, "unknown fields"),
        ({"key": "", "at": 0}, ValueError, "request 1: key"),
        ({"key": "a", "at": "0"}, TypeError, "request 1: at"),
        ({"key": "a", "at": 0, "cost": None}, TypeError, "request 1: cost"),
        ({"key": "a", "at": 0, "cost": 0}, ValueError, "request 1: cost must be positive"),
        ({"key": "a", "at": 0, "cost": 99}, ValueError, "request 1: cost exceeds"),
    ],
)
def test_simulate_rejects_malformed_records_without_side_effects(record, error, match):
    limiter = make_limiter()
    with pytest.raises(error, match=match):
        simulate(limiter, [{"key": "a", "at": 0}, record])
    assert limiter.snapshot() == ()
