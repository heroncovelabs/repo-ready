import math

import pytest

from repo_ready.d28f_token_bucket_181 import (
    BucketConfig,
    BucketState,
    Decision,
    Request,
    TokenBucketLimiter,
    parse_requests,
    refill,
    simulate,
    wait_time,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)


def test_config_coerces_to_float():
    config = BucketConfig(capacity=3, refill_rate=1)
    assert config.capacity == 3.0 and isinstance(config.capacity, float)
    assert config.refill_rate == 1.0 and isinstance(config.refill_rate, float)


@pytest.mark.parametrize(
    ("capacity", "rate", "error"),
    [
        (0, 1, ValueError),
        (-1, 1, ValueError),
        (1, 0, ValueError),
        (1, -0.5, ValueError),
        (math.inf, 1, ValueError),
        (1, math.nan, ValueError),
        (True, 1, TypeError),
        ("4", 1, TypeError),
        (1, None, TypeError),
    ],
)
def test_config_rejects_invalid_values(capacity, rate, error):
    with pytest.raises(error):
        BucketConfig(capacity=capacity, refill_rate=rate)


def test_state_rejects_negative_tokens_and_bad_time():
    with pytest.raises(ValueError):
        BucketState(tokens=-0.5, updated_at=0)
    with pytest.raises(TypeError):
        BucketState(tokens=1, updated_at="0")
    with pytest.raises(ValueError):
        BucketState(tokens=1, updated_at=math.inf)


def test_refill_adds_tokens_proportional_to_elapsed_time():
    state = refill(CONFIG, BucketState(tokens=0, updated_at=10), now=11.25)
    assert state == BucketState(tokens=2.5, updated_at=11.25)


def test_refill_caps_at_burst_ceiling():
    state = refill(CONFIG, BucketState(tokens=3, updated_at=0), now=100)
    assert state.tokens == CONFIG.capacity


def test_refill_with_zero_elapsed_is_identity():
    state = BucketState(tokens=1.5, updated_at=5)
    assert refill(CONFIG, state, now=5) == state


def test_refill_rejects_time_going_backwards():
    with pytest.raises(ValueError):
        refill(CONFIG, BucketState(tokens=1, updated_at=5), now=4.5)


def test_wait_time_zero_when_tokens_available():
    assert wait_time(CONFIG, BucketState(tokens=4, updated_at=0), now=0, cost=4) == 0.0


def test_wait_time_accounts_for_refill_since_last_update():
    state = BucketState(tokens=0, updated_at=0)
    assert wait_time(CONFIG, state, now=0, cost=3) == 1.5
    assert wait_time(CONFIG, state, now=0.5, cost=3) == 1.0
    assert wait_time(CONFIG, state, now=2, cost=3) == 0.0


def test_wait_time_rejects_cost_above_capacity_and_non_positive_cost():
    state = BucketState(tokens=0, updated_at=0)
    with pytest.raises(ValueError):
        wait_time(CONFIG, state, now=0, cost=4.5)
    with pytest.raises(ValueError):
        wait_time(CONFIG, state, now=0, cost=0)
    with pytest.raises(TypeError):
        wait_time(CONFIG, state, now=0, cost=False)


def test_limiter_new_key_starts_full_and_allows_burst():
    limiter = TokenBucketLimiter(CONFIG)
    decisions = [limiter.try_acquire("a", now=0) for _ in range(5)]
    assert [d.allowed for d in decisions] == [True, True, True, True, False]
    assert decisions[3].tokens_remaining == 0.0
    assert decisions[4] == Decision(
        key="a", at=0.0, cost=1.0, allowed=False, tokens_remaining=0.0, retry_after=0.5
    )


def test_limiter_denied_request_does_not_consume_tokens():
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.try_acquire("a", now=0, cost=3).allowed
    denied = limiter.try_acquire("a", now=0, cost=2)
    assert not denied.allowed and denied.retry_after == 0.5
    assert limiter.peek("a", now=0) == 1.0
    assert limiter.try_acquire("a", now=0.5, cost=2).allowed


def test_limiter_keys_are_independent_and_sorted():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("zeta", now=0, cost=4)
    limiter.try_acquire("alpha", now=0, cost=1)
    assert limiter.keys() == ["alpha", "zeta"]
    assert limiter.snapshot(now=1) == [("alpha", 4.0), ("zeta", 2.0)]


def test_limiter_overrides_apply_per_key():
    strict = BucketConfig(capacity=1, refill_rate=0.5)
    limiter = TokenBucketLimiter(CONFIG, overrides={"slow": strict})
    assert limiter.config_for("slow") is strict
    assert limiter.config_for("other") is CONFIG
    assert limiter.try_acquire("slow", now=0).allowed
    assert limiter.wait_time("slow", now=0) == 2.0
    with pytest.raises(ValueError):
        limiter.try_acquire("slow", now=0, cost=2)


def test_limiter_wait_time_for_unseen_key_is_zero():
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.wait_time("new", now=3, cost=4) == 0.0
    assert limiter.keys() == ["new"]


def test_limiter_snapshot_empty():
    assert TokenBucketLimiter(CONFIG).snapshot(now=0) == []


def test_limiter_rejects_time_going_backwards_across_keys():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.try_acquire("a", now=5)
    with pytest.raises(ValueError):
        limiter.try_acquire("b", now=4)


@pytest.mark.parametrize(
    ("key", "error"), [("", ValueError), ("   ", ValueError), (7, TypeError), (None, TypeError)]
)
def test_limiter_rejects_bad_keys(key, error):
    with pytest.raises(error):
        TokenBucketLimiter(CONFIG).try_acquire(key, now=0)


def test_limiter_rejects_bad_constructor_arguments():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG, overrides={"a": (1, 1)})
    with pytest.raises(TypeError):
        TokenBucketLimiter(CONFIG, overrides=[("a", CONFIG)])
    with pytest.raises(ValueError):
        TokenBucketLimiter(CONFIG, overrides={"": CONFIG})


def test_limiter_rejects_bad_cost_and_now():
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError):
        limiter.try_acquire("a", now=0, cost=-1)
    with pytest.raises(TypeError):
        limiter.try_acquire("a", now="0")
    with pytest.raises(ValueError):
        limiter.peek("a", now=math.nan)


def test_request_defaults_and_validation():
    assert Request("a", 1) == Request("a", 1.0, 1.0)
    with pytest.raises(ValueError):
        Request("a", 1, cost=0)


def test_parse_requests_empty():
    assert parse_requests([]) == []


def test_parse_requests_accepts_mappings_and_requests():
    parsed = parse_requests([{"key": "a", "at": 0}, Request("b", 1, 2)])
    assert parsed == [Request("a", 0.0, 1.0), Request("b", 1.0, 2.0)]


@pytest.mark.parametrize(
    ("record", "error", "fragment"),
    [
        (["a", 0], TypeError, "record 1 must be a mapping"),
        ({"key": "a"}, ValueError, "record 1 is missing at"),
        ({"at": 0}, ValueError, "record 1 is missing key"),
        ({"key": "a", "at": 0, "extra": 1}, ValueError, "unknown fields"),
        ({"key": "a", "at": "soon"}, TypeError, "record 1: at must be a number"),
        ({"key": "", "at": 0}, ValueError, "record 1: key must not be empty"),
        ({"key": "a", "at": 0, "cost": 0}, ValueError, "record 1: cost"),
    ],
)
def test_parse_requests_reports_malformed_record_index(record, error, fragment):
    with pytest.raises(error, match=fragment):
        parse_requests([{"key": "ok", "at": 0}, record])


def test_simulate_empty_input():
    assert simulate(CONFIG, []) == []


def test_simulate_orders_by_time_with_stable_ties():
    records = [
        {"key": "a", "at": 1, "cost": 4},
        {"key": "a", "at": 0, "cost": 3},
        {"key": "a", "at": 0, "cost": 2},
    ]
    decisions = simulate(CONFIG, records)
    assert [(d.at, d.cost, d.allowed) for d in decisions] == [
        (0.0, 3.0, True),
        (0.0, 2.0, False),
        (1.0, 4.0, False),
    ]
    assert decisions[1].retry_after == 0.5
    assert decisions[2].tokens_remaining == 3.0
    assert decisions[2].retry_after == 0.5


def test_simulate_is_deterministic_and_uses_overrides():
    records = [{"key": k, "at": t} for t in (0, 0, 1) for k in ("x", "y")]
    overrides = {"y": BucketConfig(capacity=1, refill_rate=1)}
    first = simulate(CONFIG, records, overrides)
    assert first == simulate(CONFIG, list(records), overrides)
    assert [(d.key, d.allowed) for d in first] == [
        ("x", True),
        ("y", True),
        ("x", True),
        ("y", False),
        ("x", True),
        ("y", True),
    ]


def test_simulate_rejects_cost_above_capacity():
    with pytest.raises(ValueError):
        simulate(CONFIG, [{"key": "a", "at": 0, "cost": 5}])
