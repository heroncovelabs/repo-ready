import math

import pytest

from repo_ready.d30a_token_bucket_021 import (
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

CONFIG = BucketConfig(capacity=3, refill_rate=1.5)


# --- BucketConfig / BucketState / Request validation -------------------------


def test_config_normalises_to_float():
    config = BucketConfig(capacity=5, refill_rate=2)
    assert config.capacity == 5.0 and isinstance(config.capacity, float)
    assert config.refill_rate == 2.0 and isinstance(config.refill_rate, float)


@pytest.mark.parametrize("bad", [0, -1, -0.5, math.inf, -math.inf, math.nan, 10**400])
def test_config_rejects_out_of_range_capacity(bad):
    with pytest.raises(ValueError):
        BucketConfig(capacity=bad, refill_rate=1)


@pytest.mark.parametrize("bad", [0, -2, math.inf, math.nan])
def test_config_rejects_out_of_range_refill_rate(bad):
    with pytest.raises(ValueError):
        BucketConfig(capacity=1, refill_rate=bad)


@pytest.mark.parametrize("bad", [True, False, "3", None, [3]])
def test_config_rejects_non_numbers(bad):
    with pytest.raises(TypeError):
        BucketConfig(capacity=bad, refill_rate=1)
    with pytest.raises(TypeError):
        BucketConfig(capacity=1, refill_rate=bad)


def test_state_rejects_negative_and_non_finite():
    with pytest.raises(ValueError):
        BucketState(tokens=-0.1, updated_at=0)
    with pytest.raises(ValueError):
        BucketState(tokens=1, updated_at=math.nan)
    with pytest.raises(TypeError):
        BucketState(tokens=True, updated_at=0)


def test_request_defaults_and_validation():
    assert Request("a", 0) == Request("a", 0.0, 1.0)
    with pytest.raises(ValueError):
        Request("a", 0, cost=0)
    with pytest.raises(ValueError):
        Request("a", -1)
    with pytest.raises(ValueError):
        Request("", 0)
    with pytest.raises(ValueError):
        Request(" a", 0)
    with pytest.raises(ValueError):
        Request("a\n", 0)
    with pytest.raises(TypeError):
        Request(1, 0)


# --- refill ------------------------------------------------------------------


def test_refill_adds_elapsed_tokens():
    state = refill(BucketState(tokens=0, updated_at=10), CONFIG, 11)
    assert state == BucketState(tokens=1.5, updated_at=11)


def test_refill_caps_at_burst_ceiling():
    state = refill(BucketState(tokens=2, updated_at=0), CONFIG, 100)
    assert state.tokens == 3.0


def test_refill_zero_elapsed_is_identity():
    state = BucketState(tokens=1, updated_at=4)
    assert refill(state, CONFIG, 4) == state


def test_refill_rejects_time_going_backwards():
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(tokens=1, updated_at=5), CONFIG, 4.999)


def test_refill_rejects_overfull_state_and_bad_now():
    with pytest.raises(ValueError, match="exceed capacity"):
        refill(BucketState(tokens=4, updated_at=0), CONFIG, 1)
    with pytest.raises(ValueError):
        refill(BucketState(tokens=1, updated_at=0), CONFIG, math.inf)
    with pytest.raises(TypeError):
        refill(BucketState(tokens=1, updated_at=0), CONFIG, "1")


# --- wait_time ---------------------------------------------------------------


def test_wait_time_zero_when_affordable():
    assert wait_time(3, 3, CONFIG) == 0.0
    assert wait_time(2, 1, CONFIG) == 0.0


def test_wait_time_for_deficit():
    assert wait_time(0, 3, CONFIG) == pytest.approx(2.0)
    assert wait_time(0.5, 2, CONFIG) == pytest.approx(1.0)


def test_wait_time_rejects_cost_above_burst_ceiling():
    with pytest.raises(ValueError, match="burst ceiling"):
        wait_time(3, 3.0001, CONFIG)


@pytest.mark.parametrize("cost", [0, -1, math.nan, math.inf])
def test_wait_time_rejects_bad_cost(cost):
    with pytest.raises(ValueError):
        wait_time(1, cost, CONFIG)


def test_wait_time_rejects_bad_tokens():
    with pytest.raises(ValueError):
        wait_time(-1, 1, CONFIG)
    with pytest.raises(ValueError):
        wait_time(3.5, 1, CONFIG)
    with pytest.raises(TypeError):
        wait_time(None, 1, CONFIG)


# --- TokenBucketLimiter ------------------------------------------------------


def test_limiter_requires_config():
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1, "refill_rate": 1})


def test_new_key_starts_full_and_is_not_stored_by_peek():
    limiter = TokenBucketLimiter(CONFIG)
    assert limiter.peek("a", 0) == 3.0
    assert limiter.estimate_wait("a", 0, cost=3) == 0.0
    assert limiter.snapshot() == []


def test_burst_then_refusal_then_refill():
    limiter = TokenBucketLimiter(CONFIG)
    results = [limiter.acquire("a", 0).allowed for _ in range(4)]
    assert results == [True, True, True, False]

    refused = limiter.acquire("a", 0)
    assert refused == Decision(
        key="a", at=0.0, cost=1.0, allowed=False, remaining=0.0, retry_after=pytest.approx(2 / 3)
    )
    assert limiter.estimate_wait("a", 0, cost=3) == pytest.approx(2.0)

    allowed = limiter.acquire("a", 2 / 3)
    assert allowed.allowed
    assert allowed.remaining == pytest.approx(0.0)
    assert allowed.retry_after == 0.0


def test_refused_request_does_not_consume_tokens():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=2)
    refused = limiter.acquire("a", 0, cost=2)
    assert not refused.allowed
    assert refused.remaining == 1.0
    assert limiter.peek("a", 0) == 1.0


def test_keys_are_independent():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 0, cost=3)
    assert limiter.peek("a", 0) == 0.0
    assert limiter.peek("b", 0) == 3.0
    assert limiter.acquire("b", 0, cost=3).allowed


def test_limiter_rejects_time_going_backwards_per_key():
    limiter = TokenBucketLimiter(CONFIG)
    limiter.acquire("a", 5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.acquire("a", 4)
    # Another key has its own timeline.
    assert limiter.acquire("b", 1).allowed


def test_limiter_rejects_invalid_arguments():
    limiter = TokenBucketLimiter(CONFIG)
    with pytest.raises(ValueError):
        limiter.acquire("a", 0, cost=0)
    with pytest.raises(ValueError):
        limiter.acquire("a", 0, cost=4)
    with pytest.raises(TypeError):
        limiter.acquire("a", 0, cost=True)
    with pytest.raises(ValueError):
        limiter.acquire("", 0)
    with pytest.raises(TypeError):
        limiter.acquire(None, 0)
    with pytest.raises(ValueError):
        limiter.acquire("a", -1)
    assert limiter.snapshot() == []


def test_snapshot_is_sorted_by_key():
    limiter = TokenBucketLimiter(CONFIG)
    for key in ["zeta", "alpha", "mid"]:
        limiter.acquire(key, 0)
    assert [key for key, _ in limiter.snapshot()] == ["alpha", "mid", "zeta"]
    assert all(state == BucketState(2, 0) for _, state in limiter.snapshot())


# --- parse_requests ----------------------------------------------------------


def test_parse_requests_happy_path_and_empty():
    assert parse_requests([]) == []
    assert parse_requests([{"key": "a", "at": 1}, {"key": "b", "at": 2, "cost": 2.5}]) == [
        Request("a", 1.0, 1.0),
        Request("b", 2.0, 2.5),
    ]


@pytest.mark.parametrize(
    "record, error, message",
    [
        ({"key": "a"}, ValueError, "missing fields"),
        ({"at": 1}, ValueError, "missing fields"),
        ({"key": "a", "at": 1, "extra": 0}, ValueError, "unknown fields"),
        ({"key": "a", "at": "1"}, TypeError, "record 0"),
        ({"key": "a", "at": 1, "cost": 0}, ValueError, "record 0"),
        ({"key": "a", "at": 1, "cost": None}, TypeError, "record 0"),
        ({"key": "", "at": 1}, ValueError, "record 0"),
        ({"key": 7, "at": 1}, TypeError, "record 0"),
        (["a", 1], TypeError, "must be a mapping"),
    ],
)
def test_parse_requests_rejects_malformed_records(record, error, message):
    with pytest.raises(error, match=message):
        parse_requests([record])


def test_parse_requests_reports_index_of_bad_record():
    with pytest.raises(ValueError, match="record 1"):
        parse_requests([{"key": "a", "at": 0}, {"key": "a", "at": -1}])


@pytest.mark.parametrize("bad", ["key", b"key", {"key": "a", "at": 0}])
def test_parse_requests_rejects_non_list_containers(bad):
    with pytest.raises(TypeError):
        parse_requests(bad)


# --- simulate ----------------------------------------------------------------


def test_simulate_empty():
    assert simulate(CONFIG, []) == []


def test_simulate_orders_by_time_then_input_order():
    config = BucketConfig(capacity=1, refill_rate=1)
    requests = [
        Request("a", 2),
        Request("b", 0),
        Request("a", 0),
        Request("a", 0),
    ]
    decisions = simulate(config, requests)
    assert [(d.key, d.at, d.allowed) for d in decisions] == [
        ("b", 0.0, True),
        ("a", 0.0, True),
        ("a", 0.0, False),
        ("a", 2.0, True),
    ]
    assert decisions[2].retry_after == 1.0


def test_simulate_is_deterministic():
    requests = parse_requests(
        [{"key": k, "at": t / 4, "cost": 1 + t % 2} for t in range(20) for k in ("x", "y")]
    )
    assert simulate(CONFIG, requests) == simulate(CONFIG, list(requests))


def test_simulate_rejects_non_request_items():
    with pytest.raises(TypeError, match="Request objects"):
        simulate(CONFIG, [Request("a", 0), {"key": "a", "at": 1}])
