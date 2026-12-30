import math

import pytest

from repo_ready.d30b_token_bucket_041 import (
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


@pytest.fixture
def config() -> BucketConfig:
    return BucketConfig(capacity=3, refill_rate=1.5)


# --- BucketConfig ---------------------------------------------------------


def test_config_coerces_to_float() -> None:
    cfg = BucketConfig(capacity=2, refill_rate=1)
    assert cfg.capacity == 2.0 and isinstance(cfg.capacity, float)
    assert cfg.refill_rate == 1.0 and isinstance(cfg.refill_rate, float)


@pytest.mark.parametrize(
    "value", [0, -1, -0.5, math.inf, -math.inf, math.nan, 10**400]
)
def test_config_rejects_bad_capacity(value: float) -> None:
    with pytest.raises(ValueError):
        BucketConfig(capacity=value, refill_rate=1)


@pytest.mark.parametrize("value", [0, -2, math.inf, math.nan])
def test_config_rejects_bad_refill_rate(value: float) -> None:
    with pytest.raises(ValueError):
        BucketConfig(capacity=1, refill_rate=value)


@pytest.mark.parametrize("value", [True, "1", None, [1]])
def test_config_rejects_non_numbers(value: object) -> None:
    with pytest.raises(TypeError):
        BucketConfig(capacity=value, refill_rate=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BucketConfig(capacity=1, refill_rate=value)  # type: ignore[arg-type]


def test_validate_cost_boundaries(config: BucketConfig) -> None:
    assert config.validate_cost(3) == 3.0
    assert config.validate_cost(0.001) == 0.001
    with pytest.raises(ValueError, match="exceeds"):
        config.validate_cost(3.0001)
    for bad in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError):
            config.validate_cost(bad)
    with pytest.raises(TypeError):
        config.validate_cost(False)


# --- BucketState / refill / wait_time --------------------------------------


@pytest.mark.parametrize(
    "tokens, updated_at", [(-1, 0), (0, -1), (math.nan, 0), (0, math.inf)]
)
def test_state_rejects_bad_values(tokens: float, updated_at: float) -> None:
    with pytest.raises(ValueError):
        BucketState(tokens=tokens, updated_at=updated_at)


def test_refill_adds_tokens_and_caps_at_capacity(config: BucketConfig) -> None:
    state = BucketState(tokens=0, updated_at=10)
    assert refill(state, config, 10) == BucketState(0, 10)
    assert refill(state, config, 11) == BucketState(1.5, 11)
    assert refill(state, config, 12) == BucketState(3, 12)
    assert refill(state, config, 1000) == BucketState(3, 1000)


def test_refill_rejects_time_going_backwards(config: BucketConfig) -> None:
    with pytest.raises(ValueError, match="earlier"):
        refill(BucketState(1, 5), config, 4.999)


@pytest.mark.parametrize("now", [-1, math.nan, math.inf])
def test_refill_rejects_bad_now(config: BucketConfig, now: float) -> None:
    with pytest.raises(ValueError):
        refill(BucketState(1, 0), config, now)


def test_wait_time_estimates(config: BucketConfig) -> None:
    empty = BucketState(tokens=0, updated_at=0)
    assert wait_time(empty, config, 0) == pytest.approx(1 / 1.5)
    assert wait_time(empty, config, 0, cost=3) == pytest.approx(2.0)
    assert wait_time(empty, config, 1, cost=3) == pytest.approx(1.0)
    assert wait_time(empty, config, 2, cost=3) == 0.0
    assert wait_time(BucketState(3, 0), config, 0, cost=3) == 0.0


def test_wait_time_rejects_unpayable_cost(config: BucketConfig) -> None:
    with pytest.raises(ValueError):
        wait_time(BucketState(0, 0), config, 0, cost=4)


# --- TokenBucketLimiter ----------------------------------------------------


def test_new_key_starts_full_and_allows_burst(config: BucketConfig) -> None:
    limiter = TokenBucketLimiter(config)
    assert limiter.peek("a", 0) == 3.0
    results = [limiter.try_acquire("a", 0) for _ in range(4)]
    assert [d.allowed for d in results] == [True, True, True, False]
    assert results[2] == Decision("a", True, 0.0, 0.0)
    assert results[3].tokens_remaining == 0.0
    assert results[3].retry_after == pytest.approx(1 / 1.5)


def test_refill_after_denial_allows_again(config: BucketConfig) -> None:
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("a", 0, cost=3)
    denied = limiter.try_acquire("a", 0.5, cost=1)
    assert not denied.allowed
    assert denied.tokens_remaining == pytest.approx(0.75)
    assert denied.retry_after == pytest.approx(0.25 / 1.5)
    assert limiter.try_acquire("a", 0.5 + denied.retry_after).allowed


def test_keys_are_independent(config: BucketConfig) -> None:
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("a", 0, cost=3)
    assert limiter.peek("a", 0) == 0.0
    assert limiter.peek("b", 0) == 3.0
    assert limiter.try_acquire("b", 0, cost=3).allowed


def test_peek_and_wait_time_do_not_mutate(config: BucketConfig) -> None:
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("a", 0, cost=2)
    assert limiter.wait_time("a", 0, cost=3) == pytest.approx(2 / 1.5)
    assert limiter.peek("a", 0.5) == pytest.approx(1.75)
    assert limiter.snapshot() == [("a", BucketState(1, 0))]
    assert limiter.wait_time("unseen", 0) == 0.0
    assert limiter.snapshot() == [("a", BucketState(1, 0))]


def test_overrides_apply_per_key(config: BucketConfig) -> None:
    vip = BucketConfig(capacity=10, refill_rate=5)
    limiter = TokenBucketLimiter(config, {"vip": vip})
    assert limiter.config_for("vip") is vip
    assert limiter.config_for("other") is config
    assert limiter.try_acquire("vip", 0, cost=10).allowed
    with pytest.raises(ValueError, match="exceeds"):
        limiter.try_acquire("other", 0, cost=10)


def test_snapshot_is_sorted_by_key(config: BucketConfig) -> None:
    limiter = TokenBucketLimiter(config)
    for key in ("zeta", "alpha", "Mid"):
        limiter.try_acquire(key, 0)
    assert [key for key, _ in limiter.snapshot()] == ["Mid", "alpha", "zeta"]
    assert TokenBucketLimiter(config).snapshot() == []


def test_limiter_rejects_time_going_backwards(config: BucketConfig) -> None:
    limiter = TokenBucketLimiter(config)
    limiter.try_acquire("a", 5)
    with pytest.raises(ValueError, match="earlier"):
        limiter.try_acquire("a", 4)


def test_invalid_cost_leaves_state_untouched(config: BucketConfig) -> None:
    limiter = TokenBucketLimiter(config)
    with pytest.raises(ValueError):
        limiter.try_acquire("a", 0, cost=0)
    assert limiter.snapshot() == []


@pytest.mark.parametrize(
    "key", ["", " ", "a b", "a\n", "\na", "ключ", "x" * 129, "a/b"]
)
def test_limiter_rejects_malformed_keys(config: BucketConfig, key: str) -> None:
    with pytest.raises(ValueError):
        TokenBucketLimiter(config).try_acquire(key, 0)


def test_limiter_accepts_boundary_key_length(config: BucketConfig) -> None:
    assert TokenBucketLimiter(config).try_acquire("x" * 128, 0).allowed


@pytest.mark.parametrize("key", [None, 1, b"a"])
def test_limiter_rejects_non_string_keys(config: BucketConfig, key: object) -> None:
    with pytest.raises(TypeError):
        TokenBucketLimiter(config).peek(key, 0)  # type: ignore[arg-type]


def test_limiter_rejects_bad_configs(config: BucketConfig) -> None:
    with pytest.raises(TypeError):
        TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TokenBucketLimiter(config, {"a": "fast"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        TokenBucketLimiter(config, {"bad key": config})


# --- parse_requests / simulate ---------------------------------------------


def test_parse_requests_happy_path() -> None:
    records = [{"key": "a", "at": 0}, {"key": "b", "at": 1.5, "cost": 2}]
    assert parse_requests(records) == [Request("a", 0.0, 1.0), Request("b", 1.5, 2.0)]


def test_parse_requests_empty() -> None:
    assert parse_requests([]) == []


@pytest.mark.parametrize(
    "record, error, message",
    [
        ("a", TypeError, "mapping"),
        ({"key": "a"}, ValueError, "missing"),
        ({"at": 0}, ValueError, "missing"),
        ({"key": "a", "at": 0, "extra": 1}, ValueError, "unknown"),
        ({"key": "", "at": 0}, ValueError, "key"),
        ({"key": 3, "at": 0}, TypeError, "key"),
        ({"key": "a", "at": -1}, ValueError, "at"),
        ({"key": "a", "at": "0"}, TypeError, "at"),
        ({"key": "a", "at": 0, "cost": 0}, ValueError, "cost"),
        ({"key": "a", "at": 0, "cost": math.nan}, ValueError, "cost"),
        ({"key": "a", "at": 0, "cost": None}, TypeError, "cost"),
    ],
)
def test_parse_requests_rejects_malformed(
    record: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message) as info:
        parse_requests([{"key": "ok", "at": 0}, record])  # type: ignore[list-item]
    assert "record 1" in str(info.value)


def test_simulate_orders_by_time_with_stable_ties(config: BucketConfig) -> None:
    requests = [
        Request("a", 1.0, 3),
        Request("b", 0.0, 3),
        Request("a", 0.0, 2),
        Request("a", 0.0, 1),
    ]
    decisions = simulate(config, requests)
    assert [(d.key, d.allowed) for d in decisions] == [
        ("b", True),
        ("a", True),
        ("a", True),
        ("a", False),
    ]
    assert decisions[3].retry_after == pytest.approx(1.0)


def test_simulate_is_deterministic(config: BucketConfig) -> None:
    requests = parse_requests(
        [{"key": k, "at": t / 4} for t in range(20) for k in ("x", "y")]
    )
    assert simulate(config, requests) == simulate(config, list(requests))


def test_simulate_empty_and_invalid(config: BucketConfig) -> None:
    assert simulate(config, []) == []
    with pytest.raises(TypeError):
        simulate(config, [{"key": "a", "at": 0}])  # type: ignore[list-item]
