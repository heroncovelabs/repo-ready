import pytest

from repo_ready.d28b_rate_window_053 import (
    FixedWindowConfig,
    FixedWindowState,
    RateDecision,
    RateWindowError,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    fixed_window_step,
    token_bucket_step,
)

BUCKET = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)
WINDOW = FixedWindowConfig(limit=2, window=10)


# --- token bucket -----------------------------------------------------------


def test_token_bucket_starts_full_and_drains():
    result = evaluate_token_bucket(BUCKET, [0, 0, 0, 0])
    assert [d.allowed for d in result.decisions] == [True, True, True, False]
    assert [d.remaining for d in result.decisions] == [2, 1, 0, 0]
    assert result.decisions[-1] == RateDecision(0, False, 0, 10)
    assert result.state == TokenBucketState(tokens=0, last_refill=0)


def test_token_bucket_refills_on_interval_boundaries():
    result = evaluate_token_bucket(BUCKET, [0, 0, 0, 9, 10, 15])
    assert [d.allowed for d in result.decisions] == [True, True, True, False, True, False]
    assert result.decisions[3].retry_after == 1
    assert result.decisions[5].retry_after == 5
    assert result.state == TokenBucketState(tokens=0, last_refill=10)


def test_token_bucket_refill_is_capped_at_capacity():
    state = TokenBucketState(tokens=0, last_refill=0)
    decision, new_state = token_bucket_step(BUCKET, state, 1000)
    assert decision == RateDecision(1000, True, 2, 0)
    assert new_state == TokenBucketState(tokens=2, last_refill=1000)


def test_token_bucket_multi_token_cost_and_retry_after():
    config = TokenBucketConfig(capacity=5, refill_tokens=2, refill_interval=4)
    state = TokenBucketState(tokens=0, last_refill=0)
    decision, state = token_bucket_step(config, state, 3, cost=5)
    assert decision == RateDecision(3, False, 0, 9)  # 3 intervals -> t=12
    decision, state = token_bucket_step(config, state, 12, cost=5)
    assert decision == RateDecision(12, True, 0, 0)
    assert state == TokenBucketState(tokens=0, last_refill=12)


def test_token_bucket_cost_equal_to_capacity_is_allowed():
    decision, _ = token_bucket_step(BUCKET, None, 0, cost=3)
    assert decision.allowed and decision.remaining == 0


def test_token_bucket_empty_input_keeps_state():
    assert evaluate_token_bucket(BUCKET, []).decisions == ()
    assert evaluate_token_bucket(BUCKET, []).state is None
    state = TokenBucketState(tokens=1, last_refill=5)
    assert evaluate_token_bucket(BUCKET, (), state).state is state


def test_token_bucket_is_deterministic():
    timestamps = [0, 1, 2, 3, 11, 12, 25, 40, 40, 40]
    first = evaluate_token_bucket(BUCKET, timestamps)
    second = evaluate_token_bucket(BUCKET, iter(timestamps))
    assert first == second


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capacity": 0, "refill_tokens": 1, "refill_interval": 1},
        {"capacity": 1, "refill_tokens": 0, "refill_interval": 1},
        {"capacity": 1, "refill_tokens": 1, "refill_interval": 0},
        {"capacity": True, "refill_tokens": 1, "refill_interval": 1},
        {"capacity": 1.5, "refill_tokens": 1, "refill_interval": 1},
        {"capacity": "3", "refill_tokens": 1, "refill_interval": 1},
    ],
)
def test_token_bucket_config_rejects_invalid_values(kwargs):
    with pytest.raises(RateWindowError):
        TokenBucketConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [{"tokens": -1, "last_refill": 0}, {"tokens": 0, "last_refill": -1}])
def test_token_bucket_state_rejects_negative_values(kwargs):
    with pytest.raises(RateWindowError):
        TokenBucketState(**kwargs)


def test_token_bucket_step_rejects_malformed_inputs():
    state = TokenBucketState(tokens=1, last_refill=10)
    with pytest.raises(RateWindowError, match="earlier"):
        token_bucket_step(BUCKET, state, 9)
    with pytest.raises(RateWindowError, match="exceeds capacity"):
        token_bucket_step(BUCKET, state, 10, cost=4)
    with pytest.raises(RateWindowError, match="cost"):
        token_bucket_step(BUCKET, state, 10, cost=0)
    with pytest.raises(RateWindowError, match="exceed capacity"):
        token_bucket_step(BUCKET, TokenBucketState(tokens=4, last_refill=0), 0)
    with pytest.raises(RateWindowError, match="config"):
        token_bucket_step(WINDOW, None, 0)
    with pytest.raises(RateWindowError, match="state"):
        token_bucket_step(BUCKET, FixedWindowState(0, 0), 0)
    with pytest.raises(RateWindowError, match="timestamp"):
        token_bucket_step(BUCKET, None, -1)


def test_evaluate_token_bucket_rejects_bad_sequences():
    with pytest.raises(RateWindowError, match="earlier"):
        evaluate_token_bucket(BUCKET, [5, 4])
    with pytest.raises(RateWindowError, match="iterable"):
        evaluate_token_bucket(BUCKET, "012")
    with pytest.raises(RateWindowError, match="iterable"):
        evaluate_token_bucket(BUCKET, 5)
    with pytest.raises(RateWindowError, match="timestamp"):
        evaluate_token_bucket(BUCKET, [0, None])
    with pytest.raises(RateWindowError, match="cost"):
        evaluate_token_bucket(BUCKET, [], cost=0)
    with pytest.raises(RateWindowError, match="config"):
        evaluate_token_bucket(None, [])


# --- fixed window -----------------------------------------------------------


def test_fixed_window_allows_up_to_limit_then_denies():
    result = evaluate_fixed_window(WINDOW, [0, 3, 9])
    assert result.decisions == (
        RateDecision(0, True, 1, 0),
        RateDecision(3, True, 0, 0),
        RateDecision(9, False, 0, 1),
    )
    assert result.state == FixedWindowState(window_start=0, count=2)


def test_fixed_window_resets_at_window_boundary():
    result = evaluate_fixed_window(WINDOW, [0, 1, 2, 10, 11, 12, 35])
    assert [d.allowed for d in result.decisions] == [True, True, False, True, True, False, True]
    assert result.decisions[5].retry_after == 8
    assert result.state == FixedWindowState(window_start=30, count=1)


def test_fixed_window_multi_unit_cost():
    config = FixedWindowConfig(limit=5, window=100)
    decision, state = fixed_window_step(config, None, 150, cost=3)
    assert decision == RateDecision(150, True, 2, 0)
    decision, state = fixed_window_step(config, state, 160, cost=3)
    assert decision == RateDecision(160, False, 2, 40)
    decision, state = fixed_window_step(config, state, 199, cost=2)
    assert decision == RateDecision(199, True, 0, 0)
    assert state == FixedWindowState(window_start=100, count=5)


def test_fixed_window_cost_equal_to_limit_is_allowed():
    decision, _ = fixed_window_step(WINDOW, None, 0, cost=2)
    assert decision.allowed and decision.remaining == 0


def test_fixed_window_continues_from_existing_state():
    state = FixedWindowState(window_start=20, count=2)
    result = evaluate_fixed_window(WINDOW, [25, 30], state)
    assert [d.allowed for d in result.decisions] == [False, True]


def test_fixed_window_empty_input_keeps_state():
    assert evaluate_fixed_window(WINDOW, []).decisions == ()
    assert evaluate_fixed_window(WINDOW, []).state is None
    state = FixedWindowState(window_start=10, count=1)
    assert evaluate_fixed_window(WINDOW, [], state).state is state


def test_fixed_window_is_deterministic():
    timestamps = [0, 0, 0, 9, 10, 19, 20, 20, 21]
    assert evaluate_fixed_window(WINDOW, timestamps) == evaluate_fixed_window(
        WINDOW, tuple(timestamps)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": 0, "window": 1},
        {"limit": 1, "window": 0},
        {"limit": False, "window": 1},
        {"limit": 1, "window": 2.0},
    ],
)
def test_fixed_window_config_rejects_invalid_values(kwargs):
    with pytest.raises(RateWindowError):
        FixedWindowConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [{"window_start": -10, "count": 0}, {"window_start": 0, "count": -1}])
def test_fixed_window_state_rejects_negative_values(kwargs):
    with pytest.raises(RateWindowError):
        FixedWindowState(**kwargs)


def test_fixed_window_step_rejects_malformed_inputs():
    state = FixedWindowState(window_start=10, count=0)
    with pytest.raises(RateWindowError, match="earlier"):
        fixed_window_step(WINDOW, state, 9)
    with pytest.raises(RateWindowError, match="exceeds limit"):
        fixed_window_step(WINDOW, state, 10, cost=3)
    with pytest.raises(RateWindowError, match="aligned"):
        fixed_window_step(WINDOW, FixedWindowState(window_start=5, count=0), 10)
    with pytest.raises(RateWindowError, match="exceeds limit"):
        fixed_window_step(WINDOW, FixedWindowState(window_start=0, count=3), 0)
    with pytest.raises(RateWindowError, match="config"):
        fixed_window_step(BUCKET, None, 0)
    with pytest.raises(RateWindowError, match="state"):
        fixed_window_step(WINDOW, TokenBucketState(0, 0), 0)
    with pytest.raises(RateWindowError, match="timestamp"):
        fixed_window_step(WINDOW, None, -1)
    with pytest.raises(RateWindowError, match="cost"):
        fixed_window_step(WINDOW, None, 0, cost=True)


def test_evaluate_fixed_window_rejects_bad_sequences():
    with pytest.raises(RateWindowError, match="earlier"):
        evaluate_fixed_window(WINDOW, [11, 10])
    with pytest.raises(RateWindowError, match="iterable"):
        evaluate_fixed_window(WINDOW, b"\x00")
    with pytest.raises(RateWindowError, match="timestamp"):
        evaluate_fixed_window(WINDOW, [0, "1"])
    with pytest.raises(RateWindowError, match="config"):
        evaluate_fixed_window(None, [])
