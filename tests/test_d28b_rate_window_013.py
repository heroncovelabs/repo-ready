import dataclasses

import pytest

from repo_ready.d28b_rate_window_013 import (
    FixedWindowConfig,
    FixedWindowDecision,
    FixedWindowState,
    TokenBucketConfig,
    TokenBucketDecision,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    replay_fixed_window,
    replay_token_bucket,
)

BUCKET = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)
WINDOW = FixedWindowConfig(limit=2, window=10)


# --- token bucket -----------------------------------------------------------


def test_fresh_bucket_starts_full_and_consumes_cost():
    decision = evaluate_token_bucket(BUCKET, None, now=5)
    assert decision == TokenBucketDecision(True, 2, 0, TokenBucketState(2, 5))


def test_bucket_denies_when_empty_and_reports_retry_after():
    state = TokenBucketState(tokens=0, last_refill=100)
    decision = evaluate_token_bucket(BUCKET, state, now=104)
    assert not decision.allowed
    assert decision.remaining == 0
    assert decision.retry_after == 6
    assert decision.state == state


def test_bucket_refills_whole_steps_and_keeps_partial_progress():
    state = TokenBucketState(tokens=0, last_refill=100)
    decision = evaluate_token_bucket(BUCKET, state, now=125)
    assert decision.allowed
    assert decision.remaining == 1
    assert decision.state == TokenBucketState(1, 120)


def test_bucket_refill_exactly_on_interval_boundary():
    state = TokenBucketState(tokens=0, last_refill=100)
    assert not evaluate_token_bucket(BUCKET, state, now=109).allowed
    assert evaluate_token_bucket(BUCKET, state, now=110).allowed


def test_bucket_refill_caps_at_capacity_and_resets_clock():
    state = TokenBucketState(tokens=1, last_refill=0)
    decision = evaluate_token_bucket(BUCKET, state, now=1000)
    assert decision.state == TokenBucketState(2, 1000)


def test_bucket_multi_token_cost_and_retry_after():
    config = TokenBucketConfig(capacity=10, refill_tokens=2, refill_interval=5)
    state = TokenBucketState(tokens=1, last_refill=0)
    decision = evaluate_token_bucket(config, state, now=3, cost=6)
    # Needs 5 more tokens -> 3 refill steps of 2 -> ready at tick 15.
    assert not decision.allowed
    assert decision.retry_after == 12
    assert evaluate_token_bucket(config, decision.state, now=15, cost=6).allowed


def test_bucket_cost_equal_to_capacity_is_allowed():
    decision = evaluate_token_bucket(BUCKET, None, now=0, cost=3)
    assert decision.allowed
    assert decision.remaining == 0


def test_bucket_at_time_zero_with_same_timestamp():
    state = TokenBucketState(tokens=0, last_refill=0)
    decision = evaluate_token_bucket(BUCKET, state, now=0)
    assert not decision.allowed
    assert decision.retry_after == 10


def test_replay_token_bucket_sequence():
    decisions = replay_token_bucket(BUCKET, [0, 0, 0, 0, 10, 10])
    assert [d.allowed for d in decisions] == [True, True, True, False, True, False]
    assert [d.remaining for d in decisions] == [2, 1, 0, 0, 0, 0]
    assert decisions[3].retry_after == 10


def test_replay_token_bucket_empty_and_generator_inputs():
    assert replay_token_bucket(BUCKET, []) == ()
    assert replay_token_bucket(BUCKET, (t for t in [1, 2])) == replay_token_bucket(BUCKET, [1, 2])


def test_replay_token_bucket_is_deterministic():
    stamps = [0, 1, 2, 3, 15, 15, 40, 41]
    assert replay_token_bucket(BUCKET, stamps) == replay_token_bucket(BUCKET, stamps)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"capacity": 0, "refill_tokens": 1, "refill_interval": 1}, ValueError),
        ({"capacity": 1, "refill_tokens": 0, "refill_interval": 1}, ValueError),
        ({"capacity": 1, "refill_tokens": 1, "refill_interval": 0}, ValueError),
        ({"capacity": -1, "refill_tokens": 1, "refill_interval": 1}, ValueError),
        ({"capacity": 1.5, "refill_tokens": 1, "refill_interval": 1}, TypeError),
        ({"capacity": True, "refill_tokens": 1, "refill_interval": 1}, TypeError),
        ({"capacity": "3", "refill_tokens": 1, "refill_interval": 1}, TypeError),
    ],
)
def test_bucket_config_validation(kwargs, error):
    with pytest.raises(error):
        TokenBucketConfig(**kwargs)


@pytest.mark.parametrize(
    "tokens, last_refill, error",
    [(-1, 0, ValueError), (0, -1, ValueError), (None, 0, TypeError), (0, 1.0, TypeError)],
)
def test_bucket_state_validation(tokens, last_refill, error):
    with pytest.raises(error):
        TokenBucketState(tokens, last_refill)


def test_bucket_rejects_malformed_evaluation_inputs():
    state = TokenBucketState(tokens=1, last_refill=50)
    with pytest.raises(ValueError, match="before last refill"):
        evaluate_token_bucket(BUCKET, state, now=49)
    with pytest.raises(ValueError, match="exceed capacity"):
        evaluate_token_bucket(BUCKET, TokenBucketState(4, 0), now=0)
    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        evaluate_token_bucket(BUCKET, None, now=0, cost=4)
    with pytest.raises(ValueError):
        evaluate_token_bucket(BUCKET, None, now=0, cost=0)
    with pytest.raises(ValueError):
        evaluate_token_bucket(BUCKET, None, now=-1)
    with pytest.raises(TypeError):
        evaluate_token_bucket(BUCKET, None, now="1")
    with pytest.raises(TypeError):
        evaluate_token_bucket(WINDOW, None, now=0)
    with pytest.raises(TypeError):
        evaluate_token_bucket(BUCKET, FixedWindowState(0, 0), now=0)


def test_replay_token_bucket_rejects_bad_timestamps():
    with pytest.raises(ValueError, match="non-decreasing"):
        replay_token_bucket(BUCKET, [5, 4])
    with pytest.raises(TypeError):
        replay_token_bucket(BUCKET, [1, None])
    with pytest.raises(TypeError):
        replay_token_bucket(BUCKET, "123")
    with pytest.raises(TypeError):
        replay_token_bucket(None, [1])


# --- fixed window -----------------------------------------------------------


def test_fresh_window_admits_and_aligns_start():
    decision = evaluate_fixed_window(WINDOW, None, now=17)
    assert decision == FixedWindowDecision(True, 1, 0, FixedWindowState(10, 1))


def test_window_denies_at_limit_with_retry_after():
    state = FixedWindowState(window_start=10, count=2)
    decision = evaluate_fixed_window(WINDOW, state, now=13)
    assert decision == FixedWindowDecision(False, 0, 7, state)


def test_window_resets_on_next_window_boundary():
    state = FixedWindowState(window_start=10, count=2)
    assert not evaluate_fixed_window(WINDOW, state, now=19).allowed
    decision = evaluate_fixed_window(WINDOW, state, now=20)
    assert decision == FixedWindowDecision(True, 1, 0, FixedWindowState(20, 1))


def test_window_skipping_several_windows_resets_count():
    state = FixedWindowState(window_start=0, count=2)
    decision = evaluate_fixed_window(WINDOW, state, now=95)
    assert decision.state == FixedWindowState(90, 1)


def test_window_multi_unit_cost():
    config = FixedWindowConfig(limit=5, window=60)
    first = evaluate_fixed_window(config, None, now=0, cost=5)
    assert first.allowed and first.remaining == 0
    second = evaluate_fixed_window(config, FixedWindowState(0, 3), now=1, cost=3)
    assert not second.allowed
    assert second.remaining == 2
    assert second.retry_after == 59


def test_window_of_one_tick():
    config = FixedWindowConfig(limit=1, window=1)
    decisions = replay_fixed_window(config, [0, 0, 1, 1, 2])
    assert [d.allowed for d in decisions] == [True, False, True, False, True]
    assert decisions[1].retry_after == 1


def test_replay_fixed_window_sequence():
    decisions = replay_fixed_window(WINDOW, [0, 3, 9, 10, 10, 10, 25])
    assert [d.allowed for d in decisions] == [True, True, False, True, True, False, True]
    assert [d.state.window_start for d in decisions] == [0, 0, 0, 10, 10, 10, 20]
    assert decisions[2].retry_after == 1


def test_replay_fixed_window_empty_input():
    assert replay_fixed_window(WINDOW, []) == ()
    assert replay_fixed_window(WINDOW, iter(())) == ()


@pytest.mark.parametrize(
    "limit, window, error",
    [
        (0, 1, ValueError),
        (1, 0, ValueError),
        (1, -5, ValueError),
        (False, 1, TypeError),
        (1, 2.0, TypeError),
    ],
)
def test_window_config_validation(limit, window, error):
    with pytest.raises(error):
        FixedWindowConfig(limit, window)


def test_window_rejects_malformed_evaluation_inputs():
    with pytest.raises(ValueError, match="not aligned"):
        evaluate_fixed_window(WINDOW, FixedWindowState(5, 0), now=10)
    with pytest.raises(ValueError, match="exceeds limit"):
        evaluate_fixed_window(WINDOW, FixedWindowState(0, 3), now=0)
    with pytest.raises(ValueError, match="before window start"):
        evaluate_fixed_window(WINDOW, FixedWindowState(20, 0), now=19)
    with pytest.raises(ValueError, match="exceeds window limit"):
        evaluate_fixed_window(WINDOW, None, now=0, cost=3)
    with pytest.raises(ValueError):
        evaluate_fixed_window(WINDOW, None, now=0, cost=-1)
    with pytest.raises(ValueError):
        FixedWindowState(-10, 0)
    with pytest.raises(TypeError):
        evaluate_fixed_window(WINDOW, None, now=1.5)
    with pytest.raises(TypeError):
        evaluate_fixed_window(BUCKET, None, now=0)
    with pytest.raises(TypeError):
        evaluate_fixed_window(WINDOW, TokenBucketState(0, 0), now=0)


def test_replay_fixed_window_rejects_bad_timestamps():
    with pytest.raises(ValueError, match="non-decreasing"):
        replay_fixed_window(WINDOW, [0, 10, 9])
    with pytest.raises(ValueError):
        replay_fixed_window(WINDOW, [-1])
    with pytest.raises(TypeError):
        replay_fixed_window(WINDOW, b"\x00")
    with pytest.raises(TypeError):
        replay_fixed_window(WINDOW, [True])


def test_dataclasses_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        BUCKET.capacity = 9
    with pytest.raises(dataclasses.FrozenInstanceError):
        FixedWindowState(0, 0).count = 1
