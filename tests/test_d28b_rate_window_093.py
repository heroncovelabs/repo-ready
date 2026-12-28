import math

import pytest

from repo_ready.d28b_rate_window_093 import (
    FixedWindowConfig,
    RateRequest,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
)


def _requests(*timestamps, cost=1):
    return [RateRequest(t, cost) for t in timestamps]


# --- token bucket -----------------------------------------------------------


def test_token_bucket_admits_until_empty_then_denies():
    report = evaluate_token_bucket(TokenBucketConfig(2, 1.0), _requests(0, 0, 0))
    assert [d.allowed for d in report.decisions] == [True, True, False]
    assert [d.remaining for d in report.decisions] == [1.0, 0.0, 0.0]
    assert (report.allowed, report.denied) == (2, 1)
    assert report.final_state == TokenBucketState(0.0, 0.0)


def test_token_bucket_refills_over_time_and_caps_at_capacity():
    config = TokenBucketConfig(capacity=3, refill_rate=0.5)
    report = evaluate_token_bucket(config, _requests(0, 0, 0, 2, 100))
    assert [d.allowed for d in report.decisions] == [True, True, True, True, True]
    # After 2s, 1 token refilled and consumed; after 98s more, capped at 3.
    assert report.decisions[3].remaining == 0.0
    assert report.decisions[4].remaining == 2.0


def test_token_bucket_exact_boundary_cost_equals_tokens():
    report = evaluate_token_bucket(TokenBucketConfig(4, 0.0), [RateRequest(1, 4)])
    assert report.decisions[0].allowed is True
    assert report.decisions[0].remaining == 0.0


def test_token_bucket_cost_above_capacity_is_denied_without_consuming():
    report = evaluate_token_bucket(
        TokenBucketConfig(2, 1.0), [RateRequest(0, 3), RateRequest(0, 2)]
    )
    assert [d.allowed for d in report.decisions] == [False, True]
    assert report.decisions[0].remaining == 2.0


def test_token_bucket_zero_refill_never_recovers():
    report = evaluate_token_bucket(TokenBucketConfig(1, 0), _requests(0, 10, 1000))
    assert [d.allowed for d in report.decisions] == [True, False, False]


def test_token_bucket_empty_requests():
    report = evaluate_token_bucket(TokenBucketConfig(5, 1.0), [])
    assert report.decisions == ()
    assert (report.allowed, report.denied) == (0, 0)
    assert report.final_state == TokenBucketState(5.0, 0.0)


def test_token_bucket_empty_requests_keeps_initial_state():
    state = TokenBucketState(1.5, 7.0)
    report = evaluate_token_bucket(TokenBucketConfig(5, 1.0), (), initial_state=state)
    assert report.final_state == state


def test_token_bucket_initial_state_is_used_and_refilled():
    config = TokenBucketConfig(5, 2.0)
    state = TokenBucketState(tokens=0.0, updated_at=10.0)
    report = evaluate_token_bucket(config, _requests(10, 10.5, 11), initial_state=state)
    assert [d.allowed for d in report.decisions] == [False, True, True]
    assert report.final_state == TokenBucketState(0.0, 11.0)


def test_token_bucket_orders_by_timestamp_and_keeps_input_order_on_ties():
    requests = [RateRequest(5, 1), RateRequest(0, 1), RateRequest(0, 1)]
    report = evaluate_token_bucket(TokenBucketConfig(1, 0.0), requests)
    assert [d.index for d in report.decisions] == [1, 2, 0]
    assert [d.allowed for d in report.decisions] == [True, False, False]


def test_token_bucket_is_deterministic():
    config = TokenBucketConfig(3, 0.25)
    requests = _requests(4, 1, 1, 3, 2, 8, 0.5)
    assert evaluate_token_bucket(config, requests) == evaluate_token_bucket(
        config, requests
    )


def test_token_bucket_rejects_request_before_initial_state():
    with pytest.raises(ValueError):
        evaluate_token_bucket(
            TokenBucketConfig(1, 1.0),
            _requests(1),
            initial_state=TokenBucketState(1.0, 2.0),
        )


def test_token_bucket_rejects_initial_tokens_above_capacity():
    with pytest.raises(ValueError):
        evaluate_token_bucket(
            TokenBucketConfig(1, 1.0), [], initial_state=TokenBucketState(2.0, 0.0)
        )


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"capacity": 0, "refill_rate": 1.0}, ValueError),
        ({"capacity": -1, "refill_rate": 1.0}, ValueError),
        ({"capacity": 1.5, "refill_rate": 1.0}, TypeError),
        ({"capacity": True, "refill_rate": 1.0}, TypeError),
        ({"capacity": "2", "refill_rate": 1.0}, TypeError),
        ({"capacity": 1, "refill_rate": -0.1}, ValueError),
        ({"capacity": 1, "refill_rate": math.nan}, ValueError),
        ({"capacity": 1, "refill_rate": math.inf}, ValueError),
        ({"capacity": 1, "refill_rate": False}, TypeError),
        ({"capacity": 1, "refill_rate": None}, TypeError),
    ],
)
def test_token_bucket_config_validation(kwargs, error):
    with pytest.raises(error):
        TokenBucketConfig(**kwargs)


@pytest.mark.parametrize(
    ("tokens", "updated_at", "error"),
    [
        (-1.0, 0.0, ValueError),
        (math.nan, 0.0, ValueError),
        (1.0, -1.0, ValueError),
        (1.0, math.inf, ValueError),
        ("1", 0.0, TypeError),
        (1.0, None, TypeError),
    ],
)
def test_token_bucket_state_validation(tokens, updated_at, error):
    with pytest.raises(error):
        TokenBucketState(tokens, updated_at)


def test_token_bucket_rejects_wrong_argument_types():
    config = TokenBucketConfig(1, 1.0)
    with pytest.raises(TypeError):
        evaluate_token_bucket(FixedWindowConfig(1, 1.0), [])
    with pytest.raises(TypeError):
        evaluate_token_bucket(config, [0, 1])
    with pytest.raises(TypeError):
        evaluate_token_bucket(config, None)
    with pytest.raises(TypeError):
        evaluate_token_bucket(config, [], initial_state=(1.0, 0.0))


# --- requests ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("timestamp", "cost", "error"),
    [
        (-0.5, 1, ValueError),
        (math.nan, 1, ValueError),
        (math.inf, 1, ValueError),
        ("0", 1, TypeError),
        (True, 1, TypeError),
        (0, 0, ValueError),
        (0, -2, ValueError),
        (0, 1.0, TypeError),
        (0, True, TypeError),
    ],
)
def test_rate_request_validation(timestamp, cost, error):
    with pytest.raises(error):
        RateRequest(timestamp, cost)


def test_rate_request_defaults_to_unit_cost():
    assert RateRequest(0).cost == 1


# --- fixed window -----------------------------------------------------------


def test_fixed_window_limits_per_window_and_resets():
    report = evaluate_fixed_window(FixedWindowConfig(2, 10), _requests(0, 1, 2, 10, 19.5))
    assert [d.allowed for d in report.decisions] == [True, True, False, True, True]
    assert [d.window_start for d in report.decisions] == [0.0, 0.0, 0.0, 10.0, 10.0]
    assert [d.remaining for d in report.decisions] == [1, 0, 0, 1, 0]
    assert (report.allowed, report.denied) == (4, 1)


def test_fixed_window_boundary_timestamp_starts_new_window():
    report = evaluate_fixed_window(FixedWindowConfig(1, 5.0), _requests(4.999, 5.0))
    assert [d.allowed for d in report.decisions] == [True, True]
    assert [d.window_start for d in report.decisions] == [0.0, 5.0]


def test_fixed_window_cost_fills_budget_exactly():
    report = evaluate_fixed_window(
        FixedWindowConfig(5, 1.0), [RateRequest(0, 3), RateRequest(0, 2), RateRequest(0, 1)]
    )
    assert [d.allowed for d in report.decisions] == [True, True, False]
    assert report.decisions[-1].remaining == 0


def test_fixed_window_oversized_cost_does_not_block_smaller_requests():
    report = evaluate_fixed_window(
        FixedWindowConfig(2, 1.0), [RateRequest(0, 3), RateRequest(0, 2)]
    )
    assert [d.allowed for d in report.decisions] == [False, True]
    assert report.decisions[0].remaining == 2


def test_fixed_window_skipped_windows_reset_budget():
    report = evaluate_fixed_window(FixedWindowConfig(1, 1.0), _requests(0, 0, 50, 50))
    assert [d.allowed for d in report.decisions] == [True, False, True, False]


def test_fixed_window_empty_requests():
    report = evaluate_fixed_window(FixedWindowConfig(1, 1.0), [])
    assert report.decisions == ()
    assert (report.allowed, report.denied) == (0, 0)


def test_fixed_window_orders_unsorted_input_deterministically():
    requests = [RateRequest(12), RateRequest(3), RateRequest(1), RateRequest(3)]
    report = evaluate_fixed_window(FixedWindowConfig(2, 10), requests)
    assert [d.index for d in report.decisions] == [2, 1, 3, 0]
    assert [d.allowed for d in report.decisions] == [True, True, False, True]
    assert report == evaluate_fixed_window(FixedWindowConfig(2, 10), tuple(requests))


@pytest.mark.parametrize(
    ("limit", "window_s", "error"),
    [
        (0, 1.0, ValueError),
        (-3, 1.0, ValueError),
        (1.0, 1.0, TypeError),
        (False, 1.0, TypeError),
        (1, 0, ValueError),
        (1, -1.0, ValueError),
        (1, math.nan, ValueError),
        (1, math.inf, ValueError),
        (1, "1", TypeError),
        (1, True, TypeError),
    ],
)
def test_fixed_window_config_validation(limit, window_s, error):
    with pytest.raises(error):
        FixedWindowConfig(limit, window_s)


def test_fixed_window_rejects_wrong_argument_types():
    config = FixedWindowConfig(1, 1.0)
    with pytest.raises(TypeError):
        evaluate_fixed_window(TokenBucketConfig(1, 1.0), [])
    with pytest.raises(TypeError):
        evaluate_fixed_window(config, "abc")
    with pytest.raises(TypeError):
        evaluate_fixed_window(config, {RateRequest(0)})
    with pytest.raises(TypeError):
        evaluate_fixed_window(config, [RateRequest(0), {"timestamp": 1}])
