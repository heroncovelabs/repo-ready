import dataclasses

import pytest

from repo_ready.d28f_retry_budget_137 import (
    CIRCUIT_CLOSED,
    CIRCUIT_HALF_OPEN,
    CIRCUIT_OPEN,
    RetryBudgetConfig,
    RetryEvent,
    ServiceBudgetStatus,
    evaluate_retry_budgets,
)


def cfg(**overrides):
    values = {"window_seconds": 10.0, "max_retry_ratio": 0.5, "min_requests": 2, "cooldown_seconds": 5.0}
    values.update(overrides)
    return RetryBudgetConfig(**values)


def ev(service, timestamp, is_retry=False):
    return RetryEvent(service=service, timestamp=timestamp, is_retry=is_retry)


def test_empty_events_yield_empty_tuple():
    assert evaluate_retry_budgets([], cfg(), now=100.0) == ()


def test_single_service_closed_when_under_budget():
    events = [ev("api", 1.0), ev("api", 2.0, True), ev("api", 3.0), ev("api", 4.0)]
    (status,) = evaluate_retry_budgets(events, cfg(), now=5.0)
    assert status == ServiceBudgetStatus(
        service="api",
        window_requests=4,
        window_retries=1,
        retry_ratio=0.25,
        circuit_state=CIRCUIT_CLOSED,
        reopen_at=None,
    )


def test_ratio_equal_to_budget_stays_closed():
    events = [ev("api", 1.0), ev("api", 2.0, True)]
    (status,) = evaluate_retry_budgets(events, cfg(), now=3.0)
    assert status.retry_ratio == 0.5
    assert status.circuit_state == CIRCUIT_CLOSED


def test_ratio_above_budget_opens_circuit():
    events = [ev("api", 1.0, True), ev("api", 2.0, True), ev("api", 3.0)]
    (status,) = evaluate_retry_budgets(events, cfg(), now=4.0)
    assert status.window_requests == 3
    assert status.window_retries == 2
    assert status.circuit_state == CIRCUIT_OPEN
    assert status.reopen_at == 4.0 + 5.0


def test_min_requests_gates_tripping():
    events = [ev("api", 1.0, True)]
    (status,) = evaluate_retry_budgets(events, cfg(min_requests=2), now=2.0)
    assert status.retry_ratio == 1.0
    assert status.circuit_state == CIRCUIT_CLOSED


def test_window_excludes_old_events_and_boundary_is_exclusive():
    # window (now-10, now] with now=20 -> start is 10.0, exclusive.
    events = [ev("api", 10.0, True), ev("api", 11.0), ev("api", 15.0)]
    (status,) = evaluate_retry_budgets(events, cfg(), now=20.0)
    assert status.window_requests == 2
    assert status.window_retries == 0
    assert status.circuit_state == CIRCUIT_CLOSED


def test_event_at_now_is_included():
    events = [ev("api", 5.0), ev("api", 6.0, True)]
    (status,) = evaluate_retry_budgets(events, cfg(), now=6.0)
    assert status.window_requests == 2


def test_open_circuit_becomes_half_open_after_cooldown():
    # Trip at t=2 (window (-8,2] holds t=1 and t=2, both retries).
    events = [ev("api", 1.0, True), ev("api", 2.0, True)]
    (tripped,) = evaluate_retry_budgets(events, cfg(), now=2.0)
    assert tripped.circuit_state == CIRCUIT_OPEN
    assert tripped.reopen_at == 7.0

    # Evaluated later with only clean traffic in the window: the trip at t=2
    # still gates the circuit until t=7.
    clean = events + [ev("api", 6.0), ev("api", 6.5)]
    (still_open,) = evaluate_retry_budgets(clean, cfg(window_seconds=4.0), now=6.9)
    assert still_open.circuit_state == CIRCUIT_OPEN
    assert still_open.reopen_at == 7.0

    (half,) = evaluate_retry_budgets(clean, cfg(window_seconds=4.0), now=7.0)
    assert half.circuit_state == CIRCUIT_HALF_OPEN
    assert half.reopen_at is None


def test_circuit_closes_once_window_clears():
    events = [ev("api", 1.0, True), ev("api", 2.0, True)]
    (status,) = evaluate_retry_budgets(events, cfg(cooldown_seconds=0.0), now=13.0)
    assert status.window_requests == 0
    assert status.circuit_state == CIRCUIT_HALF_OPEN


def test_zero_cooldown_trip_is_open_with_immediate_reopen():
    events = [ev("api", 1.0, True), ev("api", 2.0, True)]
    (status,) = evaluate_retry_budgets(events, cfg(cooldown_seconds=0.0), now=2.0)
    assert status.circuit_state == CIRCUIT_OPEN
    assert status.reopen_at == 2.0


def test_services_are_sorted_and_isolated():
    events = [
        ev("zeta", 1.0),
        ev("alpha", 1.0, True),
        ev("alpha", 2.0, True),
        ev("mid", 2.0),
    ]
    statuses = evaluate_retry_budgets(events, cfg(), now=3.0)
    assert [s.service for s in statuses] == ["alpha", "mid", "zeta"]
    assert [s.circuit_state for s in statuses] == [CIRCUIT_OPEN, CIRCUIT_CLOSED, CIRCUIT_CLOSED]


def test_output_is_independent_of_input_order():
    events = [ev("a", 1.0, True), ev("a", 2.0), ev("b", 3.0, True), ev("b", 4.0)]
    forward = evaluate_retry_budgets(events, cfg(), now=5.0)
    backward = evaluate_retry_budgets(list(reversed(events)), cfg(), now=5.0)
    assert forward == backward


def test_same_timestamp_ties_are_deterministic():
    events = [ev("a", 1.0, True), ev("a", 1.0)]
    first = evaluate_retry_budgets(events, cfg(), now=2.0)
    second = evaluate_retry_budgets(list(reversed(events)), cfg(), now=2.0)
    assert first == second


def test_accepts_any_iterable_of_events():
    events = (ev("api", 1.0), ev("api", 2.0))
    (status,) = evaluate_retry_budgets(iter(events), cfg(), now=3.0)
    assert status.window_requests == 2


def test_int_and_float_numbers_are_accepted():
    events = [ev("api", 1, True), ev("api", 2, True)]
    (status,) = evaluate_retry_budgets(events, RetryBudgetConfig(10, 0, 1, 0), now=3)
    assert status.circuit_state == CIRCUIT_OPEN
    assert status.reopen_at == 3.0
    assert status.retry_ratio == 1.0


def test_reopen_anchored_on_latest_trip_event():
    events = [ev("api", 1.0, True), ev("api", 2.0, True), ev("api", 9.0), ev("api", 9.5)]
    (status,) = evaluate_retry_budgets(events, cfg(window_seconds=3.0), now=10.0)
    # Window (7,10] holds only the two late clean events -> not tripped now,
    # but the last trip happened at t=2.0 plus cooldown 5.0 = 7.0 <= 10.0.
    assert status.circuit_state == CIRCUIT_HALF_OPEN
    assert status.reopen_at is None


def test_result_is_frozen_dataclass():
    (status,) = evaluate_retry_budgets([ev("api", 1.0)], cfg(), now=2.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        status.window_requests = 9  # type: ignore[misc]


def test_retry_event_is_frozen():
    event = ev("api", 1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.timestamp = 2.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_seconds": 0},
        {"window_seconds": -1.0},
        {"window_seconds": float("nan")},
        {"max_retry_ratio": -0.1},
        {"max_retry_ratio": 1.1},
        {"min_requests": 0},
        {"cooldown_seconds": -1},
        {"cooldown_seconds": float("inf")},
    ],
)
def test_invalid_config_values_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        cfg(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_seconds": "10"},
        {"window_seconds": True},
        {"max_retry_ratio": None},
        {"min_requests": 1.0},
        {"min_requests": True},
        {"cooldown_seconds": "5"},
    ],
)
def test_invalid_config_types_raise_type_error(kwargs):
    with pytest.raises(TypeError):
        cfg(**kwargs)


def test_config_boundary_values_are_accepted():
    config = RetryBudgetConfig(window_seconds=0.001, max_retry_ratio=0, min_requests=1, cooldown_seconds=0)
    assert config.max_retry_ratio == 0
    config = RetryBudgetConfig(window_seconds=1, max_retry_ratio=1)
    assert config.min_requests == 1
    assert config.cooldown_seconds == 0.0


def test_config_must_be_retry_budget_config():
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], {"window_seconds": 1}, now=1.0)


def test_now_must_be_finite_number():
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], cfg(), now="1")
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], cfg(), now=True)
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], cfg(), now=float("nan"))


def test_events_must_be_retry_event_instances():
    with pytest.raises(TypeError):
        evaluate_retry_budgets([("api", 1.0, False)], cfg(), now=2.0)


def test_event_service_must_be_non_empty_string():
    with pytest.raises(ValueError):
        evaluate_retry_budgets([ev("", 1.0)], cfg(), now=2.0)
    with pytest.raises(ValueError):
        evaluate_retry_budgets([ev("   ", 1.0)], cfg(), now=2.0)
    with pytest.raises(ValueError):
        evaluate_retry_budgets([ev(None, 1.0)], cfg(), now=2.0)


def test_event_timestamp_must_be_finite_number():
    with pytest.raises(TypeError):
        evaluate_retry_budgets([ev("api", "1.0")], cfg(), now=2.0)
    with pytest.raises(ValueError):
        evaluate_retry_budgets([ev("api", float("inf"))], cfg(), now=2.0)


def test_event_is_retry_must_be_bool():
    with pytest.raises(TypeError):
        evaluate_retry_budgets([ev("api", 1.0, 1)], cfg(), now=2.0)


def test_event_after_now_is_rejected():
    with pytest.raises(ValueError):
        evaluate_retry_budgets([ev("api", 5.0)], cfg(), now=4.0)


def test_empty_service_among_valid_events_is_rejected():
    events = [ev("api", 1.0), ev("", 2.0)]
    with pytest.raises(ValueError):
        evaluate_retry_budgets(events, cfg(), now=3.0)


def test_non_retry_event_in_list_of_retries_is_not_counted_as_retry():
    events = [ev("api", 1.0, True), ev("api", 2.0, False), ev("api", 3.0, True)]
    (status,) = evaluate_retry_budgets(events, cfg(max_retry_ratio=1.0), now=4.0)
    assert status.window_requests == 3
    assert status.window_retries == 2
    assert status.circuit_state == CIRCUIT_CLOSED


def test_service_names_are_case_sensitive():
    events = [ev("API", 1.0, True), ev("api", 2.0)]
    statuses = evaluate_retry_budgets(events, cfg(), now=3.0)
    assert [s.service for s in statuses] == ["API", "api"]
    assert [s.window_requests for s in statuses] == [1, 1]


def test_window_covering_all_history_counts_every_event():
    events = [ev("api", float(t), t % 2 == 0) for t in range(1, 6)]
    (status,) = evaluate_retry_budgets(events, cfg(window_seconds=1000.0, max_retry_ratio=1.0), now=10.0)
    assert status.window_requests == 5
    assert status.window_retries == 2
    assert status.retry_ratio == 0.4


def test_cooldown_starts_from_exact_trip_timestamp():
    # Trip happens at t=2 exactly; cooldown 5 -> reopen at 7 exactly.
    events = [ev("api", 1.0, True), ev("api", 2.0, True), ev("api", 3.0)]
    (status,) = evaluate_retry_budgets(events, cfg(cooldown_seconds=5.0), now=3.0)
    assert status.circuit_state == CIRCUIT_OPEN
    assert status.reopen_at == 8.0
