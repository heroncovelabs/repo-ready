import math

import pytest

from repo_ready.d28f_retry_budget_217 import (
    BudgetStatus,
    CircuitTransition,
    RetryEvent,
    ServiceBudget,
    circuit_transitions,
    evaluate_budgets,
    parse_event,
)


def ev(service, timestamp, is_retry=False):
    return RetryEvent(service=service, timestamp=timestamp, is_retry=is_retry)


# --- validation -----------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"service": 1, "timestamp": 0.0, "is_retry": False}, TypeError),
        ({"service": "  ", "timestamp": 0.0, "is_retry": False}, ValueError),
        ({"service": "a", "timestamp": "1", "is_retry": False}, TypeError),
        ({"service": "a", "timestamp": True, "is_retry": False}, TypeError),
        ({"service": "a", "timestamp": math.nan, "is_retry": False}, ValueError),
        ({"service": "a", "timestamp": math.inf, "is_retry": False}, ValueError),
        ({"service": "a", "timestamp": 0.0, "is_retry": 1}, TypeError),
    ],
)
def test_retry_event_rejects_invalid_fields(kwargs, error):
    with pytest.raises(error):
        RetryEvent(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"service": "", "max_retry_ratio": 0.1}, ValueError),
        ({"service": "a", "max_retry_ratio": -0.01}, ValueError),
        ({"service": "a", "max_retry_ratio": 1.01}, ValueError),
        ({"service": "a", "max_retry_ratio": math.nan}, ValueError),
        ({"service": "a", "max_retry_ratio": "0.1"}, TypeError),
        ({"service": "a", "max_retry_ratio": 0.1, "min_requests": 0}, ValueError),
        ({"service": "a", "max_retry_ratio": 0.1, "min_requests": 2.0}, TypeError),
        ({"service": "a", "max_retry_ratio": 0.1, "min_requests": True}, TypeError),
    ],
)
def test_service_budget_rejects_invalid_fields(kwargs, error):
    with pytest.raises(error):
        ServiceBudget(**kwargs)


def test_service_budget_accepts_boundary_ratios():
    assert ServiceBudget("a", 0).max_retry_ratio == 0
    assert ServiceBudget("a", 1.0).max_retry_ratio == 1.0


def test_parse_event_happy_path():
    record = {"service": "api", "timestamp": 3, "is_retry": True, "extra": "ignored"}
    assert parse_event(record) == RetryEvent("api", 3, True)


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (["api", 1, True], TypeError),
        ({"timestamp": 1, "is_retry": True}, ValueError),
        ({"service": "api", "is_retry": True}, ValueError),
        ({"service": "api", "timestamp": 1}, ValueError),
        ({"service": "api", "timestamp": None, "is_retry": True}, TypeError),
        ({"service": "api", "timestamp": 1, "is_retry": "yes"}, TypeError),
    ],
)
def test_parse_event_rejects_malformed_records(record, error):
    with pytest.raises(error):
        parse_event(record)


@pytest.mark.parametrize("window_s", [0, -1, math.inf, math.nan])
def test_invalid_window_is_rejected(window_s):
    with pytest.raises(ValueError):
        evaluate_budgets([], [], window_s=window_s, now=0)
    with pytest.raises(ValueError):
        circuit_transitions([], [], window_s=window_s)


def test_non_numeric_window_and_now_are_rejected():
    with pytest.raises(TypeError):
        evaluate_budgets([], [], window_s="10", now=0)
    with pytest.raises(TypeError):
        evaluate_budgets([], [], window_s=10, now=None)


def test_duplicate_budget_is_rejected():
    budgets = [ServiceBudget("a", 0.1), ServiceBudget("a", 0.2)]
    with pytest.raises(ValueError):
        evaluate_budgets([], budgets, window_s=10, now=0)


def test_unbudgeted_service_is_rejected():
    with pytest.raises(ValueError):
        evaluate_budgets([ev("b", 1)], [ServiceBudget("a", 0.1)], window_s=10, now=1)
    with pytest.raises(ValueError):
        circuit_transitions([ev("b", 1)], [ServiceBudget("a", 0.1)], window_s=10)


def test_wrong_item_types_are_rejected():
    with pytest.raises(TypeError):
        evaluate_budgets([{"service": "a"}], [ServiceBudget("a", 0.1)], window_s=1, now=0)
    with pytest.raises(TypeError):
        evaluate_budgets([], [("a", 0.1)], window_s=1, now=0)


# --- evaluate_budgets -----------------------------------------------------


def test_evaluate_empty_inputs():
    assert evaluate_budgets([], [], window_s=10, now=0) == ()


def test_evaluate_service_without_events_is_closed():
    (status,) = evaluate_budgets([], [ServiceBudget("a", 0.0)], window_s=10, now=0)
    assert status == BudgetStatus("a", 0, 0, 0.0, 0.0, False)


def test_evaluate_counts_window_and_sorts_services():
    budgets = [ServiceBudget("zeta", 0.5), ServiceBudget("alpha", 0.2)]
    events = [
        ev("zeta", 5, True),
        ev("alpha", 1, True),
        ev("alpha", 2),
        ev("alpha", 3, True),
        ev("alpha", 4),
        ev("zeta", 6),
    ]
    alpha, zeta = evaluate_budgets(events, budgets, window_s=10, now=6)
    assert alpha == BudgetStatus("alpha", 4, 2, 0.5, 0.2, True)
    assert zeta == BudgetStatus("zeta", 2, 1, 0.5, 0.5, False)


def test_evaluate_window_is_half_open():
    events = [ev("a", 0, True), ev("a", 10, True), ev("a", 11, True)]
    (status,) = evaluate_budgets(events, [ServiceBudget("a", 1.0)], window_s=10, now=10)
    # t=0 is exactly window_s old (excluded); t=11 is in the future (excluded).
    assert (status.total, status.retries) == (1, 1)


def test_evaluate_ratio_equal_to_budget_stays_closed():
    events = [ev("a", t, t < 1) for t in range(10)]
    (status,) = evaluate_budgets(events, [ServiceBudget("a", 0.1)], window_s=100, now=9)
    assert status.retry_ratio == 0.1
    assert status.circuit_open is False


def test_evaluate_respects_min_requests():
    events = [ev("a", 1, True), ev("a", 2, True)]
    budget = ServiceBudget("a", 0.0, min_requests=3)
    (status,) = evaluate_budgets(events, [budget], window_s=10, now=2)
    assert status.circuit_open is False
    (status,) = evaluate_budgets(events + [ev("a", 3)], [budget], window_s=10, now=3)
    assert status.circuit_open is True


def test_evaluate_accepts_generators():
    events = (ev("a", t, True) for t in range(3))
    budgets = (b for b in [ServiceBudget("a", 0.5)])
    (status,) = evaluate_budgets(events, budgets, window_s=10, now=2)
    assert status.total == 3 and status.circuit_open


# --- circuit_transitions --------------------------------------------------


def test_transitions_empty_inputs():
    assert circuit_transitions([], [ServiceBudget("a", 0.1)], window_s=5) == []


def test_transitions_open_then_close_as_window_slides():
    events = [
        ev("a", 0),
        ev("a", 1, True),  # 1/2 > 0.4 -> open
        ev("a", 2),  # 1/3 -> closed
        ev("a", 3, True),  # window (0, 3]: 2/3 -> open
        ev("a", 4),  # window (1, 4]: 1/3 -> closed
    ]
    result = circuit_transitions(events, [ServiceBudget("a", 0.4)], window_s=3)
    assert result == [
        CircuitTransition("a", 1, "open", 0.5),
        CircuitTransition("a", 2, "closed", 1 / 3),
        CircuitTransition("a", 3, "open", 2 / 3),
        CircuitTransition("a", 4, "closed", 1 / 3),
    ]


def test_transitions_window_expiry_drops_old_retries():
    events = [ev("a", 0, True), ev("a", 5)]
    result = circuit_transitions(events, [ServiceBudget("a", 0.5)], window_s=5)
    assert result == [
        CircuitTransition("a", 0, "open", 1.0),
        CircuitTransition("a", 5, "closed", 0.0),
    ]


def test_transitions_are_independent_of_input_order():
    budgets = [ServiceBudget("b", 0.0), ServiceBudget("a", 0.0)]
    events = [ev("b", 2, True), ev("a", 2, True), ev("a", 1)]
    forward = circuit_transitions(events, budgets, window_s=10)
    backward = circuit_transitions(list(reversed(events)), list(reversed(budgets)), window_s=10)
    assert forward == backward == [
        CircuitTransition("a", 2, "open", 0.5),
        CircuitTransition("b", 2, "open", 1.0),
    ]


def test_transitions_tie_on_timestamp_uses_input_position():
    budget = ServiceBudget("a", 0.5, min_requests=1)
    first_retry = circuit_transitions([ev("a", 1, True), ev("a", 1)], [budget], window_s=10)
    first_ok = circuit_transitions([ev("a", 1), ev("a", 1, True)], [budget], window_s=10)
    assert [t.state for t in first_retry] == ["open", "closed"]
    assert first_ok == []


def test_transitions_respect_min_requests():
    events = [ev("a", 0, True), ev("a", 1, True), ev("a", 2, True)]
    result = circuit_transitions(events, [ServiceBudget("a", 0.0, min_requests=3)], window_s=10)
    assert result == [CircuitTransition("a", 2, "open", 1.0)]


def test_transitions_are_repeatable():
    events = [ev("a", t, t % 3 == 0) for t in range(20)]
    budgets = [ServiceBudget("a", 0.3)]
    assert circuit_transitions(events, budgets, window_s=4) == circuit_transitions(
        events, budgets, window_s=4
    )
