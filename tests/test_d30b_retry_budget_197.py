import math

import pytest

from repo_ready.d30b_retry_budget_197 import (
    STATE_CLOSED,
    STATE_OPEN,
    CircuitTransition,
    ErrorBudget,
    RetryBudgetError,
    RetryEvent,
    ServiceWindow,
    evaluate_retry_budgets,
    parse_event,
)


def ev(service, timestamp, retry=False):
    return RetryEvent(service, timestamp, retry)


def test_empty_events_report_closed_idle_services_sorted():
    report = evaluate_retry_budgets([], [ErrorBudget("b", 0.5), ErrorBudget("a", 0.5)], 10)
    assert report.transitions == ()
    assert report.services == (
        ServiceWindow("a", 0, 0, 0.0, STATE_CLOSED),
        ServiceWindow("b", 0, 0, 0.0, STATE_CLOSED),
    )


def test_no_budgets_and_no_events():
    report = evaluate_retry_budgets([], [], 1)
    assert report.transitions == ()
    assert report.services == ()


def test_circuit_opens_when_ratio_exceeds_budget():
    events = [ev("api", 1), ev("api", 2, True), ev("api", 3, True)]
    report = evaluate_retry_budgets(events, [ErrorBudget("api", 0.5, min_requests=2)], 60)
    assert report.transitions == (CircuitTransition("api", 3, STATE_OPEN, 3, 2, 2 / 3),)
    assert report.services == (ServiceWindow("api", 3, 2, 2 / 3, STATE_OPEN),)


def test_ratio_equal_to_budget_stays_closed():
    events = [ev("api", 1), ev("api", 2, True)]
    report = evaluate_retry_budgets(events, [ErrorBudget("api", 0.5)], 60)
    assert report.transitions == ()
    assert report.services[0].state == STATE_CLOSED


def test_min_requests_gates_opening():
    events = [ev("api", 1, True), ev("api", 2, True)]
    report = evaluate_retry_budgets(events, [ErrorBudget("api", 0.0, min_requests=2)], 60)
    assert [(t.timestamp, t.state) for t in report.transitions] == [(2, STATE_OPEN)]


def test_zero_budget_opens_on_first_retry_and_full_budget_never_opens():
    events = [ev("strict", 1, True), ev("loose", 1, True)]
    budgets = [ErrorBudget("strict", 0), ErrorBudget("loose", 1)]
    report = evaluate_retry_budgets(events, budgets, 5)
    assert [(t.service, t.state) for t in report.transitions] == [("strict", STATE_OPEN)]


def test_circuit_closes_when_retries_slide_out_of_window():
    events = [ev("api", 0, True), ev("api", 5), ev("api", 10)]
    report = evaluate_retry_budgets(events, [ErrorBudget("api", 0.4)], 10)
    # Window at t=10 is (0, 10]: the retry at t=0 has expired.
    assert report.transitions == (
        CircuitTransition("api", 0, STATE_OPEN, 1, 1, 1.0),
        CircuitTransition("api", 10, STATE_CLOSED, 2, 0, 0.0),
    )


def test_window_boundary_keeps_event_just_inside():
    events = [ev("api", 1, True), ev("api", 10)]
    report = evaluate_retry_budgets(events, [ErrorBudget("api", 0.4)], 10)
    assert report.services == (ServiceWindow("api", 2, 1, 0.5, STATE_OPEN),)


def test_open_circuit_closes_when_min_requests_no_longer_met():
    events = [ev("api", 0, True), ev("api", 0, True), ev("other", 3)]
    budgets = [ErrorBudget("api", 0.5, min_requests=2), ErrorBudget("other", 1.0)]
    report = evaluate_retry_budgets(events, budgets, 2)
    assert report.transitions == (
        CircuitTransition("api", 0, STATE_OPEN, 2, 2, 1.0),
        CircuitTransition("api", 3, STATE_CLOSED, 0, 0, 0.0),
    )


def test_same_timestamp_events_are_order_independent():
    events = [ev("api", 1), ev("api", 1, True), ev("db", 1, True), ev("db", 2)]
    budgets = [ErrorBudget("db", 0.5), ErrorBudget("api", 0.5)]
    forward = evaluate_retry_budgets(events, budgets, 10)
    backward = evaluate_retry_budgets(list(reversed(events)), list(reversed(budgets)), 10)
    assert forward == backward
    assert [(t.service, t.timestamp, t.state) for t in forward.transitions] == [
        ("db", 1, STATE_OPEN),
        ("db", 2, STATE_CLOSED),
    ]


def test_transitions_ordered_by_timestamp_then_service():
    events = [ev("zeta", 1, True), ev("alpha", 1, True), ev("mid", 0, True)]
    budgets = [ErrorBudget(name, 0.5) for name in ("zeta", "alpha", "mid")]
    report = evaluate_retry_budgets(events, budgets, 10)
    assert [(t.timestamp, t.service) for t in report.transitions] == [
        (0, "mid"),
        (1, "alpha"),
        (1, "zeta"),
    ]


def test_accepts_generators():
    events = (ev("api", t, t % 2 == 0) for t in range(4))
    budgets = (b for b in [ErrorBudget("api", 0.9)])
    report = evaluate_retry_budgets(events, budgets, 100)
    assert report.services == (ServiceWindow("api", 4, 2, 0.5, STATE_CLOSED),)


def test_parse_event_happy_path():
    assert parse_event({"service": "svc-1.a_b", "timestamp": 0, "retry": True}) == ev(
        "svc-1.a_b", 0, True
    )


@pytest.mark.parametrize(
    "record",
    [
        None,
        ["service", "timestamp", "retry"],
        {},
        {"service": "api", "timestamp": 1},
        {"service": "api", "timestamp": 1, "retry": False, "extra": 1},
        {"service": "api", "timestamp": "1", "retry": False},
        {"service": "api", "timestamp": 1.0, "retry": False},
        {"service": "api", "timestamp": True, "retry": False},
        {"service": "api", "timestamp": -1, "retry": False},
        {"service": "api", "timestamp": 1, "retry": 1},
        {"service": "api", "timestamp": 1, "retry": "yes"},
        {"service": "", "timestamp": 1, "retry": False},
        {"service": "api\n", "timestamp": 1, "retry": False},
        {"service": " api", "timestamp": 1, "retry": False},
        {"service": "-api", "timestamp": 1, "retry": False},
        {"service": "a/b", "timestamp": 1, "retry": False},
        {"service": "a" * 65, "timestamp": 1, "retry": False},
        {"service": 7, "timestamp": 1, "retry": False},
    ],
)
def test_parse_event_rejects_malformed_records(record):
    with pytest.raises(RetryBudgetError):
        parse_event(record)


def test_service_name_length_limit_is_inclusive():
    assert ev("a" * 64, 0).service == "a" * 64


@pytest.mark.parametrize(
    "ratio", [-0.01, 1.01, math.nan, math.inf, -math.inf, True, "0.5", None]
)
def test_budget_rejects_bad_ratio(ratio):
    with pytest.raises(RetryBudgetError):
        ErrorBudget("api", ratio)


@pytest.mark.parametrize("min_requests", [0, -1, 1.5, True, "2"])
def test_budget_rejects_bad_min_requests(min_requests):
    with pytest.raises(RetryBudgetError):
        ErrorBudget("api", 0.5, min_requests)


@pytest.mark.parametrize("window_s", [0, -5, 1.5, True, "10", None])
def test_rejects_bad_window(window_s):
    with pytest.raises(RetryBudgetError):
        evaluate_retry_budgets([], [], window_s)


def test_rejects_duplicate_budget():
    with pytest.raises(RetryBudgetError, match="duplicate"):
        evaluate_retry_budgets([], [ErrorBudget("api", 0.1), ErrorBudget("api", 0.2)], 5)


def test_rejects_event_without_budget():
    with pytest.raises(RetryBudgetError, match="no budget"):
        evaluate_retry_budgets([ev("db", 1)], [ErrorBudget("api", 0.1)], 5)


def test_rejects_non_dataclass_inputs():
    record = {"service": "api", "timestamp": 1, "retry": False}
    with pytest.raises(RetryBudgetError):
        evaluate_retry_budgets([record], [ErrorBudget("api", 0.1)], 5)
    with pytest.raises(RetryBudgetError):
        evaluate_retry_budgets([], [("api", 0.1)], 5)


def test_error_is_value_error():
    assert issubclass(RetryBudgetError, ValueError)
