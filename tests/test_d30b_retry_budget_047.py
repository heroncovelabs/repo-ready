import math

import pytest

from repo_ready.d30b_retry_budget_047 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RetryEvent,
    ServiceBudget,
    ServiceStatus,
    evaluate_retry_budgets,
)


def ev(timestamp, service="api", retry=False):
    return {"timestamp": timestamp, "service": service, "retry": retry}


API = ServiceBudget("api", 0.5, 2)


def test_empty_events_report_closed_services():
    report = evaluate_retry_budgets([], [API], 10)
    assert report.now == 0
    assert report.transitions == ()
    assert report.statuses == (ServiceStatus("api", CLOSED, 0, 0, 0.0),)


def test_empty_budgets_and_events():
    report = evaluate_retry_budgets([], [], 10)
    assert report.transitions == ()
    assert report.statuses == ()


def test_circuit_opens_when_ratio_exceeds_budget():
    report = evaluate_retry_budgets([ev(0), ev(1, retry=True), ev(2, retry=True)], [API], 10)
    assert report.transitions == (CircuitTransition(2, "api", OPEN, 2, 3, 2 / 3),)
    assert report.statuses == (ServiceStatus("api", OPEN, 2, 3, 2 / 3),)


def test_ratio_equal_to_budget_stays_closed():
    report = evaluate_retry_budgets([ev(0), ev(1, retry=True)], [API], 10)
    assert report.transitions == ()
    assert report.statuses[0].ratio == 0.5


def test_float_budget_compared_exactly():
    budget = ServiceBudget("api", 0.1, 1)
    events = [ev(0, retry=True)] + [ev(0) for _ in range(9)]
    assert evaluate_retry_budgets(events, [budget], 10).transitions == ()
    events.append(ev(0, retry=True))
    assert evaluate_retry_budgets(events, [budget], 10).statuses[0].state == OPEN


def test_min_requests_suppresses_opening():
    budget = ServiceBudget("api", 0.0, 3)
    report = evaluate_retry_budgets([ev(0, retry=True), ev(1, retry=True)], [budget], 10)
    assert report.transitions == ()
    report = evaluate_retry_budgets(
        [ev(0, retry=True), ev(1, retry=True), ev(2)], [budget], 10
    )
    assert [t.state for t in report.transitions] == [OPEN]


def test_circuit_closes_when_window_drains():
    events = [ev(0, retry=True), ev(1, retry=True), ev(12)]
    report = evaluate_retry_budgets(events, [API], 10)
    assert report.transitions == (
        CircuitTransition(1, "api", OPEN, 2, 2, 1.0),
        CircuitTransition(12, "api", CLOSED, 0, 1, 0.0),
    )


def test_window_excludes_event_exactly_window_old():
    events = [ev(0, retry=True), ev(5, retry=True)]
    budget = ServiceBudget("api", 0.5, 1)
    report = evaluate_retry_budgets(events, [budget], 10, now=10)
    assert report.statuses == (ServiceStatus("api", OPEN, 1, 1, 1.0),)
    report = evaluate_retry_budgets(events, [budget], 10, now=15)
    assert report.statuses == (ServiceStatus("api", CLOSED, 0, 0, 0.0),)
    assert report.transitions[-1] == CircuitTransition(15, "api", CLOSED, 0, 0, 0.0)


def test_closes_on_recovery_with_successes():
    events = [ev(0, retry=True), ev(1, retry=True), ev(2), ev(3), ev(4)]
    report = evaluate_retry_budgets(events, [API], 100)
    # At t=3 the window holds 2 retries in 4 requests: exactly at budget.
    assert [(t.timestamp, t.state) for t in report.transitions] == [(1, OPEN), (3, CLOSED)]


def test_services_are_independent_and_ordered():
    budgets = [ServiceBudget("web", 0.0, 1), ServiceBudget("db", 0.0, 1)]
    events = [ev(3, "web", True), ev(3, "db", True), ev(1, "db")]
    report = evaluate_retry_budgets(events, budgets, 10)
    assert [(t.timestamp, t.service) for t in report.transitions] == [(3, "db"), (3, "web")]
    assert [s.service for s in report.statuses] == ["db", "web"]
    assert report.statuses[0] == ServiceStatus("db", OPEN, 1, 2, 0.5)


def test_result_independent_of_input_order():
    events = [ev(0), ev(2, retry=True), ev(2), ev(2, retry=True), ev(15, retry=True)]
    budgets = [API, ServiceBudget("db", 1.0)]
    expected = evaluate_retry_budgets(events, budgets, 10)
    shuffled = evaluate_retry_budgets(list(reversed(events)), list(reversed(budgets)), 10)
    assert shuffled == expected


def test_same_timestamp_events_evaluated_together():
    # A retry followed by a success at the same instant never opens the circuit.
    budget = ServiceBudget("api", 0.5, 1)
    report = evaluate_retry_budgets([ev(1, retry=True), ev(1)], [budget], 10)
    assert report.transitions == ()


def test_accepts_dataclass_events_and_mapping_budgets():
    events = [RetryEvent(0, "api", True), RetryEvent(0.5, "api", True)]
    budgets = [{"service": "api", "max_retry_ratio": 0, "min_requests": 1}]
    report = evaluate_retry_budgets(events, budgets, 1.5)
    assert report.transitions == (CircuitTransition(0, "api", OPEN, 1, 1, 1.0),)


def test_generators_are_accepted():
    report = evaluate_retry_budgets((ev(t) for t in range(3)), iter([API]), 10)
    assert report.statuses == (ServiceStatus("api", CLOSED, 0, 3, 0.0),)


def test_budget_boundaries_are_valid():
    assert ServiceBudget("a", 0).max_retry_ratio == 0
    assert ServiceBudget("a", 1.0, 1).min_requests == 1
    full = evaluate_retry_budgets([ev(0, retry=True)], [ServiceBudget("api", 1)], 1)
    assert full.statuses[0].state == CLOSED


@pytest.mark.parametrize(
    "service", ["", " api", "api ", "api\n", "-api", ".api", "a/b", "a b", None, 3, b"api"]
)
def test_invalid_service_names(service):
    with pytest.raises(ValueError, match="service"):
        RetryEvent(0, service, False)
    with pytest.raises(ValueError, match="service"):
        ServiceBudget(service, 0.5)


@pytest.mark.parametrize("timestamp", [-1, -0.001, math.inf, math.nan, True, "1", None])
def test_invalid_timestamps(timestamp):
    with pytest.raises(ValueError, match="timestamp"):
        RetryEvent(timestamp, "api", False)


@pytest.mark.parametrize("retry", [0, 1, "yes", None])
def test_invalid_retry_flag(retry):
    with pytest.raises(ValueError, match="retry"):
        RetryEvent(0, "api", retry)


@pytest.mark.parametrize("ratio", [-0.1, 1.0001, 2, math.nan, math.inf, -math.inf, True, "0.5"])
def test_invalid_ratio(ratio):
    with pytest.raises(ValueError, match="max_retry_ratio"):
        ServiceBudget("api", ratio)


@pytest.mark.parametrize("min_requests", [0, -1, 1.0, True, "2", None])
def test_invalid_min_requests(min_requests):
    with pytest.raises(ValueError, match="min_requests"):
        ServiceBudget("api", 0.5, min_requests)


@pytest.mark.parametrize("window_s", [0, -1, math.inf, math.nan, True, "10", None])
def test_invalid_window(window_s):
    with pytest.raises(ValueError, match="window_s"):
        evaluate_retry_budgets([], [API], window_s)


@pytest.mark.parametrize("now", [-1, math.nan, math.inf, False, "5"])
def test_invalid_now(now):
    with pytest.raises(ValueError, match="now"):
        evaluate_retry_budgets([], [API], 10, now=now)


def test_now_before_latest_event_rejected():
    with pytest.raises(ValueError, match="earlier than the latest event"):
        evaluate_retry_budgets([ev(5)], [API], 10, now=4)


@pytest.mark.parametrize(
    "record",
    [
        {"timestamp": 0, "service": "api"},
        {"timestamp": 0, "service": "api", "retry": False, "extra": 1},
        {},
        ("api", 0, False),
        None,
        "api",
    ],
)
def test_malformed_event_records(record):
    with pytest.raises(ValueError):
        evaluate_retry_budgets([record], [API], 10)


@pytest.mark.parametrize(
    "record",
    [
        {"service": "api", "max_retry_ratio": 0.5},
        {"service": "api", "max_retry_ratio": 0.5, "min_requests": 1, "window": 3},
        ("api", 0.5, 1),
        None,
    ],
)
def test_malformed_budget_records(record):
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], [record], 10)


@pytest.mark.parametrize("items", ["api", b"api", {"service": "api"}, None, 5])
def test_non_iterable_collections_rejected(items):
    with pytest.raises(ValueError, match="events"):
        evaluate_retry_budgets(items, [API], 10)
    with pytest.raises(ValueError, match="budgets"):
        evaluate_retry_budgets([], items, 10)


def test_duplicate_budget_rejected():
    with pytest.raises(ValueError, match="duplicate budget"):
        evaluate_retry_budgets([], [API, ServiceBudget("api", 0.1)], 10)


def test_event_without_budget_rejected():
    with pytest.raises(ValueError, match="no budget"):
        evaluate_retry_budgets([ev(0, "db")], [API], 10)
