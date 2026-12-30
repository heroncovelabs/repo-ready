import dataclasses

import pytest

from repo_ready.d30b_retry_budget_167 import (
    CircuitTransition,
    RetryBudget,
    RetryBudgetReport,
    RetryEvent,
    ServiceStatus,
    evaluate_retry_budgets,
    parse_retry_events,
)


def ev(service: str, timestamp: int, retry: bool = False) -> RetryEvent:
    return RetryEvent(service, timestamp, retry)


def test_empty_inputs():
    assert evaluate_retry_budgets([], []) == RetryBudgetReport(services=(), transitions=())


def test_budget_without_events_is_closed():
    report = evaluate_retry_budgets([], [RetryBudget("api", 60, 0.5)])
    assert report.services == (ServiceStatus("api", 0, 0, 0.0, "closed"),)
    assert report.transitions == ()
    assert report.open_services == ()


def test_opens_when_ratio_exceeds_budget():
    budget = RetryBudget("api", 60, 0.25, min_requests=4)
    events = [ev("api", 0), ev("api", 1), ev("api", 2, True), ev("api", 3, True)]
    report = evaluate_retry_budgets(events, [budget])
    assert report.transitions == (CircuitTransition(3, "api", "open", 4, 2),)
    assert report.services == (ServiceStatus("api", 4, 2, 0.5, "open"),)
    assert report.open_services == ("api",)


def test_ratio_equal_to_budget_stays_closed():
    # 3/10 == 0.3 exactly; binary float rounding must not open the circuit.
    events = [ev("api", t, t >= 7) for t in range(10)]
    report = evaluate_retry_budgets(events, [RetryBudget("api", 100, 0.3)])
    assert report.transitions == ()
    assert report.services == (ServiceStatus("api", 10, 3, 0.3, "closed"),)


def test_min_requests_gate():
    budget = RetryBudget("api", 60, 0.0, min_requests=3)
    report = evaluate_retry_budgets([ev("api", 0, True), ev("api", 1, True)], [budget])
    assert report.transitions == ()
    report = evaluate_retry_budgets([ev("api", 0, True), ev("api", 1, True), ev("api", 2)], [budget])
    assert report.transitions == (CircuitTransition(2, "api", "open", 3, 2),)


def test_zero_ratio_budget_opens_on_first_retry():
    report = evaluate_retry_budgets([ev("api", 0), ev("api", 5, True)], [RetryBudget("api", 10, 0)])
    assert report.transitions == (CircuitTransition(5, "api", "open", 2, 1),)


def test_full_ratio_budget_never_opens():
    events = [ev("api", t, True) for t in range(5)]
    report = evaluate_retry_budgets(events, [RetryBudget("api", 10, 1.0)])
    assert report.transitions == ()
    assert report.services[0].retry_ratio == 1.0


def test_window_eviction_closes_circuit_at_now():
    budget = RetryBudget("api", 10, 0.5)
    events = [ev("api", 0, True)]
    report = evaluate_retry_budgets(events, [budget], now=10)
    assert report.transitions == (
        CircuitTransition(0, "api", "open", 1, 1),
        CircuitTransition(10, "api", "closed", 0, 0),
    )
    assert report.services == (ServiceStatus("api", 0, 0, 0.0, "closed"),)


def test_window_boundary_is_half_open():
    budget = RetryBudget("api", 10, 0.5)
    # At t=9 the retry at t=0 is still inside (t-10, t]; at t=10 it is evicted.
    still_in = evaluate_retry_budgets([ev("api", 0, True), ev("api", 9)], [budget])
    assert still_in.services[0].requests == 2
    evicted = evaluate_retry_budgets([ev("api", 0, True), ev("api", 10)], [budget])
    assert evicted.services[0].requests == 1
    assert evicted.transitions[-1] == CircuitTransition(10, "api", "closed", 1, 0)


def test_reopen_after_recovery():
    budget = RetryBudget("api", 5, 0.5)
    events = [ev("api", 0, True), ev("api", 1), ev("api", 2), ev("api", 3, True), ev("api", 4, True)]
    report = evaluate_retry_budgets(events, [budget])
    assert [(t.timestamp, t.state) for t in report.transitions] == [(0, "open"), (1, "closed"), (4, "open")]


def test_multiple_services_ordered_by_name():
    budgets = [RetryBudget("web", 60, 0.1), RetryBudget("api", 60, 0.1)]
    events = [ev("web", 0, True), ev("api", 0, True)]
    report = evaluate_retry_budgets(events, budgets)
    assert [s.service for s in report.services] == ["api", "web"]
    assert [(t.timestamp, t.service) for t in report.transitions] == [(0, "api"), (0, "web")]


def test_result_independent_of_input_order():
    budgets = [RetryBudget("b", 4, 0.4, 2), RetryBudget("a", 3, 0.2)]
    events = [ev("a", 0), ev("b", 0, True), ev("a", 1, True), ev("b", 1), ev("b", 1, True), ev("a", 5), ev("b", 6)]
    forward = evaluate_retry_budgets(events, budgets, now=8)
    backward = evaluate_retry_budgets(list(reversed(events)), list(reversed(budgets)), now=8)
    assert forward == backward


def test_same_timestamp_events_applied_together():
    # Retry and success share t=0: evaluated together, ratio is 1/2, not 1/1.
    budget = RetryBudget("api", 10, 0.5)
    report = evaluate_retry_budgets([ev("api", 0, True), ev("api", 0)], [budget])
    assert report.transitions == ()


def test_generator_inputs_accepted():
    budgets = (b for b in [RetryBudget("api", 10, 0.5)])
    events = (e for e in [ev("api", 0, True)])
    assert evaluate_retry_budgets(events, budgets).open_services == ("api",)


def test_parse_retry_events():
    records = [
        {"service": "api", "timestamp": 3, "retry": True},
        {"service": "svc.v2_b-1", "timestamp": 0, "retry": False},
    ]
    assert parse_retry_events(records) == [ev("api", 3, True), ev("svc.v2_b-1", 0, False)]
    assert parse_retry_events([]) == []


@pytest.mark.parametrize(
    "record",
    [
        "api,1,true",
        None,
        {"service": "api", "timestamp": 1},
        {"service": "api", "timestamp": 1, "retry": True, "extra": 1},
        {"service": "", "timestamp": 1, "retry": True},
        {"service": "api\n", "timestamp": 1, "retry": True},
        {"service": " api", "timestamp": 1, "retry": True},
        {"service": "-api", "timestamp": 1, "retry": True},
        {"service": 7, "timestamp": 1, "retry": True},
        {"service": "api", "timestamp": -1, "retry": True},
        {"service": "api", "timestamp": 1.0, "retry": True},
        {"service": "api", "timestamp": "1", "retry": True},
        {"service": "api", "timestamp": True, "retry": True},
        {"service": "api", "timestamp": 1, "retry": 1},
        {"service": "api", "timestamp": 1, "retry": "true"},
    ],
)
def test_parse_rejects_malformed_records(record):
    with pytest.raises(ValueError, match="record 1"):
        parse_retry_events([{"service": "ok", "timestamp": 0, "retry": False}, record])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"service": "", "window_s": 10, "max_retry_ratio": 0.5},
        {"service": "a b", "window_s": 10, "max_retry_ratio": 0.5},
        {"service": "api", "window_s": 0, "max_retry_ratio": 0.5},
        {"service": "api", "window_s": -5, "max_retry_ratio": 0.5},
        {"service": "api", "window_s": 10.0, "max_retry_ratio": 0.5},
        {"service": "api", "window_s": True, "max_retry_ratio": 0.5},
        {"service": "api", "window_s": 10, "max_retry_ratio": -0.01},
        {"service": "api", "window_s": 10, "max_retry_ratio": 1.01},
        {"service": "api", "window_s": 10, "max_retry_ratio": float("nan")},
        {"service": "api", "window_s": 10, "max_retry_ratio": float("inf")},
        {"service": "api", "window_s": 10, "max_retry_ratio": "0.5"},
        {"service": "api", "window_s": 10, "max_retry_ratio": True},
        {"service": "api", "window_s": 10, "max_retry_ratio": 0.5, "min_requests": 0},
        {"service": "api", "window_s": 10, "max_retry_ratio": 0.5, "min_requests": 2.0},
    ],
)
def test_budget_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        RetryBudget(**kwargs)


def test_budget_boundary_values_accepted():
    RetryBudget("a", 1, 0)
    RetryBudget("a", 1, 1, min_requests=1)


def test_duplicate_budget_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_retry_budgets([], [RetryBudget("api", 10, 0.5), RetryBudget("api", 20, 0.1)])


def test_unknown_service_rejected():
    with pytest.raises(ValueError, match="no budget"):
        evaluate_retry_budgets([ev("db", 0)], [RetryBudget("api", 10, 0.5)])


def test_non_dataclass_inputs_rejected():
    with pytest.raises(ValueError):
        evaluate_retry_budgets([{"service": "api", "timestamp": 0, "retry": True}], [RetryBudget("api", 10, 0.5)])
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], [("api", 10, 0.5)])


@pytest.mark.parametrize("now", [4, -1, 6.0, True, "9"])
def test_invalid_now_rejected(now):
    with pytest.raises(ValueError):
        evaluate_retry_budgets([ev("api", 5)], [RetryBudget("api", 10, 0.5)], now=now)


def test_now_is_keyword_only():
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], [], 5)  # type: ignore[misc]


def test_results_are_frozen():
    report = evaluate_retry_budgets([ev("api", 0, True)], [RetryBudget("api", 10, 0.5)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.services[0].state = "closed"  # type: ignore[misc]
