import math

import pytest

from repo_ready.d30b_retry_budget_217 import (
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    RetryBudgetReport,
    ServiceStatus,
    evaluate_retry_budgets,
    parse_record,
)


def rec(ts, retry=False, service="api"):
    return RequestRecord(service, ts, retry)


def test_empty_inputs_give_empty_report():
    assert evaluate_retry_budgets([], []) == RetryBudgetReport((), ())


def test_budget_without_traffic_is_closed():
    report = evaluate_retry_budgets([], [RetryBudget("api", 60, 0.2)])
    assert report.statuses == (ServiceStatus("api", "closed", 0, 0, None),)
    assert report.statuses[0].retry_ratio == 0.0
    assert report.transitions == ()
    assert report.open_services == ()


def test_opens_when_ratio_exceeds_budget():
    budget = RetryBudget("api", 60, 0.5, min_requests=2)
    records = [rec(0), rec(1, True), rec(2, True)]
    report = evaluate_retry_budgets(records, [budget])
    assert report.transitions == (CircuitTransition("api", 2, "closed", "open", 3, 2),)
    assert report.statuses == (ServiceStatus("api", "open", 3, 2, 2),)
    assert report.open_services == ("api",)
    assert report.statuses[0].retry_ratio == pytest.approx(2 / 3)


def test_ratio_equal_to_budget_stays_closed():
    budget = RetryBudget("api", 60, 0.5, min_requests=2)
    report = evaluate_retry_budgets([rec(0), rec(1, True)], [budget])
    assert report.transitions == ()
    assert report.statuses[0].state == "closed"


def test_decimal_ratio_boundary_is_exact():
    budget = RetryBudget("api", 100, 0.1, min_requests=10)
    records = [rec(i, retry=(i == 0)) for i in range(10)]
    assert evaluate_retry_budgets(records, [budget]).transitions == ()
    records.append(rec(10, True))
    report = evaluate_retry_budgets(records, [budget])
    assert report.transitions[0].timestamp == 10


def test_min_requests_gates_opening():
    budget = RetryBudget("api", 60, 0.0, min_requests=3)
    report = evaluate_retry_budgets([rec(0, True), rec(1, True)], [budget])
    assert report.statuses[0].state == "closed"
    report = evaluate_retry_budgets([rec(0, True), rec(1, True), rec(2)], [budget])
    assert report.transitions == (CircuitTransition("api", 2, "closed", "open", 3, 2),)


def test_ratio_one_never_opens():
    budget = RetryBudget("api", 60, 1)
    report = evaluate_retry_budgets([rec(i, True) for i in range(5)], [budget])
    assert report.transitions == ()


def test_window_evicts_old_records_at_exact_boundary():
    budget = RetryBudget("api", 10, 0.5)
    # At t=10 the window is (0, 10]; the retry at t=0 has left it.
    report = evaluate_retry_budgets([rec(0, True), rec(10)], [budget])
    assert report.transitions[0].to_state == "open"
    assert report.statuses == (ServiceStatus("api", "closed", 1, 0, None),)


def test_closes_after_cooldown_once_within_budget():
    budget = RetryBudget("api", 10, 0.5, cooldown_s=30)
    records = [rec(0, True), rec(5), rec(20), rec(29), rec(30)]
    report = evaluate_retry_budgets(records, [budget])
    assert report.transitions == (
        CircuitTransition("api", 0, "closed", "open", 1, 1),
        CircuitTransition("api", 30, "open", "closed", 2, 0),
    )
    assert report.statuses[0].opened_at is None


def test_stays_open_after_cooldown_while_over_budget():
    budget = RetryBudget("api", 100, 0.5, cooldown_s=5)
    records = [rec(0, True), rec(10, True), rec(20)]
    report = evaluate_retry_budgets(records, [budget])
    assert [t.to_state for t in report.transitions] == ["open"]
    assert report.statuses[0] == ServiceStatus("api", "open", 3, 2, 0)


def test_reopens_after_closing():
    budget = RetryBudget("api", 5, 0.5)
    records = [rec(0, True), rec(10), rec(20, True)]
    report = evaluate_retry_budgets(records, [budget])
    assert [(t.timestamp, t.to_state) for t in report.transitions] == [
        (0, "open"),
        (10, "closed"),
        (20, "open"),
    ]


def test_services_are_independent_and_sorted():
    budgets = [RetryBudget("web", 60, 0.0), RetryBudget("api", 60, 0.5)]
    records = [rec(1, True, "web"), rec(0, True, "api"), rec(2, True, "api")]
    report = evaluate_retry_budgets(records, budgets)
    assert [s.service for s in report.statuses] == ["api", "web"]
    assert [(t.service, t.timestamp) for t in report.transitions] == [
        ("api", 0),
        ("web", 1),
    ]
    assert report.open_services == ("api", "web")


def test_result_is_independent_of_input_order():
    budgets = [RetryBudget("api", 10, 0.3, min_requests=2), RetryBudget("db", 10, 0.0)]
    records = [
        rec(3, True),
        rec(3, False),
        rec(1, False, "db"),
        rec(5, True, "db"),
        rec(0, True),
        rec(12),
        rec(12, True),
    ]
    expected = evaluate_retry_budgets(records, budgets)
    assert evaluate_retry_budgets(reversed(records), list(reversed(budgets))) == expected
    assert evaluate_retry_budgets(sorted(records, key=repr), budgets) == expected


def test_accepts_generators():
    budgets = (b for b in [RetryBudget("api", 60, 0.0)])
    report = evaluate_retry_budgets((rec(i, True) for i in range(2)), budgets)
    assert report.statuses[0].requests == 2


def test_parse_record_happy_path():
    assert parse_record({"service": "api", "timestamp": 7, "retry": True}) == rec(7, True)


@pytest.mark.parametrize(
    "raw, error",
    [
        ([("service", "api")], TypeError),
        ({"service": "api", "timestamp": 1}, ValueError),
        ({"service": "api", "timestamp": 1, "retry": False, "extra": 1}, ValueError),
        ({}, ValueError),
        ({"service": "api", "timestamp": "1", "retry": False}, TypeError),
        ({"service": "api", "timestamp": 1.0, "retry": False}, TypeError),
        ({"service": "api", "timestamp": True, "retry": False}, TypeError),
        ({"service": "api", "timestamp": -1, "retry": False}, ValueError),
        ({"service": "api", "timestamp": 1, "retry": 1}, TypeError),
        ({"service": "api", "timestamp": 1, "retry": "yes"}, TypeError),
        ({"service": 5, "timestamp": 1, "retry": False}, TypeError),
        ({"service": "", "timestamp": 1, "retry": False}, ValueError),
        ({"service": "api\n", "timestamp": 1, "retry": False}, ValueError),
        ({"service": "API", "timestamp": 1, "retry": False}, ValueError),
        ({"service": "-api", "timestamp": 1, "retry": False}, ValueError),
        ({"service": "a" * 65, "timestamp": 1, "retry": False}, ValueError),
    ],
)
def test_parse_record_rejects_malformed(raw, error):
    with pytest.raises(error):
        parse_record(raw)


def test_service_name_length_boundary():
    assert RetryBudget("a" * 64, 1, 0.5).service == "a" * 64


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"window_s": 0}, ValueError),
        ({"window_s": -5}, ValueError),
        ({"window_s": 1.5}, TypeError),
        ({"window_s": True}, TypeError),
        ({"max_retry_ratio": -0.01}, ValueError),
        ({"max_retry_ratio": 1.01}, ValueError),
        ({"max_retry_ratio": math.nan}, ValueError),
        ({"max_retry_ratio": math.inf}, ValueError),
        ({"max_retry_ratio": "0.5"}, TypeError),
        ({"max_retry_ratio": False}, TypeError),
        ({"min_requests": 0}, ValueError),
        ({"min_requests": None}, TypeError),
        ({"cooldown_s": -1}, ValueError),
        ({"cooldown_s": 2.0}, TypeError),
        ({"service": "bad name"}, ValueError),
    ],
)
def test_budget_rejects_invalid_values(kwargs, error):
    params = {"service": "api", "window_s": 60, "max_retry_ratio": 0.5}
    params.update(kwargs)
    with pytest.raises(error):
        RetryBudget(**params)


def test_budget_accepts_boundary_values():
    budget = RetryBudget("api", 1, 0, min_requests=1, cooldown_s=0)
    assert budget.max_retry_ratio == 0
    assert RetryBudget("api", 1, 1.0).max_retry_ratio == 1.0


def test_duplicate_budget_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_retry_budgets([], [RetryBudget("api", 1, 0.5), RetryBudget("api", 2, 0.1)])


def test_unbudgeted_service_rejected():
    with pytest.raises(ValueError, match="no budget"):
        evaluate_retry_budgets([rec(0, service="web")], [RetryBudget("api", 1, 0.5)])


def test_wrong_item_types_rejected():
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], [{"service": "api"}])
    with pytest.raises(TypeError):
        evaluate_retry_budgets([{"service": "api", "timestamp": 0, "retry": False}], [])
