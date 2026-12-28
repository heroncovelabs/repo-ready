import math

import pytest

from repo_ready.d28f_retry_budget_237 import (
    STATE_CLOSED,
    STATE_OPEN,
    Attempt,
    BudgetReport,
    ErrorBudget,
    ServiceReport,
    Transition,
    evaluate_retry_budget,
    parse_attempt,
)


def _attempt(service="api", timestamp=0, is_retry=False, failed=False):
    return Attempt(service=service, timestamp=timestamp, is_retry=is_retry, failed=failed)


def test_empty_inputs_produce_empty_report():
    report = evaluate_retry_budget([], [], window_s=10)
    assert report == BudgetReport(services=(), transitions=())
    assert report.open_services == ()


def test_budget_without_attempts_reports_closed_zero_window():
    report = evaluate_retry_budget([], [ErrorBudget("api", 0.5, 0.5)], window_s=10)
    assert report.services == (ServiceReport("api", 0, 0, 0, 0.0, 0.0, STATE_CLOSED),)
    assert report.transitions == ()


def test_healthy_traffic_stays_closed():
    attempts = [_attempt(timestamp=t) for t in range(5)]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 0.2, 0.2)], window_s=10)
    assert report.services[0] == ServiceReport("api", 5, 0, 0, 0.0, 0.0, STATE_CLOSED)
    assert report.transitions == ()


def test_retry_ratio_breach_opens_circuit():
    attempts = [
        _attempt(timestamp=0),
        _attempt(timestamp=1, is_retry=True),
        _attempt(timestamp=2, is_retry=True),
    ]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 0.5, 1.0, min_attempts=2)], window_s=10)
    assert report.transitions == (Transition("api", 2, STATE_OPEN, 2 / 3, 0.0),)
    assert report.open_services == ("api",)


def test_error_ratio_breach_opens_circuit():
    attempts = [_attempt(timestamp=0, failed=True)]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 1.0, 0.0)], window_s=10)
    assert report.transitions == (Transition("api", 0, STATE_OPEN, 0.0, 1.0),)
    assert report.services[0].failures == 1


def test_ratio_equal_to_budget_is_within_budget():
    attempts = [_attempt(timestamp=0), _attempt(timestamp=1, is_retry=True, failed=True)]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 0.5, 0.5)], window_s=10)
    assert report.services[0].retry_ratio == 0.5
    assert report.services[0].state == STATE_CLOSED
    assert report.transitions == ()


def test_min_attempts_suppresses_early_breach():
    attempts = [
        _attempt(timestamp=0, is_retry=True),
        _attempt(timestamp=1, is_retry=True),
        _attempt(timestamp=2, is_retry=True),
    ]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 0.5, 1.0, min_attempts=3)], window_s=10)
    assert [t.timestamp for t in report.transitions] == [2]


def test_window_eviction_closes_circuit():
    attempts = [
        _attempt(timestamp=0, is_retry=True),
        _attempt(timestamp=10),
        _attempt(timestamp=11),
    ]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 0.0, 1.0)], window_s=10)
    assert [(t.timestamp, t.state) for t in report.transitions] == [(0, STATE_OPEN), (10, STATE_CLOSED)]
    assert report.services[0] == ServiceReport("api", 2, 0, 0, 0.0, 0.0, STATE_CLOSED)


def test_window_boundary_excludes_attempt_exactly_window_old():
    attempts = [_attempt(timestamp=0, failed=True), _attempt(timestamp=5)]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 1.0, 1.0)], window_s=5)
    assert report.services[0].attempts == 1


def test_window_boundary_keeps_attempt_just_inside():
    attempts = [_attempt(timestamp=0, failed=True), _attempt(timestamp=4.5)]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 1.0, 1.0)], window_s=5)
    assert report.services[0].attempts == 2
    assert report.services[0].error_ratio == 0.5


def test_services_are_tracked_independently_and_sorted():
    attempts = [
        _attempt("zeta", 0, is_retry=True),
        _attempt("alpha", 0),
        _attempt("alpha", 1),
    ]
    budgets = [ErrorBudget("zeta", 0.0, 1.0), ErrorBudget("alpha", 0.0, 1.0)]
    report = evaluate_retry_budget(attempts, budgets, window_s=10)
    assert [r.service for r in report.services] == ["alpha", "zeta"]
    assert report.open_services == ("zeta",)


def test_ordering_is_deterministic_regardless_of_input_order():
    attempts = [
        _attempt("b", 1, is_retry=True),
        _attempt("a", 1, failed=True),
        _attempt("a", 0),
        _attempt("b", 0),
    ]
    budgets = [ErrorBudget("a", 1.0, 0.4), ErrorBudget("b", 0.4, 1.0)]
    expected = evaluate_retry_budget(attempts, budgets, window_s=10)
    reversed_report = evaluate_retry_budget(list(reversed(attempts)), list(reversed(budgets)), window_s=10)
    assert reversed_report == expected
    assert [(t.service, t.timestamp) for t in expected.transitions] == [("a", 1), ("b", 1)]


def test_circuit_reopens_after_recovery():
    attempts = [
        _attempt(timestamp=0, failed=True),
        _attempt(timestamp=2),
        _attempt(timestamp=4, failed=True),
    ]
    report = evaluate_retry_budget(attempts, [ErrorBudget("api", 1.0, 0.0)], window_s=1)
    assert [t.state for t in report.transitions] == [STATE_OPEN, STATE_CLOSED, STATE_OPEN]


def test_mapping_records_are_accepted():
    records = [{"service": "api", "timestamp": 0, "is_retry": True, "failed": False}]
    report = evaluate_retry_budget(records, [ErrorBudget("api", 1.0, 1.0)], window_s=1)
    assert report.services[0].retries == 1


def test_parse_attempt_round_trip():
    record = {"service": "api", "timestamp": 1.5, "is_retry": False, "failed": True}
    assert parse_attempt(record) == Attempt("api", 1.5, False, True)


@pytest.mark.parametrize(
    "record, error",
    [
        ("not-a-mapping", TypeError),
        ({"service": "api", "timestamp": 0, "is_retry": False}, ValueError),
        ({"service": "api", "timestamp": 0, "is_retry": False, "failed": False, "extra": 1}, ValueError),
        ({"service": "", "timestamp": 0, "is_retry": False, "failed": False}, ValueError),
        ({"service": 3, "timestamp": 0, "is_retry": False, "failed": False}, TypeError),
        ({"service": "api", "timestamp": "0", "is_retry": False, "failed": False}, TypeError),
        ({"service": "api", "timestamp": True, "is_retry": False, "failed": False}, TypeError),
        ({"service": "api", "timestamp": -1, "is_retry": False, "failed": False}, ValueError),
        ({"service": "api", "timestamp": math.nan, "is_retry": False, "failed": False}, ValueError),
        ({"service": "api", "timestamp": 0, "is_retry": 1, "failed": False}, TypeError),
        ({"service": "api", "timestamp": 0, "is_retry": False, "failed": "no"}, TypeError),
    ],
)
def test_parse_attempt_rejects_malformed_records(record, error):
    with pytest.raises(error):
        parse_attempt(record)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"service": " ", "max_retry_ratio": 0.1, "max_error_ratio": 0.1}, ValueError),
        ({"service": "api", "max_retry_ratio": -0.1, "max_error_ratio": 0.1}, ValueError),
        ({"service": "api", "max_retry_ratio": 0.1, "max_error_ratio": 1.1}, ValueError),
        ({"service": "api", "max_retry_ratio": math.inf, "max_error_ratio": 0.1}, ValueError),
        ({"service": "api", "max_retry_ratio": False, "max_error_ratio": 0.1}, TypeError),
        ({"service": "api", "max_retry_ratio": 0.1, "max_error_ratio": 0.1, "min_attempts": 0}, ValueError),
        ({"service": "api", "max_retry_ratio": 0.1, "max_error_ratio": 0.1, "min_attempts": 1.0}, TypeError),
        ({"service": "api", "max_retry_ratio": 0.1, "max_error_ratio": 0.1, "min_attempts": True}, TypeError),
    ],
)
def test_error_budget_rejects_invalid_values(kwargs, error):
    with pytest.raises(error):
        ErrorBudget(**kwargs)


def test_error_budget_accepts_boundary_ratios():
    budget = ErrorBudget("api", 0, 1)
    assert (budget.max_retry_ratio, budget.max_error_ratio, budget.min_attempts) == (0, 1, 1)


@pytest.mark.parametrize("window_s, error", [(0, ValueError), (-1, ValueError), (math.inf, ValueError), ("5", TypeError)])
def test_evaluate_rejects_invalid_window(window_s, error):
    with pytest.raises(error):
        evaluate_retry_budget([], [], window_s=window_s)


def test_evaluate_rejects_duplicate_budgets():
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_retry_budget([], [ErrorBudget("api", 0.1, 0.1), ErrorBudget("api", 0.2, 0.2)], window_s=1)


def test_evaluate_rejects_non_budget_entries():
    with pytest.raises(TypeError):
        evaluate_retry_budget([], [{"service": "api"}], window_s=1)


def test_evaluate_rejects_attempt_for_unknown_service():
    with pytest.raises(ValueError, match="no budget"):
        evaluate_retry_budget([_attempt("ghost", 0)], [ErrorBudget("api", 0.1, 0.1)], window_s=1)


def test_evaluate_rejects_malformed_record_in_stream():
    with pytest.raises(ValueError, match="missing"):
        evaluate_retry_budget([{"service": "api"}], [ErrorBudget("api", 0.1, 0.1)], window_s=1)
