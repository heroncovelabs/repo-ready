import dataclasses
import math

import pytest

from repo_ready.d28f_retry_budget_017 import (
    CircuitTransition,
    RetryBudgetReport,
    RetryRecord,
    ServiceBudget,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service: str, timestamp: float, retry: bool = False) -> RetryRecord:
    return RetryRecord(service=service, timestamp=timestamp, retry=retry)


def test_empty_records_report_every_budgeted_service():
    reports = evaluate_retry_budgets(
        [], [ServiceBudget("b", 0.2), ServiceBudget("a", 0.1)], window_s=10
    )
    assert reports == (
        RetryBudgetReport("a", 0.1, 0, 0, 0.0, False, ()),
        RetryBudgetReport("b", 0.2, 0, 0, 0.0, False, ()),
    )
    assert all(report.within_budget for report in reports)


def test_no_budgets_and_no_records():
    assert evaluate_retry_budgets([], [], window_s=1) == ()


def test_circuit_opens_when_ratio_exceeds_budget():
    records = [rec("api", 0), rec("api", 1), rec("api", 2, retry=True)]
    (report,) = evaluate_retry_budgets(records, [ServiceBudget("api", 0.25)], window_s=10)
    assert report.requests == 3
    assert report.retries == 1
    assert report.retry_ratio == pytest.approx(1 / 3)
    assert report.circuit_open
    assert not report.within_budget
    assert report.transitions == (CircuitTransition(2, True, 3, 1, 1 / 3),)


def test_ratio_equal_to_budget_keeps_circuit_closed():
    records = [rec("api", t, retry=t == 0) for t in range(10)]
    (report,) = evaluate_retry_budgets(
        records, [ServiceBudget("api", 0.1, min_requests=10)], window_s=100
    )
    assert report.retry_ratio == 0.1
    assert not report.circuit_open
    assert report.within_budget
    assert report.transitions == ()


def test_min_requests_suppresses_opening_on_small_windows():
    records = [rec("api", 0, retry=True), rec("api", 1, retry=True), rec("api", 2)]
    (report,) = evaluate_retry_budgets(
        records, [ServiceBudget("api", 0.5, min_requests=3)], window_s=10
    )
    assert report.transitions == (CircuitTransition(2, True, 3, 2, 2 / 3),)


def test_circuit_closes_when_retries_slide_out_of_window():
    records = [rec("api", 0, retry=True), rec("api", 5), rec("api", 10), rec("api", 11)]
    (report,) = evaluate_retry_budgets(records, [ServiceBudget("api", 0.4)], window_s=10)
    # The window is (t - 10, t]: at t=10 the retry from t=0 has expired.
    assert report.transitions == (
        CircuitTransition(0, True, 1, 1, 1.0),
        CircuitTransition(10, False, 2, 0, 0.0),
    )
    assert report.requests == 3
    assert report.retries == 0
    assert not report.circuit_open


def test_window_boundary_is_exclusive_at_lower_edge():
    records = [rec("api", 0, retry=True), rec("api", 4.999), rec("api", 5)]
    (report,) = evaluate_retry_budgets(records, [ServiceBudget("api", 1.0)], window_s=5)
    assert (report.requests, report.retries) == (2, 0)


def test_zero_ratio_budget_opens_on_first_retry():
    records = [rec("api", 0), rec("api", 1, retry=True)]
    (report,) = evaluate_retry_budgets(records, [ServiceBudget("api", 0.0)], window_s=60)
    assert report.transitions == (CircuitTransition(1, True, 2, 1, 0.5),)


def test_full_ratio_budget_never_opens():
    records = [rec("api", t, retry=True) for t in range(5)]
    (report,) = evaluate_retry_budgets(records, [ServiceBudget("api", 1.0)], window_s=60)
    assert report.retry_ratio == 1.0
    assert not report.circuit_open
    assert report.within_budget


def test_services_are_tracked_independently_and_sorted():
    records = [
        rec("zeta", 0, retry=True),
        rec("alpha", 0),
        rec("alpha", 1, retry=True),
        rec("zeta", 1),
    ]
    budgets = [ServiceBudget("zeta", 0.9), ServiceBudget("alpha", 0.1)]
    reports = evaluate_retry_budgets(records, budgets, window_s=10)
    assert [r.service for r in reports] == ["alpha", "zeta"]
    assert reports[0].circuit_open
    assert not reports[1].circuit_open
    assert reports[1].transitions == (
        CircuitTransition(0, True, 1, 1, 1.0),
        CircuitTransition(1, False, 2, 1, 0.5),
    )


def test_result_is_independent_of_input_order():
    records = [
        rec("api", 3),
        rec("api", 1, retry=True),
        rec("api", 1),
        rec("api", 2, retry=True),
        rec("api", 1),
    ]
    budgets = [ServiceBudget("api", 0.3)]
    expected = evaluate_retry_budgets(records, budgets, window_s=10)
    assert evaluate_retry_budgets(list(reversed(records)), budgets, window_s=10) == expected
    assert evaluate_retry_budgets(sorted(records, key=repr), budgets, window_s=10) == expected


def test_same_timestamp_records_are_evaluated_together():
    # Evaluated one by one, the retry alone would briefly open the circuit.
    records = [rec("api", 1, retry=True), rec("api", 1), rec("api", 1)]
    (report,) = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5)], window_s=10)
    assert report.transitions == ()


def test_mapping_records_are_parsed():
    records = [
        {"service": "api", "timestamp": 0, "retry": False},
        {"service": "api", "timestamp": 1.5, "retry": True},
    ]
    (report,) = evaluate_retry_budgets(records, [ServiceBudget("api", 0.2)], window_s=10)
    assert report.transitions == (CircuitTransition(1.5, True, 2, 1, 0.5),)


def test_accepts_generators():
    records = (rec("api", t) for t in range(3))
    budgets = (b for b in [ServiceBudget("api", 0.5)])
    (report,) = evaluate_retry_budgets(records, budgets, window_s=10)
    assert report.requests == 3


def test_dataclasses_are_frozen():
    record = rec("api", 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.retry = True  # type: ignore[misc]


def test_parse_record_round_trip():
    assert parse_record({"service": "api", "timestamp": 2, "retry": True}) == rec("api", 2, True)


@pytest.mark.parametrize(
    ("raw", "error", "message"),
    [
        (["api", 0, False], TypeError, "must be a mapping"),
        ({"service": "api", "timestamp": 0}, ValueError, "missing keys: retry"),
        ({"service": "api", "timestamp": 0, "retry": False, "x": 1}, ValueError, "unknown keys: x"),
        ({"service": "", "timestamp": 0, "retry": False}, ValueError, "non-empty"),
        ({"service": 7, "timestamp": 0, "retry": False}, TypeError, "service must be a str"),
        ({"service": "api", "timestamp": "0", "retry": False}, TypeError, "timestamp"),
        ({"service": "api", "timestamp": True, "retry": False}, TypeError, "timestamp"),
        ({"service": "api", "timestamp": -1, "retry": False}, ValueError, "non-negative"),
        ({"service": "api", "timestamp": math.nan, "retry": False}, ValueError, "finite"),
        ({"service": "api", "timestamp": math.inf, "retry": False}, ValueError, "finite"),
        ({"service": "api", "timestamp": 0, "retry": 1}, TypeError, "retry must be a bool"),
    ],
)
def test_parse_record_rejects_malformed(raw, error, message):
    with pytest.raises(error, match=message):
        parse_record(raw)


def test_malformed_record_error_names_index():
    records = [rec("api", 0), {"service": "api", "timestamp": -5, "retry": False}]
    with pytest.raises(ValueError, match=r"^record 1: timestamp must be non-negative"):
        evaluate_retry_budgets(records, [ServiceBudget("api", 0.5)], window_s=10)


def test_non_mapping_record_error_names_index():
    with pytest.raises(TypeError, match=r"^record 0: record must be a mapping"):
        evaluate_retry_budgets([("api", 0, True)], [ServiceBudget("api", 0.5)], window_s=10)


def test_record_for_unbudgeted_service_is_rejected():
    with pytest.raises(ValueError, match=r"record 0: no budget for service 'db'"):
        evaluate_retry_budgets([rec("db", 0)], [ServiceBudget("api", 0.5)], window_s=10)


def test_duplicate_budget_is_rejected():
    budgets = [ServiceBudget("api", 0.5), ServiceBudget("api", 0.1)]
    with pytest.raises(ValueError, match="duplicate budget"):
        evaluate_retry_budgets([], budgets, window_s=10)


def test_non_budget_object_is_rejected():
    with pytest.raises(TypeError, match="must be a ServiceBudget"):
        evaluate_retry_budgets([], [{"service": "api"}], window_s=10)  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("window_s", "error"),
    [(0, ValueError), (-1, ValueError), (math.inf, ValueError), ("10", TypeError), (True, TypeError)],
)
def test_invalid_window_is_rejected(window_s, error):
    with pytest.raises(error, match="window_s"):
        evaluate_retry_budgets([], [], window_s=window_s)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"max_retry_ratio": -0.1}, ValueError, "non-negative"),
        ({"max_retry_ratio": 1.01}, ValueError, "at most 1"),
        ({"max_retry_ratio": math.nan}, ValueError, "finite"),
        ({"max_retry_ratio": "0.5"}, TypeError, "max_retry_ratio"),
        ({"max_retry_ratio": 0.5, "min_requests": 0}, ValueError, "at least 1"),
        ({"max_retry_ratio": 0.5, "min_requests": 2.0}, TypeError, "min_requests"),
        ({"max_retry_ratio": 0.5, "min_requests": True}, TypeError, "min_requests"),
    ],
)
def test_invalid_budget_is_rejected(kwargs, error, message):
    with pytest.raises(error, match=message):
        ServiceBudget("api", **kwargs)


def test_blank_service_name_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        ServiceBudget("   ", 0.5)
