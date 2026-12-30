from __future__ import annotations

import itertools
import math

import pytest

from repo_ready.d30b_retry_budget_177 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RetryRecord,
    ServiceBudget,
    ServiceStatus,
    evaluate_retry_budgets,
    parse_record,
    parse_records,
)


def rec(service: str, timestamp: int, retry: bool = False) -> RetryRecord:
    return RetryRecord(service, timestamp, retry)


# --- happy paths -----------------------------------------------------------


def test_empty_inputs_produce_empty_report():
    report = evaluate_retry_budgets([], [], window_s=60)
    assert report.transitions == ()
    assert report.statuses == ()
    assert report.open_services == ()


def test_budget_without_records_is_closed_and_empty():
    report = evaluate_retry_budgets([], [ServiceBudget("api", 0.5)], window_s=10)
    assert report.statuses == (ServiceStatus("api", CLOSED, 0, 0, 0.0),)


def test_circuit_opens_when_ratio_exceeds_budget():
    records = [rec("api", 1), rec("api", 2, True), rec("api", 3, True)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5)], window_s=10)
    assert report.transitions == (CircuitTransition("api", 3, OPEN, 2, 3, 2 / 3),)
    assert report.open_services == ("api",)


def test_ratio_equal_to_budget_stays_closed():
    records = [rec("api", 1), rec("api", 2, True)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5)], window_s=10)
    assert report.transitions == ()
    assert report.statuses[0] == ServiceStatus("api", CLOSED, 1, 2, 0.5)


def test_float_boundary_is_exact():
    records = [rec("api", t, t < 3) for t in range(30)]
    report = evaluate_retry_budgets(
        records, [ServiceBudget("api", 0.1, min_requests=30)], window_s=100
    )
    assert report.transitions == ()


def test_min_requests_suppresses_opening():
    records = [rec("api", 1, True), rec("api", 2, True), rec("api", 3)]
    budgets = [ServiceBudget("api", 0.5, min_requests=3)]
    report = evaluate_retry_budgets(records, budgets, window_s=10)
    assert report.transitions == (CircuitTransition("api", 3, OPEN, 2, 3, 2 / 3),)


def test_circuit_closes_when_retries_leave_window():
    records = [rec("api", 0, True), rec("api", 5), rec("api", 10), rec("api", 11)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.4)], window_s=10)
    assert report.transitions == (
        CircuitTransition("api", 0, OPEN, 1, 1, 1.0),
        CircuitTransition("api", 10, CLOSED, 0, 2, 0.0),
    )
    assert report.statuses[0] == ServiceStatus("api", CLOSED, 0, 3, 0.0)


def test_window_boundary_excludes_record_exactly_window_old():
    records = [rec("api", 0, True), rec("api", 10)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.0)], window_s=10)
    assert report.transitions == (
        CircuitTransition("api", 0, OPEN, 1, 1, 1.0),
        CircuitTransition("api", 10, CLOSED, 0, 1, 0.0),
    )
    assert report.statuses[0] == ServiceStatus("api", CLOSED, 0, 1, 0.0)


def test_record_just_inside_window_counts():
    records = [rec("api", 0, True), rec("api", 9)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.0)], window_s=10)
    assert report.transitions == (CircuitTransition("api", 0, OPEN, 1, 1, 1.0),)
    assert report.statuses[0] == ServiceStatus("api", OPEN, 1, 2, 0.5)


def test_reopens_after_closing():
    records = [rec("api", 0, True), rec("api", 1), rec("api", 2, True)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.6)], window_s=1)
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (0, OPEN),
        (1, CLOSED),
        (2, OPEN),
    ]


def test_ratio_one_never_opens():
    records = [rec("api", t, True) for t in range(5)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 1)], window_s=60)
    assert report.transitions == ()
    assert report.statuses[0].ratio == 1.0


def test_services_are_tracked_independently_and_sorted():
    records = [rec("web", 1, True), rec("api", 1), rec("web", 2), rec("api", 2)]
    budgets = [ServiceBudget("web", 0.2), ServiceBudget("api", 0.2)]
    report = evaluate_retry_budgets(records, budgets, window_s=60)
    assert [s.service for s in report.statuses] == ["api", "web"]
    assert report.open_services == ("web",)
    assert report.statuses[0] == ServiceStatus("api", CLOSED, 0, 2, 0.0)


def test_result_is_independent_of_input_order():
    records = [
        rec("api", 1),
        rec("api", 1, True),
        rec("web", 1, True),
        rec("api", 2, True),
        rec("web", 3),
        rec("api", 4),
    ]
    budgets = [ServiceBudget("api", 0.5), ServiceBudget("web", 0.5)]
    expected = evaluate_retry_budgets(records, budgets, window_s=3)
    for perm in itertools.permutations(records):
        assert evaluate_retry_budgets(perm, list(reversed(budgets)), 3) == expected


def test_same_timestamp_ties_process_first_attempts_first():
    records = [rec("api", 5, True), rec("api", 5)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5)], window_s=1)
    assert report.transitions == ()


def test_accepts_generators():
    records = (rec("api", t) for t in range(3))
    budgets = (b for b in [ServiceBudget("api", 0.5)])
    report = evaluate_retry_budgets(records, budgets, window_s=2)
    assert report.statuses[0].total == 2


# --- parsing ---------------------------------------------------------------


def test_parse_record_happy_path():
    raw = {"service": "billing-v2", "timestamp": 0, "retry": True}
    assert parse_record(raw) == RetryRecord("billing-v2", 0, True)


def test_parse_records_preserves_order():
    raws = [
        {"service": "b", "timestamp": 2, "retry": False},
        {"service": "a", "timestamp": 1, "retry": True},
    ]
    assert parse_records(raws) == [rec("b", 2), rec("a", 1, True)]
    assert parse_records([]) == []


@pytest.mark.parametrize(
    "raw",
    [
        {"service": "api", "timestamp": 1},
        {"service": "api", "timestamp": 1, "retry": False, "extra": 1},
        {},
    ],
)
def test_parse_record_rejects_wrong_keys(raw):
    with pytest.raises(ValueError, match="malformed record"):
        parse_record(raw)


def test_parse_record_rejects_non_mapping():
    with pytest.raises(TypeError):
        parse_record([("service", "api")])  # type: ignore[arg-type]


def test_parse_records_reports_index():
    raws = [
        {"service": "api", "timestamp": 1, "retry": False},
        {"service": "api", "timestamp": -1, "retry": False},
    ]
    with pytest.raises(ValueError, match=r"^record 1: timestamp must be >= 0"):
        parse_records(raws)


def test_parse_records_reports_type_error_index():
    with pytest.raises(TypeError, match=r"^record 0: retry must be a bool"):
        parse_records([{"service": "api", "timestamp": 1, "retry": "yes"}])


# --- invalid input ---------------------------------------------------------


@pytest.mark.parametrize(
    "service",
    ["", "API", "-api", "api-", "api\n", " api", "a b", "a" * 65, "api/x", "ä"],
)
def test_invalid_service_names_rejected(service):
    with pytest.raises(ValueError, match="invalid service name"):
        RetryRecord(service, 0, False)
    with pytest.raises(ValueError, match="invalid service name"):
        ServiceBudget(service, 0.5)


def test_service_name_boundaries_accepted():
    assert RetryRecord("a", 0, False).service == "a"
    assert ServiceBudget("a" * 64, 0.5).service == "a" * 64
    assert RetryRecord("svc.v1_x-2", 0, False).service == "svc.v1_x-2"


def test_non_string_service_rejected():
    with pytest.raises(TypeError, match="service must be a str"):
        RetryRecord(5, 0, False)  # type: ignore[arg-type]


@pytest.mark.parametrize("timestamp", [1.0, "1", None, True])
def test_timestamp_type_rejected(timestamp):
    with pytest.raises(TypeError):
        RetryRecord("api", timestamp, False)


def test_negative_timestamp_rejected():
    with pytest.raises(ValueError):
        RetryRecord("api", -1, False)


@pytest.mark.parametrize("retry", [0, 1, "true", None])
def test_retry_flag_must_be_bool(retry):
    with pytest.raises(TypeError):
        RetryRecord("api", 0, retry)


@pytest.mark.parametrize("ratio", [-0.01, 1.01, math.nan, math.inf, -math.inf, 2])
def test_ratio_out_of_range_rejected(ratio):
    with pytest.raises(ValueError, match="max_retry_ratio"):
        ServiceBudget("api", ratio)


@pytest.mark.parametrize("ratio", [True, "0.5", None])
def test_ratio_type_rejected(ratio):
    with pytest.raises(TypeError):
        ServiceBudget("api", ratio)


@pytest.mark.parametrize("ratio", [0, 0.0, 1, 1.0])
def test_ratio_boundaries_accepted(ratio):
    assert ServiceBudget("api", ratio).max_retry_ratio == ratio


@pytest.mark.parametrize("min_requests", [0, -1])
def test_min_requests_below_one_rejected(min_requests):
    with pytest.raises(ValueError):
        ServiceBudget("api", 0.5, min_requests)


@pytest.mark.parametrize("min_requests", [1.0, True])
def test_min_requests_type_rejected(min_requests):
    with pytest.raises(TypeError):
        ServiceBudget("api", 0.5, min_requests)


@pytest.mark.parametrize("window_s", [0, -5])
def test_window_below_one_rejected(window_s):
    with pytest.raises(ValueError, match="window_s"):
        evaluate_retry_budgets([], [], window_s)


@pytest.mark.parametrize("window_s", [1.5, True, "10"])
def test_window_type_rejected(window_s):
    with pytest.raises(TypeError, match="window_s"):
        evaluate_retry_budgets([], [], window_s)


def test_duplicate_budget_rejected():
    budgets = [ServiceBudget("api", 0.5), ServiceBudget("api", 0.2)]
    with pytest.raises(ValueError, match="duplicate budget"):
        evaluate_retry_budgets([], budgets, 10)


def test_record_without_budget_rejected():
    with pytest.raises(ValueError, match="no budget"):
        evaluate_retry_budgets([rec("web", 0)], [ServiceBudget("api", 0.5)], 10)


def test_non_record_items_rejected():
    with pytest.raises(TypeError, match="RetryRecord"):
        evaluate_retry_budgets(
            [{"service": "api", "timestamp": 0, "retry": False}],  # type: ignore[list-item]
            [ServiceBudget("api", 0.5)],
            10,
        )


def test_non_budget_items_rejected():
    with pytest.raises(TypeError, match="ServiceBudget"):
        evaluate_retry_budgets([], [("api", 0.5)], 10)  # type: ignore[list-item]
