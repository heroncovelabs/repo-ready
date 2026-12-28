from __future__ import annotations

import pytest

from repo_ready.d28f_retry_budget_057 import (
    BudgetPolicy,
    CircuitState,
    RequestRecord,
    RetryBudgetError,
    ServiceStatus,
    Transition,
    evaluate_retry_budgets,
)

CLOSED = CircuitState.CLOSED
OPEN = CircuitState.OPEN


def rec(service: str, timestamp: float, is_retry: bool = False) -> RequestRecord:
    return RequestRecord(service=service, timestamp=timestamp, is_retry=is_retry)


def test_empty_inputs_produce_empty_report() -> None:
    report = evaluate_retry_budgets([], [])
    assert report.statuses == ()
    assert report.transitions == ()
    assert report.open_services == ()


def test_service_without_records_is_closed_with_zero_ratio() -> None:
    report = evaluate_retry_budgets([BudgetPolicy("api", 10, 0.5)], [])
    assert report.statuses == (ServiceStatus("api", CLOSED, 0, 0, 0.0),)


def test_within_budget_stays_closed() -> None:
    policy = BudgetPolicy("api", 10, 0.5)
    records = [rec("api", 1), rec("api", 2, True), rec("api", 3)]
    report = evaluate_retry_budgets([policy], records)
    assert report.transitions == ()
    assert report.statuses == (ServiceStatus("api", CLOSED, 3, 1, 1 / 3),)


def test_ratio_equal_to_budget_does_not_open() -> None:
    policy = BudgetPolicy("api", 10, 0.5)
    report = evaluate_retry_budgets([policy], [rec("api", 1), rec("api", 2, True)])
    assert report.transitions == ()


def test_exceeding_budget_opens_circuit() -> None:
    policy = BudgetPolicy("api", 10, 0.5, min_requests=3)
    records = [rec("api", 1), rec("api", 2, True), rec("api", 3, True)]
    report = evaluate_retry_budgets([policy], records)
    assert report.transitions == (Transition("api", 3, CLOSED, OPEN, 3, 2, 2 / 3),)
    assert report.open_services == ("api",)


def test_min_requests_gates_opening() -> None:
    policy = BudgetPolicy("api", 10, 0.0, min_requests=3)
    report = evaluate_retry_budgets([policy], [rec("api", 1, True), rec("api", 2, True)])
    assert report.transitions == ()
    report = evaluate_retry_budgets(
        [policy], [rec("api", 1, True), rec("api", 2, True), rec("api", 3, True)]
    )
    assert [t.timestamp for t in report.transitions] == [3]


def test_window_excludes_records_at_exact_boundary() -> None:
    policy = BudgetPolicy("api", 5, 0.5)
    records = [rec("api", 0, True), rec("api", 5)]
    report = evaluate_retry_budgets([policy], records)
    # The retry at t=0 opens the circuit; at t=5 it has left the window (0, 5].
    assert report.transitions[0] == Transition("api", 0, CLOSED, OPEN, 1, 1, 1.0)
    assert report.transitions[1] == Transition("api", 5, OPEN, CLOSED, 1, 0, 0.0)
    assert report.statuses[0] == ServiceStatus("api", CLOSED, 1, 0, 0.0)


def test_record_just_inside_window_still_counts() -> None:
    policy = BudgetPolicy("api", 5, 0.4, min_requests=2)
    records = [rec("api", 0.5, True), rec("api", 5)]
    report = evaluate_retry_budgets([policy], records)
    assert report.transitions == (Transition("api", 5, CLOSED, OPEN, 2, 1, 0.5),)


def test_cooldown_delays_closing() -> None:
    policy = BudgetPolicy("api", 2, 0.5, cooldown_s=10)
    records = [rec("api", 0, True), rec("api", 5), rec("api", 9.5), rec("api", 10)]
    report = evaluate_retry_budgets([policy], records)
    assert [(t.timestamp, t.to_state) for t in report.transitions] == [
        (0, OPEN),
        (10, CLOSED),
    ]


def test_open_circuit_stays_open_while_over_budget() -> None:
    policy = BudgetPolicy("api", 100, 0.5)
    records = [rec("api", t, True) for t in range(5)]
    report = evaluate_retry_budgets([policy], records)
    assert len(report.transitions) == 1
    assert report.statuses[0].state is OPEN


def test_circuit_can_reopen() -> None:
    policy = BudgetPolicy("api", 1, 0.5)
    records = [rec("api", 0, True), rec("api", 1), rec("api", 2, True)]
    report = evaluate_retry_budgets([policy], records)
    assert [t.to_state for t in report.transitions] == [OPEN, CLOSED, OPEN]


def test_services_are_tracked_independently_and_sorted() -> None:
    policies = [BudgetPolicy("zeta", 10, 0.5), BudgetPolicy("alpha", 10, 0.5)]
    records = [rec("zeta", 1, True), rec("alpha", 1)]
    report = evaluate_retry_budgets(policies, records)
    assert [s.service for s in report.statuses] == ["alpha", "zeta"]
    assert report.open_services == ("zeta",)


def test_result_is_independent_of_input_order() -> None:
    policies = [BudgetPolicy("a", 3, 0.3, min_requests=2), BudgetPolicy("b", 2, 0.0)]
    records = [
        rec("a", 1),
        rec("a", 1, True),
        rec("b", 1),
        rec("b", 2, True),
        rec("a", 4),
        rec("a", 5),
        rec("b", 5),
    ]
    expected = evaluate_retry_budgets(policies, records)
    assert expected.transitions
    for shuffled in (list(reversed(records)), records[3:] + records[:3]):
        assert evaluate_retry_budgets(list(reversed(policies)), shuffled) == expected


def test_same_timestamp_orders_non_retries_first() -> None:
    policy = BudgetPolicy("api", 10, 0.5, min_requests=2)
    report = evaluate_retry_budgets([policy], [rec("api", 1, True), rec("api", 1)])
    assert report.transitions == ()


def test_accepts_mapping_records() -> None:
    policy = BudgetPolicy("api", 10, 0.0)
    report = evaluate_retry_budgets(
        [policy], [{"service": "api", "timestamp": 1, "is_retry": True}]
    )
    assert report.open_services == ("api",)


def test_zero_budget_opens_on_first_retry() -> None:
    policy = BudgetPolicy("api", 10, 0.0)
    report = evaluate_retry_budgets([policy], [rec("api", 1), rec("api", 2, True)])
    assert report.transitions == (Transition("api", 2, CLOSED, OPEN, 2, 1, 0.5),)


def test_full_budget_never_opens() -> None:
    policy = BudgetPolicy("api", 10, 1.0)
    report = evaluate_retry_budgets([policy], [rec("api", t, True) for t in range(3)])
    assert report.transitions == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"service": ""},
        {"service": "  "},
        {"service": 3},
        {"window_s": 0},
        {"window_s": -1},
        {"window_s": True},
        {"window_s": "10"},
        {"window_s": float("inf")},
        {"max_retry_ratio": -0.1},
        {"max_retry_ratio": 1.5},
        {"max_retry_ratio": float("nan")},
        {"min_requests": 0},
        {"min_requests": 1.5},
        {"min_requests": True},
        {"cooldown_s": -1},
    ],
)
def test_invalid_policy_raises(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {"service": "api", "window_s": 10, "max_retry_ratio": 0.5}
    base.update(kwargs)
    with pytest.raises(RetryBudgetError):
        BudgetPolicy(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "raw",
    [
        {"service": "api", "timestamp": 1},
        {"service": "api", "timestamp": 1, "is_retry": False, "extra": 1},
        {"service": "", "timestamp": 1, "is_retry": False},
        {"service": "api", "timestamp": -1, "is_retry": False},
        {"service": "api", "timestamp": "1", "is_retry": False},
        {"service": "api", "timestamp": float("nan"), "is_retry": False},
        {"service": "api", "timestamp": 1, "is_retry": 1},
        ["api", 1, False],
        None,
    ],
)
def test_malformed_records_raise(raw: object) -> None:
    with pytest.raises(RetryBudgetError):
        evaluate_retry_budgets([BudgetPolicy("api", 10, 0.5)], [raw])  # type: ignore[list-item]


def test_missing_fields_are_named_in_error() -> None:
    with pytest.raises(RetryBudgetError, match="is_retry, timestamp"):
        RequestRecord.from_mapping({"service": "api"})


def test_record_for_unknown_service_raises() -> None:
    with pytest.raises(RetryBudgetError, match="no policy"):
        evaluate_retry_budgets([BudgetPolicy("api", 10, 0.5)], [rec("db", 1)])


def test_duplicate_policy_raises() -> None:
    policies = [BudgetPolicy("api", 10, 0.5), BudgetPolicy("api", 5, 0.1)]
    with pytest.raises(RetryBudgetError, match="duplicate"):
        evaluate_retry_budgets(policies, [])


def test_non_policy_raises() -> None:
    with pytest.raises(RetryBudgetError):
        evaluate_retry_budgets([{"service": "api"}], [])  # type: ignore[list-item]


def test_retry_budget_error_is_value_error() -> None:
    assert issubclass(RetryBudgetError, ValueError)
