from __future__ import annotations

import math

import pytest

from repo_ready.d30b_retry_budget_077 import (
    BudgetPolicy,
    CircuitTransition,
    RequestRecord,
    RetryBudgetError,
    ServiceStatus,
    evaluate,
    parse_record,
)


def rec(service: str, timestamp: int, is_retry: bool = False) -> RequestRecord:
    return RequestRecord(service, timestamp, is_retry)


def test_empty_inputs() -> None:
    report = evaluate([], [])
    assert report.now == 0
    assert report.transitions == ()
    assert report.statuses == ()


def test_policy_without_records_is_closed_and_empty() -> None:
    report = evaluate([], [BudgetPolicy("api", 10, 0.5)], now=7)
    assert report.now == 7
    assert report.statuses == (ServiceStatus("api", 0, 0, 0.0, False, None),)


def test_within_budget_stays_closed() -> None:
    policy = BudgetPolicy("api", 60, 0.5)
    records = [rec("api", 1), rec("api", 2, True), rec("api", 3)]
    report = evaluate(records, [policy])
    assert report.now == 3
    assert report.transitions == ()
    status = report.statuses[0]
    assert (status.total, status.retries, status.circuit_open) == (3, 1, False)
    assert math.isclose(status.ratio, 1 / 3)


def test_ratio_exactly_at_budget_does_not_open() -> None:
    policy = BudgetPolicy("api", 100, 0.3)
    records = [rec("api", t, t >= 7) for t in range(10)]
    report = evaluate(records, [policy])
    assert report.transitions == ()
    assert (report.statuses[0].total, report.statuses[0].retries) == (10, 3)


def test_ratio_over_budget_opens() -> None:
    policy = BudgetPolicy("api", 100, 0.3)
    records = [rec("api", t, t < 4) for t in range(10)]
    report = evaluate(records, [policy])
    assert report.transitions == (CircuitTransition("api", 0, "open", 1, 1),)
    assert report.statuses[0].circuit_open is True
    assert report.statuses[0].opened_at == 0


def test_min_requests_delays_opening() -> None:
    policy = BudgetPolicy("api", 100, 0.5, min_requests=3)
    records = [rec("api", 1, True), rec("api", 2, True), rec("api", 3)]
    report = evaluate(records, [policy])
    assert report.transitions == (CircuitTransition("api", 3, "open", 3, 2),)


def test_window_slides_and_closes_circuit() -> None:
    policy = BudgetPolicy("api", 10, 0.4)
    records = [rec("api", 0, True), rec("api", 5), rec("api", 10)]
    report = evaluate(records, [policy])
    # At t=10 the record at t=0 has left the window (0 <= 10 - 10).
    assert report.transitions == (
        CircuitTransition("api", 0, "open", 1, 1),
        CircuitTransition("api", 10, "closed", 2, 0),
    )
    assert report.statuses[0] == ServiceStatus("api", 2, 0, 0.0, False, None)


def test_window_boundary_keeps_record_just_inside() -> None:
    policy = BudgetPolicy("api", 10, 0.5)
    records = [rec("api", 1, True), rec("api", 10, True)]
    report = evaluate(records, [policy], now=10)
    assert report.statuses[0].total == 2
    report = evaluate(records, [policy], now=11)
    assert report.statuses[0].total == 1


def test_cooldown_holds_circuit_open() -> None:
    policy = BudgetPolicy("api", 5, 0.5, cooldown_s=20)
    records = [rec("api", 0, True), rec("api", 10)]
    report = evaluate(records, [policy])
    assert report.transitions == (CircuitTransition("api", 0, "open", 1, 1),)
    assert report.statuses[0].circuit_open is True

    later = evaluate(records, [policy], now=20)
    assert later.transitions[-1] == CircuitTransition("api", 20, "closed", 0, 0)
    assert later.statuses[0].circuit_open is False


def test_now_evaluation_closes_when_window_empties() -> None:
    policy = BudgetPolicy("api", 5, 0.0)
    report = evaluate([rec("api", 0, True)], [policy], now=5)
    assert report.transitions == (
        CircuitTransition("api", 0, "open", 1, 1),
        CircuitTransition("api", 5, "closed", 0, 0),
    )


def test_zero_ratio_opens_on_any_retry_and_one_never_opens() -> None:
    records = [rec("api", 1), rec("api", 2, True)]
    strict = evaluate(records, [BudgetPolicy("api", 10, 0)])
    assert [t.state for t in strict.transitions] == ["open"]
    lenient = evaluate([rec("api", 1, True)], [BudgetPolicy("api", 10, 1)])
    assert lenient.transitions == ()


def test_reopens_after_closing() -> None:
    policy = BudgetPolicy("api", 2, 0.5)
    records = [rec("api", 0, True), rec("api", 5), rec("api", 10, True)]
    report = evaluate(records, [policy])
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (0, "open"),
        (5, "closed"),
        (10, "open"),
    ]


def test_same_timestamp_is_order_independent() -> None:
    policy = BudgetPolicy("api", 10, 0.5)
    a = [rec("api", 1), rec("api", 1, True), rec("api", 1, True), rec("api", 1)]
    b = list(reversed(a))
    assert evaluate(a, [policy]) == evaluate(b, [policy])
    assert evaluate(a, [policy]).transitions == ()


def test_multiple_services_sorted_deterministically() -> None:
    policies = [BudgetPolicy("zeta", 10, 0.0), BudgetPolicy("alpha", 10, 0.0)]
    records = [rec("zeta", 3, True), rec("alpha", 3, True), rec("alpha", 1)]
    report = evaluate(records, policies)
    assert [(t.timestamp, t.service) for t in report.transitions] == [
        (3, "alpha"),
        (3, "zeta"),
    ]
    assert [s.service for s in report.statuses] == ["alpha", "zeta"]
    shuffled = evaluate(list(reversed(records)), list(reversed(policies)))
    assert shuffled == report


def test_parse_record_happy_path() -> None:
    raw = {"service": "billing.v2", "timestamp": 0, "is_retry": True}
    assert parse_record(raw) == RequestRecord("billing.v2", 0, True)


@pytest.mark.parametrize(
    "raw",
    [
        {"service": "api", "timestamp": 1},
        {"service": "api", "timestamp": 1, "is_retry": False, "extra": 1},
        {"service": "", "timestamp": 1, "is_retry": False},
        {"service": "api\n", "timestamp": 1, "is_retry": False},
        {"service": " api", "timestamp": 1, "is_retry": False},
        {"service": "-api", "timestamp": 1, "is_retry": False},
        {"service": "a" * 65, "timestamp": 1, "is_retry": False},
        {"service": 5, "timestamp": 1, "is_retry": False},
        {"service": "api", "timestamp": -1, "is_retry": False},
        {"service": "api", "timestamp": 1.0, "is_retry": False},
        {"service": "api", "timestamp": "1", "is_retry": False},
        {"service": "api", "timestamp": True, "is_retry": False},
        {"service": "api", "timestamp": 1, "is_retry": 1},
        {"service": "api", "timestamp": 1, "is_retry": "yes"},
        {"service": "api", "timestamp": 1, "is_retry": None},
    ],
)
def test_parse_record_rejects_malformed(raw: dict[str, object]) -> None:
    with pytest.raises(RetryBudgetError):
        parse_record(raw)


def test_parse_record_rejects_non_mapping() -> None:
    with pytest.raises(RetryBudgetError):
        parse_record([("service", "api")])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_s": 0},
        {"window_s": -5},
        {"window_s": 1.5},
        {"window_s": True},
        {"max_retry_ratio": -0.01},
        {"max_retry_ratio": 1.01},
        {"max_retry_ratio": math.nan},
        {"max_retry_ratio": math.inf},
        {"max_retry_ratio": "0.5"},
        {"max_retry_ratio": True},
        {"min_requests": 0},
        {"min_requests": 2.0},
        {"cooldown_s": -1},
        {"cooldown_s": None},
        {"service": "bad name"},
    ],
)
def test_policy_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    params: dict[str, object] = {"service": "api", "window_s": 10, "max_retry_ratio": 0.5}
    params.update(kwargs)
    with pytest.raises(RetryBudgetError):
        BudgetPolicy(**params)  # type: ignore[arg-type]


def test_policy_accepts_boundaries() -> None:
    BudgetPolicy("a", 1, 0.0, min_requests=1, cooldown_s=0)
    BudgetPolicy("A" * 64, 1, 1.0)


def test_evaluate_rejects_duplicate_policies() -> None:
    with pytest.raises(RetryBudgetError, match="duplicate"):
        evaluate([], [BudgetPolicy("api", 10, 0.5), BudgetPolicy("api", 20, 0.1)])


def test_evaluate_rejects_record_without_policy() -> None:
    with pytest.raises(RetryBudgetError, match="no policy"):
        evaluate([rec("other", 1)], [BudgetPolicy("api", 10, 0.5)])


def test_evaluate_rejects_wrong_types() -> None:
    with pytest.raises(RetryBudgetError):
        evaluate([{"service": "api", "timestamp": 1, "is_retry": False}], [])  # type: ignore[list-item]
    with pytest.raises(RetryBudgetError):
        evaluate([], ["api"])  # type: ignore[list-item]


@pytest.mark.parametrize("now", [-1, 1.5, True, "5"])
def test_evaluate_rejects_invalid_now(now: object) -> None:
    with pytest.raises(RetryBudgetError):
        evaluate([], [], now=now)  # type: ignore[arg-type]


def test_evaluate_rejects_now_before_latest_record() -> None:
    with pytest.raises(RetryBudgetError, match="precedes"):
        evaluate([rec("api", 5)], [BudgetPolicy("api", 10, 0.5)], now=4)


def test_evaluate_accepts_generators() -> None:
    policies = (p for p in [BudgetPolicy("api", 10, 0.5)])
    records = (r for r in [rec("api", 1, True)])
    report = evaluate(records, policies)
    assert report.transitions == (CircuitTransition("api", 1, "open", 1, 1),)
