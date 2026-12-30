from __future__ import annotations

import math

import pytest

from repo_ready.d30a_retry_budget_177 import (
    STATE_CLOSED,
    STATE_OPEN,
    BudgetPolicy,
    CircuitTransition,
    RetryBudgetReport,
    RetryEvent,
    ServiceWindow,
    evaluate_retry_budgets,
    parse_events,
)


def ev(service: str, timestamp: float, is_retry: bool = False) -> RetryEvent:
    return RetryEvent(service=service, timestamp=timestamp, is_retry=is_retry)


POLICY = BudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=2)


# --- happy paths ---------------------------------------------------------


def test_empty_events_produce_empty_report() -> None:
    assert evaluate_retry_budgets([], {"api": POLICY}) == RetryBudgetReport((), ())


def test_circuit_opens_when_ratio_exceeds_budget() -> None:
    report = evaluate_retry_budgets(
        [ev("api", 0), ev("api", 1, True), ev("api", 2, True)],
        {"api": POLICY},
    )
    assert report.transitions == (
        CircuitTransition("api", 2, STATE_OPEN, requests=3, retries=2, ratio=2 / 3),
    )
    assert report.windows == (ServiceWindow("api", 3, 2, 2 / 3, STATE_OPEN),)


def test_ratio_equal_to_budget_stays_closed() -> None:
    report = evaluate_retry_budgets([ev("api", 0), ev("api", 1, True)], {"api": POLICY})
    assert report.transitions == ()
    assert report.windows == (ServiceWindow("api", 2, 1, 0.5, STATE_CLOSED),)


def test_decimal_budget_boundary_is_exact() -> None:
    policy = BudgetPolicy(window_s=100, max_retry_ratio=0.3, min_requests=1)
    events = [ev("api", i, i < 3) for i in range(10)]
    report = evaluate_retry_budgets(events, {"api": policy})
    assert report.windows[0].ratio == 0.3
    assert report.windows[0].state == STATE_CLOSED


def test_min_requests_suppresses_opening() -> None:
    report = evaluate_retry_budgets([ev("api", 0, True)], {"api": POLICY})
    assert report.transitions == ()
    assert report.windows[0].state == STATE_CLOSED
    assert report.windows[0].ratio == 1.0


def test_circuit_closes_after_retries_slide_out_of_window() -> None:
    events = [ev("api", 0, True), ev("api", 1, True), ev("api", 11), ev("api", 12)]
    report = evaluate_retry_budgets(events, {"api": POLICY})
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (1, STATE_OPEN),
        (11, STATE_CLOSED),
    ]
    assert report.windows == (ServiceWindow("api", 2, 0, 0.0, STATE_CLOSED),)


def test_window_excludes_event_exactly_window_s_old() -> None:
    policy = BudgetPolicy(window_s=10, max_retry_ratio=0.0, min_requests=1)
    report = evaluate_retry_budgets([ev("api", 0, True), ev("api", 10)], {"api": policy})
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (0, STATE_OPEN),
        (10, STATE_CLOSED),
    ]
    assert report.windows[0].requests == 1


def test_event_just_inside_window_is_kept() -> None:
    policy = BudgetPolicy(window_s=10, max_retry_ratio=0.0, min_requests=1)
    report = evaluate_retry_budgets([ev("api", 0, True), ev("api", 9.5)], {"api": policy})
    assert report.windows[0] == ServiceWindow("api", 2, 1, 0.5, STATE_OPEN)


def test_per_service_policies_are_independent() -> None:
    policies = {
        "api": BudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=1),
        "db": BudgetPolicy(window_s=10, max_retry_ratio=0.9, min_requests=1),
    }
    events = [ev("api", 0), ev("api", 1, True), ev("api", 2, True), ev("db", 0), ev("db", 1, True)]
    report = evaluate_retry_budgets(events, policies)
    assert [(t.service, t.state) for t in report.transitions] == [("api", STATE_OPEN)]
    assert [(w.service, w.state) for w in report.windows] == [
        ("api", STATE_OPEN),
        ("db", STATE_CLOSED),
    ]


def test_default_policy_covers_unknown_services() -> None:
    default = BudgetPolicy(window_s=5, max_retry_ratio=0.0)
    report = evaluate_retry_budgets([ev("cache", 3, True)], {}, default_policy=default)
    assert report.transitions == (CircuitTransition("cache", 3, STATE_OPEN, 1, 1, 1.0),)


def test_explicit_policy_wins_over_default() -> None:
    default = BudgetPolicy(window_s=5, max_retry_ratio=0.0)
    report = evaluate_retry_budgets([ev("api", 0, True)], {"api": POLICY}, default)
    assert report.transitions == ()


def test_parse_events_round_trip() -> None:
    records = [
        {"service": "api", "timestamp": 1, "retry": False},
        {"service": "api", "timestamp": 2.5, "retry": True},
    ]
    assert parse_events(records) == [ev("api", 1), ev("api", 2.5, True)]
    assert parse_events([]) == []


# --- deterministic ordering ----------------------------------------------


def test_unsorted_input_is_replayed_in_timestamp_order() -> None:
    events = [ev("api", 12), ev("api", 1, True), ev("api", 11), ev("api", 0, True)]
    sorted_events = sorted(events, key=lambda e: e.timestamp)
    assert evaluate_retry_budgets(events, {"api": POLICY}) == evaluate_retry_budgets(
        sorted_events, {"api": POLICY}
    )


def test_ties_order_by_service_then_input_order() -> None:
    policy = BudgetPolicy(window_s=10, max_retry_ratio=0.0, min_requests=1)
    events = [ev("zeta", 5, True), ev("alpha", 5, True), ev("mid", 5, True)]
    report = evaluate_retry_budgets(events, {}, policy)
    assert [t.service for t in report.transitions] == ["alpha", "mid", "zeta"]
    assert [w.service for w in report.windows] == ["alpha", "mid", "zeta"]


def test_same_service_same_timestamp_keeps_input_order() -> None:
    policy = BudgetPolicy(window_s=10, max_retry_ratio=0.0, min_requests=1)
    first = evaluate_retry_budgets([ev("api", 5, True), ev("api", 5)], {"api": policy})
    second = evaluate_retry_budgets([ev("api", 5), ev("api", 5, True)], {"api": policy})
    assert [t.state for t in first.transitions] == [STATE_OPEN]
    assert [t.state for t in second.transitions] == [STATE_OPEN]
    assert first.transitions[0].requests == 1
    assert second.transitions[0].requests == 2


def test_generator_input_is_accepted() -> None:
    report = evaluate_retry_budgets((ev("api", t) for t in range(3)), {"api": POLICY})
    assert report.windows == (ServiceWindow("api", 3, 0, 0.0, STATE_CLOSED),)


# --- invalid input -------------------------------------------------------


@pytest.mark.parametrize(
    "service",
    ["", "API", "-api", "api-", "a b", "api\n", "a" * 65, "ap/i", "é"],
)
def test_rejects_malformed_service_names(service: str) -> None:
    with pytest.raises(ValueError):
        ev(service, 0)


def test_accepts_boundary_service_names() -> None:
    assert ev("a", 0).service == "a"
    assert ev("a" * 64, 0).service == "a" * 64
    assert ev("svc.v1_x-2", 0).service == "svc.v1_x-2"


@pytest.mark.parametrize("service", [None, 1, b"api"])
def test_rejects_non_string_service(service: object) -> None:
    with pytest.raises(TypeError):
        RetryEvent(service=service, timestamp=0, is_retry=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("timestamp", [-1, -0.001, math.inf, math.nan, -math.inf, 10**400])
def test_rejects_out_of_range_timestamps(timestamp: float) -> None:
    with pytest.raises(ValueError):
        ev("api", timestamp)


@pytest.mark.parametrize("timestamp", ["1", None, True])
def test_rejects_non_numeric_timestamps(timestamp: object) -> None:
    with pytest.raises(TypeError):
        RetryEvent(service="api", timestamp=timestamp, is_retry=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("is_retry", [0, 1, "true", None])
def test_rejects_non_bool_retry_flag(is_retry: object) -> None:
    with pytest.raises(TypeError):
        RetryEvent(service="api", timestamp=0, is_retry=is_retry)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"window_s": 0, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": -1, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": math.inf, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": math.nan, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": "10", "max_retry_ratio": 0.5}, TypeError),
        ({"window_s": True, "max_retry_ratio": 0.5}, TypeError),
        ({"window_s": 10, "max_retry_ratio": 1}, ValueError),
        ({"window_s": 10, "max_retry_ratio": -0.1}, ValueError),
        ({"window_s": 10, "max_retry_ratio": math.nan}, ValueError),
        ({"window_s": 10, "max_retry_ratio": False}, TypeError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 0}, ValueError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 1.0}, TypeError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "min_requests": True}, TypeError),
    ],
)
def test_rejects_invalid_policies(kwargs: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        BudgetPolicy(**kwargs)  # type: ignore[arg-type]


def test_accepts_boundary_policies() -> None:
    assert BudgetPolicy(window_s=0.001, max_retry_ratio=0.0, min_requests=1).max_retry_ratio == 0.0
    assert BudgetPolicy(window_s=1, max_retry_ratio=0.999).max_retry_ratio == 0.999


def test_rejects_event_without_policy() -> None:
    with pytest.raises(ValueError, match="no policy"):
        evaluate_retry_budgets([ev("api", 0)], {"db": POLICY})


def test_rejects_non_event_items() -> None:
    with pytest.raises(TypeError, match="event 1"):
        evaluate_retry_budgets([ev("api", 0), {"service": "api"}], {"api": POLICY})  # type: ignore[list-item]


@pytest.mark.parametrize("events", ["api", b"api", {"api": 1}])
def test_rejects_non_iterable_event_containers(events: object) -> None:
    with pytest.raises(TypeError):
        evaluate_retry_budgets(events, {"api": POLICY})  # type: ignore[arg-type]


def test_rejects_invalid_policy_mappings() -> None:
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], [("api", POLICY)])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], {"api": {"window_s": 10}})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], {"Bad Name": POLICY})
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], {}, default_policy={"window_s": 10})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "record",
    [
        {"service": "api", "timestamp": 0},
        {"service": "api", "timestamp": 0, "retry": False, "extra": 1},
        {},
    ],
)
def test_parse_events_rejects_wrong_keys(record: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="record 0"):
        parse_events([record])


@pytest.mark.parametrize(
    ("record", "error"),
    [
        ({"service": "api", "timestamp": "0", "retry": False}, TypeError),
        ({"service": "api", "timestamp": -1, "retry": False}, ValueError),
        ({"service": "API", "timestamp": 0, "retry": False}, ValueError),
        ({"service": "api", "timestamp": 0, "retry": "no"}, TypeError),
    ],
)
def test_parse_events_rejects_malformed_values(
    record: dict[str, object], error: type[Exception]
) -> None:
    good = {"service": "api", "timestamp": 0, "retry": False}
    with pytest.raises(error, match="record 1"):
        parse_events([good, record])


@pytest.mark.parametrize("records", [[None], [["api", 0, False]], "api", {"service": "api"}])
def test_parse_events_rejects_non_mapping_records(records: object) -> None:
    with pytest.raises(TypeError):
        parse_events(records)  # type: ignore[arg-type]
