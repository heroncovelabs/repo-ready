import math

import pytest

from repo_ready.d28f_retry_budget_097 import (
    CircuitState,
    CircuitTransition,
    RequestRecord,
    RetryBudgetError,
    ServiceBudget,
    ServiceStatus,
    evaluate_budgets,
    parse_records,
    replay_transitions,
)


def _rec(service, timestamp, is_retry=False):
    return RequestRecord(service=service, timestamp=timestamp, is_retry=is_retry)


# --- ServiceBudget -----------------------------------------------------------


def test_budget_accepts_boundary_ratios():
    assert ServiceBudget("api", 0.0).max_retry_ratio == 0.0
    assert ServiceBudget("api", 1).max_retry_ratio == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"service": "", "max_retry_ratio": 0.5},
        {"service": "   ", "max_retry_ratio": 0.5},
        {"service": 3, "max_retry_ratio": 0.5},
        {"service": "api", "max_retry_ratio": -0.01},
        {"service": "api", "max_retry_ratio": 1.01},
        {"service": "api", "max_retry_ratio": math.nan},
        {"service": "api", "max_retry_ratio": True},
        {"service": "api", "max_retry_ratio": "0.5"},
        {"service": "api", "max_retry_ratio": 0.5, "min_requests": 0},
        {"service": "api", "max_retry_ratio": 0.5, "min_requests": 1.5},
        {"service": "api", "max_retry_ratio": 0.5, "min_requests": True},
    ],
)
def test_budget_rejects_invalid_values(kwargs):
    with pytest.raises(RetryBudgetError):
        ServiceBudget(**kwargs)


def test_budget_ratio_must_strictly_exceed():
    budget = ServiceBudget("api", 0.5, min_requests=2)
    assert not budget.is_exceeded(1, 1)
    assert not budget.is_exceeded(2, 1)
    assert budget.is_exceeded(3, 2)


# --- RequestRecord / parse_records ------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"service": "", "timestamp": 1.0, "is_retry": False},
        {"service": "api", "timestamp": math.inf, "is_retry": False},
        {"service": "api", "timestamp": "1", "is_retry": False},
        {"service": "api", "timestamp": False, "is_retry": False},
        {"service": "api", "timestamp": 1.0, "is_retry": 1},
    ],
)
def test_record_rejects_invalid_values(kwargs):
    with pytest.raises(RetryBudgetError):
        RequestRecord(**kwargs)


def test_parse_records_builds_records_in_input_order():
    raw = [
        {"service": "b", "timestamp": 2, "is_retry": True},
        {"service": "a", "timestamp": 1.5, "is_retry": False, "extra": "ignored"},
    ]
    assert parse_records(raw) == (_rec("b", 2, True), _rec("a", 1.5, False))


def test_parse_records_empty():
    assert parse_records([]) == ()


def test_parse_records_rejects_non_mapping():
    with pytest.raises(RetryBudgetError, match="record 0 must be a mapping"):
        parse_records([("api", 1.0, False)])


def test_parse_records_reports_missing_keys():
    with pytest.raises(RetryBudgetError, match="record 1 is missing is_retry, timestamp"):
        parse_records([{"service": "a", "timestamp": 1, "is_retry": False}, {"service": "a"}])


def test_parse_records_prefixes_field_errors_with_index():
    with pytest.raises(RetryBudgetError, match="record 0: is_retry must be a boolean"):
        parse_records([{"service": "a", "timestamp": 1, "is_retry": "yes"}])


# --- evaluate_budgets --------------------------------------------------------


def test_evaluate_empty_records_reports_closed_zero_status():
    statuses = evaluate_budgets([], [ServiceBudget("api", 0.2)], window_s=10, now=0)
    assert statuses == (ServiceStatus("api", 0, 0, 0.0, CircuitState.CLOSED),)


def test_evaluate_no_budgets_and_no_records():
    assert evaluate_budgets([], [], window_s=1, now=0) == ()


def test_evaluate_counts_window_and_sorts_services():
    budgets = [ServiceBudget("zeta", 0.5), ServiceBudget("alpha", 0.25)]
    records = [
        _rec("zeta", 1, True),
        _rec("alpha", 5, True),
        _rec("alpha", 6, False),
        _rec("zeta", 9, True),
        _rec("zeta", 10, False),
    ]
    statuses = evaluate_budgets(records, budgets, window_s=10, now=10)
    assert statuses == (
        ServiceStatus("alpha", 2, 1, 0.5, CircuitState.OPEN),
        ServiceStatus("zeta", 3, 2, 2 / 3, CircuitState.OPEN),
    )


def test_evaluate_window_excludes_lower_bound_and_future():
    records = [_rec("api", 0, True), _rec("api", 5, False), _rec("api", 11, True)]
    (status,) = evaluate_budgets(records, [ServiceBudget("api", 0.0)], window_s=10, now=10)
    assert (status.requests, status.retries, status.state) == (1, 0, CircuitState.CLOSED)


def test_evaluate_respects_min_requests():
    records = [_rec("api", 1, True), _rec("api", 2, True)]
    (status,) = evaluate_budgets(
        records, [ServiceBudget("api", 0.1, min_requests=3)], window_s=5, now=2
    )
    assert status.retry_ratio == 1.0
    assert status.state is CircuitState.CLOSED


def test_evaluate_is_independent_of_input_order():
    budgets = [ServiceBudget("a", 0.5), ServiceBudget("b", 0.5)]
    records = [_rec("a", 1, True), _rec("b", 2), _rec("a", 3), _rec("b", 3, True)]
    forward = evaluate_budgets(records, budgets, window_s=5, now=3)
    backward = evaluate_budgets(reversed(records), list(reversed(budgets)), window_s=5, now=3)
    assert forward == backward


@pytest.mark.parametrize("window_s", [0, -1, math.nan, math.inf, True, "5"])
def test_evaluate_rejects_invalid_window(window_s):
    with pytest.raises(RetryBudgetError, match="window_s"):
        evaluate_budgets([], [], window_s=window_s, now=0)


@pytest.mark.parametrize("now", [math.nan, None, True])
def test_evaluate_rejects_invalid_now(now):
    with pytest.raises(RetryBudgetError, match="now"):
        evaluate_budgets([], [], window_s=1, now=now)


def test_rejects_record_for_unknown_service():
    with pytest.raises(RetryBudgetError, match="no budget for service 'other'"):
        evaluate_budgets([_rec("other", 1)], [ServiceBudget("api", 0.5)], window_s=1, now=1)


def test_rejects_duplicate_budgets():
    with pytest.raises(RetryBudgetError, match="duplicate budget"):
        replay_transitions([], [ServiceBudget("api", 0.5), ServiceBudget("api", 0.1)], window_s=1)


def test_rejects_non_record_and_non_budget_items():
    with pytest.raises(RetryBudgetError, match="RequestRecord"):
        replay_transitions([{"service": "api"}], [ServiceBudget("api", 0.5)], window_s=1)
    with pytest.raises(RetryBudgetError, match="ServiceBudget"):
        replay_transitions([], [("api", 0.5)], window_s=1)


# --- replay_transitions ------------------------------------------------------


def test_replay_empty_records_has_no_transitions():
    assert replay_transitions([], [ServiceBudget("api", 0.5)], window_s=10) == ()


def test_replay_opens_and_closes_circuit():
    budget = ServiceBudget("api", 0.5, min_requests=2)
    records = [
        _rec("api", 0, True),  # 1 request: below min_requests
        _rec("api", 1, True),  # 2/2 retries -> open
        _rec("api", 2, False),  # 2/3 still open
        _rec("api", 3, False),  # 2/4 == budget -> close
    ]
    assert replay_transitions(records, [budget], window_s=10) == (
        CircuitTransition("api", 1, CircuitState.OPEN, 2, 2, 1.0),
        CircuitTransition("api", 3, CircuitState.CLOSED, 4, 2, 0.5),
    )


def test_replay_window_slides_old_retries_out():
    budget = ServiceBudget("api", 0.4)
    records = [_rec("api", 0, True), _rec("api", 5, False), _rec("api", 10, False)]
    # At t=10 the window is (0, 10]: the retry at t=0 has expired.
    assert replay_transitions(records, [budget], window_s=10) == (
        CircuitTransition("api", 0, CircuitState.OPEN, 1, 1, 1.0),
        CircuitTransition("api", 10, CircuitState.CLOSED, 2, 0, 0.0),
    )


def test_replay_services_are_independent():
    budgets = [ServiceBudget("a", 0.0), ServiceBudget("b", 0.0)]
    records = [_rec("a", 1, True), _rec("b", 2, False)]
    assert replay_transitions(records, budgets, window_s=5) == (
        CircuitTransition("a", 1, CircuitState.OPEN, 1, 1, 1.0),
    )


def test_replay_orders_ties_by_service_then_input_position():
    budgets = [ServiceBudget("a", 0.0), ServiceBudget("b", 0.0)]
    records = [_rec("b", 1, True), _rec("a", 1, True), _rec("a", 1, False)]
    transitions = replay_transitions(records, budgets, window_s=5)
    # "a" sorts before "b"; within "a" the retry listed first opens the circuit.
    assert [(t.service, t.requests) for t in transitions] == [("a", 1), ("b", 1)]


def test_replay_sorts_unordered_input_by_timestamp():
    budget = ServiceBudget("api", 0.5)
    ordered = [_rec("api", 1, False), _rec("api", 2, True), _rec("api", 3, True)]
    shuffled = [ordered[2], ordered[0], ordered[1]]
    assert replay_transitions(shuffled, [budget], window_s=10) == replay_transitions(
        ordered, [budget], window_s=10
    )
    assert replay_transitions(ordered, [budget], window_s=10) == (
        CircuitTransition("api", 3, CircuitState.OPEN, 3, 2, 2 / 3),
    )


def test_replay_full_budget_never_opens():
    records = [_rec("api", t, True) for t in range(5)]
    assert replay_transitions(records, [ServiceBudget("api", 1.0)], window_s=3) == ()


def test_replay_accepts_generators():
    records = (_rec("api", t, True) for t in range(2))
    budgets = (b for b in [ServiceBudget("api", 0.5)])
    assert len(replay_transitions(records, budgets, window_s=1)) == 1


def test_replay_rejects_invalid_window():
    with pytest.raises(RetryBudgetError, match="window_s must be positive"):
        replay_transitions([], [], window_s=0)
