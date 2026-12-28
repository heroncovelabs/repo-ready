import math

import pytest

from repo_ready.d28f_retry_budget_077 import (
    RequestRecord,
    RetryBudget,
    RetryBudgetTracker,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service, timestamp, retry=False):
    return {"service": service, "timestamp": timestamp, "retry": retry}


BUDGET = RetryBudget(window_s=10, max_retry_ratio=0.5, min_requests=2)


def test_empty_records_produce_empty_report():
    report = evaluate_retry_budgets([], {"api": BUDGET})
    assert report.statuses == ()
    assert report.transitions == ()
    assert report.open_services == ()


def test_within_budget_stays_closed():
    report = evaluate_retry_budgets(
        [rec("api", 0), rec("api", 1, True), rec("api", 2)], {"api": BUDGET}
    )
    (status,) = report.statuses
    assert (status.requests, status.retries, status.state) == (3, 1, "closed")
    assert status.retry_ratio == pytest.approx(1 / 3)
    assert status.max_retry_ratio == 0.5
    assert report.transitions == ()


def test_ratio_equal_to_budget_does_not_open():
    report = evaluate_retry_budgets(
        [rec("api", 0), rec("api", 1, True)], {"api": BUDGET}
    )
    assert report.statuses[0].retry_ratio == 0.5
    assert report.statuses[0].state == "closed"


def test_min_requests_gates_opening():
    budget = RetryBudget(window_s=10, max_retry_ratio=0.0, min_requests=3)
    report = evaluate_retry_budgets(
        [rec("api", 0, True), rec("api", 1, True), rec("api", 2, True)],
        {"api": budget},
    )
    (transition,) = report.transitions
    assert transition.timestamp == 2.0
    assert (transition.from_state, transition.to_state) == ("closed", "open")
    assert (transition.requests, transition.retries) == (3, 3)
    assert transition.retry_ratio == 1.0
    assert report.open_services == ("api",)
    assert report.statuses[0].opened_at == 2.0


def test_window_expires_old_records_at_exact_boundary():
    budget = RetryBudget(window_s=5, max_retry_ratio=1.0)
    report = evaluate_retry_budgets(
        [rec("api", 0, True), rec("api", 4.9), rec("api", 5)], {"api": budget}
    )
    status = report.statuses[0]
    assert (status.requests, status.retries) == (2, 0)


def test_open_then_close_after_cooldown_and_recovery():
    budget = RetryBudget(window_s=4, max_retry_ratio=0.5, min_requests=2, cooldown_s=3)
    records = [
        rec("api", 0, True),
        rec("api", 1, True),  # opens: 2/2
        rec("api", 3),  # cooldown not elapsed
        rec("api", 4),  # window (0,4]: 1 retry of 3 -> within budget, cooldown met
    ]
    report = evaluate_retry_budgets(records, {"api": budget})
    assert [(t.timestamp, t.to_state) for t in report.transitions] == [
        (1.0, "open"),
        (4.0, "closed"),
    ]
    assert report.statuses[0].state == "closed"
    assert report.statuses[0].opened_at is None


def test_open_stays_open_while_over_budget_after_cooldown():
    budget = RetryBudget(window_s=100, max_retry_ratio=0.1, cooldown_s=0)
    report = evaluate_retry_budgets(
        [rec("api", 0, True), rec("api", 1), rec("api", 2, True)], {"api": budget}
    )
    assert [t.to_state for t in report.transitions] == ["open"]
    assert report.statuses[0].state == "open"


def test_ordering_is_deterministic_regardless_of_input_order():
    budgets = {"b": BUDGET, "a": BUDGET}
    records = [
        rec("b", 1, True),
        rec("a", 1, True),
        rec("b", 0, True),
        rec("a", 0, True),
    ]
    forward = evaluate_retry_budgets(records, budgets)
    backward = evaluate_retry_budgets(list(reversed(records)), budgets)
    assert forward == backward
    assert [s.service for s in forward.statuses] == ["a", "b"]
    assert [(t.service, t.timestamp) for t in forward.transitions] == [
        ("a", 1.0),
        ("b", 1.0),
    ]


def test_default_budget_applies_to_unlisted_services():
    report = evaluate_retry_budgets(
        [rec("x", 0, True)], {}, default=RetryBudget(window_s=1, max_retry_ratio=0)
    )
    assert report.open_services == ("x",)


def test_accepts_request_record_instances():
    report = evaluate_retry_budgets([RequestRecord("api", 0, False)], {"api": BUDGET})
    assert report.statuses[0].requests == 1


def test_tracker_incremental_usage():
    tracker = RetryBudgetTracker({"api": RetryBudget(window_s=10, max_retry_ratio=0)})
    assert tracker.record(RequestRecord("api", 0, False)) is None
    transition = tracker.record(RequestRecord("api", 1, True))
    assert transition is not None and transition.to_state == "open"
    assert tracker.status("api").state == "open"


def test_tracker_rejects_out_of_order_timestamps():
    tracker = RetryBudgetTracker({"api": BUDGET})
    tracker.record(RequestRecord("api", 5, False))
    with pytest.raises(ValueError, match="earlier"):
        tracker.record(RequestRecord("api", 4, False))


def test_tracker_status_errors():
    tracker = RetryBudgetTracker({"api": BUDGET})
    with pytest.raises(KeyError):
        tracker.status("api")
    with pytest.raises(ValueError):
        tracker.status("")
    with pytest.raises(TypeError):
        tracker.record(rec("api", 0))


def test_missing_budget_raises_key_error():
    with pytest.raises(KeyError, match="ghost"):
        evaluate_retry_budgets([rec("ghost", 0)], {"api": BUDGET})


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"window_s": 0, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": -1, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": math.inf, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": "10", "max_retry_ratio": 0.5}, TypeError),
        ({"window_s": True, "max_retry_ratio": 0.5}, TypeError),
        ({"window_s": 10, "max_retry_ratio": -0.1}, ValueError),
        ({"window_s": 10, "max_retry_ratio": 1.1}, ValueError),
        ({"window_s": 10, "max_retry_ratio": math.nan}, ValueError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 0}, ValueError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 1.5}, TypeError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "min_requests": True}, TypeError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "cooldown_s": -1}, ValueError),
    ],
)
def test_invalid_budget(kwargs, error):
    with pytest.raises(error):
        RetryBudget(**kwargs)


def test_budget_boundary_values_accepted():
    budget = RetryBudget(window_s=1e-9, max_retry_ratio=1, min_requests=1, cooldown_s=0)
    assert budget.max_retry_ratio == 1.0
    assert RetryBudget(window_s=1, max_retry_ratio=0).max_retry_ratio == 0.0


@pytest.mark.parametrize(
    "raw, error",
    [
        ({"service": "api", "timestamp": 0}, ValueError),
        ({"service": "api", "timestamp": 0, "retry": False, "extra": 1}, ValueError),
        ({"service": "", "timestamp": 0, "retry": False}, ValueError),
        ({"service": "  ", "timestamp": 0, "retry": False}, ValueError),
        ({"service": 1, "timestamp": 0, "retry": False}, ValueError),
        ({"service": "api", "timestamp": -1, "retry": False}, ValueError),
        ({"service": "api", "timestamp": math.nan, "retry": False}, ValueError),
        ({"service": "api", "timestamp": "0", "retry": False}, TypeError),
        ({"service": "api", "timestamp": 0, "retry": 1}, TypeError),
        (["api", 0, False], TypeError),
    ],
)
def test_parse_record_rejects_malformed(raw, error):
    with pytest.raises(error):
        parse_record(raw)


def test_malformed_record_error_names_index():
    with pytest.raises(ValueError, match="record 1"):
        evaluate_retry_budgets([rec("api", 0), {"service": "api"}], {"api": BUDGET})


@pytest.mark.parametrize("records", ["api", b"api", {"service": "api"}])
def test_records_must_be_iterable_of_records(records):
    with pytest.raises(TypeError):
        evaluate_retry_budgets(records, {"api": BUDGET})


def test_invalid_budgets_mapping():
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], [("api", BUDGET)])
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], {"api": 0.5})
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], {"": BUDGET})
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], {}, default=0.5)
