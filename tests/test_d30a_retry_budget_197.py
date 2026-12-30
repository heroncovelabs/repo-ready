import math

import pytest

from repo_ready.d30a_retry_budget_197 import (
    CircuitState,
    CircuitTransition,
    RequestRecord,
    RetryBudgetPolicy,
    ServiceStatus,
    evaluate_retry_budget,
    parse_record,
)


def rec(service, timestamp, retried=False):
    return {"service": service, "timestamp": timestamp, "retried": retried}


POLICY = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=2, open_duration_s=5)


def test_empty_records_report_closed_policy_services():
    report = evaluate_retry_budget([], {"b": POLICY, "a": POLICY})
    assert report.transitions == ()
    assert [status.service for status in report.statuses] == ["a", "b"]
    assert report.statuses[0] == ServiceStatus(
        service="a",
        state=CircuitState.CLOSED,
        requests=0,
        retries=0,
        retry_ratio=0.0,
        rejected=0,
        opened_at=None,
    )


def test_empty_everything():
    report = evaluate_retry_budget([], {})
    assert report.statuses == ()
    assert report.transitions == ()


def test_ratio_below_budget_stays_closed():
    records = [rec("api", 0), rec("api", 1), rec("api", 2, True)]
    report = evaluate_retry_budget(records, {"api": POLICY})
    (status,) = report.statuses
    assert status.state is CircuitState.CLOSED
    assert (status.requests, status.retries) == (3, 1)
    assert status.retry_ratio == pytest.approx(1 / 3)
    assert report.transitions == ()


def test_ratio_exactly_at_budget_does_not_open():
    records = [rec("api", 0), rec("api", 1, True)]
    report = evaluate_retry_budget(records, {"api": POLICY})
    assert report.statuses[0].state is CircuitState.CLOSED
    assert report.statuses[0].retry_ratio == 0.5


def test_float_budget_boundary_is_exact():
    policy = RetryBudgetPolicy(window_s=100, max_retry_ratio=0.3, min_requests=10)
    records = [rec("api", t, t < 3) for t in range(10)]
    report = evaluate_retry_budget(records, {"api": policy})
    assert report.statuses[0].state is CircuitState.CLOSED


def test_ratio_above_budget_opens_circuit():
    records = [rec("api", 0, True), rec("api", 1, True)]
    report = evaluate_retry_budget(records, {"api": POLICY})
    assert report.transitions == (
        CircuitTransition(service="api", timestamp=1, state=CircuitState.OPEN, requests=2, retries=2),
    )
    status = report.statuses[0]
    assert status.state is CircuitState.OPEN
    assert status.opened_at == 1


def test_min_requests_guards_opening():
    report = evaluate_retry_budget([rec("api", 0, True)], {"api": POLICY})
    assert report.statuses[0].state is CircuitState.CLOSED
    assert report.statuses[0].retry_ratio == 1.0


def test_zero_budget_opens_on_first_retry():
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0, min_requests=1)
    report = evaluate_retry_budget([rec("api", 0), rec("api", 1, True)], {"api": policy})
    assert [t.timestamp for t in report.transitions] == [1]


def test_full_budget_never_opens():
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=1, min_requests=1)
    records = [rec("api", t, True) for t in range(5)]
    report = evaluate_retry_budget(records, {"api": policy})
    assert report.transitions == ()


def test_window_evicts_old_records_at_boundary():
    records = [rec("api", 0, True), rec("api", 10), rec("api", 11)]
    report = evaluate_retry_budget(records, {"api": POLICY})
    status = report.statuses[0]
    # The window is (t - 10, t], so the retry at t=0 is evicted at t=10.
    assert (status.requests, status.retries) == (2, 0)
    assert report.transitions == ()


def test_window_keeps_record_just_inside():
    records = [rec("api", 0, True), rec("api", 9, True)]
    report = evaluate_retry_budget(records, {"api": POLICY})
    assert report.transitions[0].timestamp == 9


def test_open_circuit_rejects_then_closes_after_duration():
    records = [
        rec("api", 0, True),
        rec("api", 1, True),  # opens at 1, closes at 6
        rec("api", 3),
        rec("api", 5, True),
        rec("api", 6),
    ]
    report = evaluate_retry_budget(records, {"api": POLICY})
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (1, CircuitState.OPEN),
        (6, CircuitState.CLOSED),
    ]
    status = report.statuses[0]
    assert status.state is CircuitState.CLOSED
    assert status.rejected == 2
    # Window was cleared on close; only the request at t=6 remains.
    assert (status.requests, status.retries) == (1, 0)


def test_now_closes_circuit_after_last_record():
    records = [rec("api", 0, True), rec("api", 1, True)]
    report = evaluate_retry_budget(records, {"api": POLICY}, now=6)
    assert report.statuses[0].state is CircuitState.CLOSED
    assert report.transitions[-1] == CircuitTransition(
        service="api", timestamp=6, state=CircuitState.CLOSED, requests=0, retries=0
    )


def test_now_before_close_keeps_circuit_open():
    records = [rec("api", 0, True), rec("api", 1, True)]
    report = evaluate_retry_budget(records, {"api": POLICY}, now=5)
    assert report.statuses[0].state is CircuitState.OPEN


def test_now_evicts_window():
    report = evaluate_retry_budget([rec("api", 0, True)], {"api": POLICY}, now=10)
    assert report.statuses[0].requests == 0


def test_circuit_can_reopen():
    records = [
        rec("api", 0, True),
        rec("api", 1, True),
        rec("api", 6, True),
        rec("api", 7, True),
    ]
    report = evaluate_retry_budget(records, {"api": POLICY})
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (1, CircuitState.OPEN),
        (6, CircuitState.CLOSED),
        (7, CircuitState.OPEN),
    ]


def test_services_are_independent_and_sorted():
    records = [
        rec("web", 0, True),
        rec("web", 1, True),
        rec("api", 0),
        rec("api", 1),
    ]
    report = evaluate_retry_budget(records, {"web": POLICY, "api": POLICY})
    assert [s.service for s in report.statuses] == ["api", "web"]
    assert [s.state for s in report.statuses] == [CircuitState.CLOSED, CircuitState.OPEN]


def test_transitions_ordered_by_time_then_service():
    records = [
        rec("zeta", 0, True),
        rec("zeta", 1, True),
        rec("alpha", 0, True),
        rec("alpha", 1, True),
        rec("mid", 0, True),
        rec("mid", 9, True),
    ]
    report = evaluate_retry_budget(records, {}, default_policy=POLICY)
    assert [(t.timestamp, t.service, t.state) for t in report.transitions] == [
        (1, "alpha", CircuitState.OPEN),
        (1, "zeta", CircuitState.OPEN),
        (6, "alpha", CircuitState.CLOSED),
        (6, "zeta", CircuitState.CLOSED),
        (9, "mid", CircuitState.OPEN),
    ]


def test_result_independent_of_input_order():
    records = [rec("api", 0, True), rec("api", 0), rec("web", 2, True), rec("api", 1, True)]
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=1)
    forward = evaluate_retry_budget(records, {}, default_policy=policy)
    backward = evaluate_retry_budget(list(reversed(records)), {}, default_policy=policy)
    assert forward == backward
    # Non-retries are processed first within a timestamp: 0/1 then 1/2, no open at t=0.
    assert [t.timestamp for t in forward.transitions if t.service == "api"] == [1]


def test_default_policy_applies_to_unknown_services():
    strict = RetryBudgetPolicy(window_s=10, max_retry_ratio=0, min_requests=1)
    report = evaluate_retry_budget(
        [rec("api", 0, True), rec("other", 0, True)], {"api": POLICY}, default_policy=strict
    )
    states = {s.service: s.state for s in report.statuses}
    assert states == {"api": CircuitState.CLOSED, "other": CircuitState.OPEN}


def test_unknown_service_without_default_raises():
    with pytest.raises(ValueError, match="no policy"):
        evaluate_retry_budget([rec("api", 0)], {})


def test_accepts_request_record_instances():
    record = RequestRecord(service="api", timestamp=0, retried=True)
    assert parse_record(record) is record
    report = evaluate_retry_budget([record, record], {"api": POLICY})
    assert report.statuses[0].state is CircuitState.OPEN


def test_parse_record_from_mapping():
    assert parse_record(rec("svc.v2_x-1", 3, True)) == RequestRecord("svc.v2_x-1", 3, True)


@pytest.mark.parametrize(
    "raw",
    [
        {"service": "api", "timestamp": 0},
        {"service": "api", "timestamp": 0, "retried": False, "extra": 1},
        {},
    ],
)
def test_parse_record_rejects_bad_keys(raw):
    with pytest.raises(ValueError, match="record keys"):
        parse_record(raw)


@pytest.mark.parametrize("raw", [None, ["api", 0, False], ("api", 0, False), "api"])
def test_parse_record_rejects_non_mapping(raw):
    with pytest.raises(TypeError):
        parse_record(raw)


@pytest.mark.parametrize("service", ["", " api", "api ", "api\n", "-api", "a/b", "a" * 129, "ápi"])
def test_rejects_malformed_service(service):
    with pytest.raises(ValueError, match="service"):
        RequestRecord(service=service, timestamp=0, retried=False)


@pytest.mark.parametrize("service", [None, 1, b"api"])
def test_rejects_non_str_service(service):
    with pytest.raises(TypeError, match="service"):
        RequestRecord(service=service, timestamp=0, retried=False)


@pytest.mark.parametrize("timestamp", [1.0, "1", None, True])
def test_rejects_non_int_timestamp(timestamp):
    with pytest.raises(TypeError, match="timestamp"):
        RequestRecord(service="api", timestamp=timestamp, retried=False)


def test_rejects_negative_timestamp():
    with pytest.raises(ValueError, match="timestamp"):
        RequestRecord(service="api", timestamp=-1, retried=False)


@pytest.mark.parametrize("retried", [0, 1, "yes", None])
def test_rejects_non_bool_retried(retried):
    with pytest.raises(TypeError, match="retried"):
        RequestRecord(service="api", timestamp=0, retried=retried)


@pytest.mark.parametrize("field", ["window_s", "min_requests", "open_duration_s"])
@pytest.mark.parametrize("value", [0, -1])
def test_policy_rejects_out_of_range_ints(field, value):
    kwargs = {"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 1, "open_duration_s": 5}
    kwargs[field] = value
    with pytest.raises(ValueError, match=field):
        RetryBudgetPolicy(**kwargs)


@pytest.mark.parametrize("field", ["window_s", "min_requests", "open_duration_s"])
@pytest.mark.parametrize("value", [1.5, "10", True, None])
def test_policy_rejects_non_int_fields(field, value):
    kwargs = {"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 1, "open_duration_s": 5}
    kwargs[field] = value
    with pytest.raises(TypeError, match=field):
        RetryBudgetPolicy(**kwargs)


@pytest.mark.parametrize("ratio", [-0.01, 1.01, math.nan, math.inf, -math.inf])
def test_policy_rejects_out_of_range_ratio(ratio):
    with pytest.raises(ValueError, match="max_retry_ratio"):
        RetryBudgetPolicy(window_s=10, max_retry_ratio=ratio)


@pytest.mark.parametrize("ratio", ["0.5", None, True, False])
def test_policy_rejects_non_numeric_ratio(ratio):
    with pytest.raises(TypeError, match="max_retry_ratio"):
        RetryBudgetPolicy(window_s=10, max_retry_ratio=ratio)


def test_policy_accepts_boundary_ratios():
    assert RetryBudgetPolicy(window_s=1, max_retry_ratio=0).max_retry_ratio == 0
    assert RetryBudgetPolicy(window_s=1, max_retry_ratio=1.0).max_retry_ratio == 1.0


def test_rejects_bad_policies_mapping():
    with pytest.raises(TypeError, match="policies"):
        evaluate_retry_budget([], [("api", POLICY)])
    with pytest.raises(TypeError, match="RetryBudgetPolicy"):
        evaluate_retry_budget([], {"api": {"window_s": 10}})
    with pytest.raises(ValueError, match="service"):
        evaluate_retry_budget([], {"bad name": POLICY})
    with pytest.raises(TypeError, match="default_policy"):
        evaluate_retry_budget([], {}, default_policy={"window_s": 10})


@pytest.mark.parametrize("records", ["api", b"api", {"service": "api"}])
def test_rejects_non_record_iterables(records):
    with pytest.raises(TypeError, match="records"):
        evaluate_retry_budget(records, {"api": POLICY})


def test_malformed_record_in_list_raises():
    with pytest.raises(TypeError, match="retried"):
        evaluate_retry_budget([rec("api", 0), rec("api", 1, "true")], {"api": POLICY})


def test_now_validation():
    with pytest.raises(ValueError, match="now"):
        evaluate_retry_budget([rec("api", 5)], {"api": POLICY}, now=4)
    with pytest.raises(ValueError, match="now"):
        evaluate_retry_budget([], {"api": POLICY}, now=-1)
    with pytest.raises(TypeError, match="now"):
        evaluate_retry_budget([], {"api": POLICY}, now=1.0)


def test_accepts_generator_input():
    report = evaluate_retry_budget((rec("api", t) for t in range(3)), {"api": POLICY})
    assert report.statuses[0].requests == 3
