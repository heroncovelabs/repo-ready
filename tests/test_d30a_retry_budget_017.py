import math

import pytest

from repo_ready.d30a_retry_budget_017 import (
    CircuitTransition,
    RequestRecord,
    RetryBudgetPolicy,
    ServiceSnapshot,
    evaluate_retry_budget,
    parse_record,
    parse_records,
)


def rec(service: str, timestamp: int, is_retry: bool) -> RequestRecord:
    return RequestRecord(service=service, timestamp=timestamp, is_retry=is_retry)


POLICY = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=2, cooldown_s=5)


def test_empty_records_yield_closed_snapshots_for_configured_services():
    report = evaluate_retry_budget([], {"b": POLICY, "a": POLICY})
    assert report.transitions == ()
    assert report.services == (
        ServiceSnapshot("a", "closed", 0, 0, 0.0, None),
        ServiceSnapshot("b", "closed", 0, 0, 0.0, None),
    )


def test_empty_records_and_policies():
    report = evaluate_retry_budget([], {})
    assert report.transitions == ()
    assert report.services == ()


def test_opens_when_ratio_exceeds_budget():
    records = [rec("api", 1, False), rec("api", 2, True), rec("api", 3, True)]
    report = evaluate_retry_budget(records, {"api": POLICY})
    assert report.transitions == (CircuitTransition("api", 3, "open", 3, 2, 2 / 3),)
    assert report.services == (ServiceSnapshot("api", "open", 3, 2, 2 / 3, 3),)


def test_ratio_equal_to_budget_does_not_open():
    records = [rec("api", 1, False), rec("api", 2, True)]
    report = evaluate_retry_budget(records, {"api": POLICY})
    assert report.transitions == ()
    assert report.services[0].retry_ratio == 0.5


def test_min_requests_boundary():
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.0, min_requests=3)
    below = evaluate_retry_budget([rec("api", 1, True), rec("api", 2, True)], {"api": policy})
    assert below.transitions == ()
    at = evaluate_retry_budget(
        [rec("api", 1, True), rec("api", 2, True), rec("api", 3, True)], {"api": policy}
    )
    assert [t.timestamp for t in at.transitions] == [3]


def test_ratio_one_never_opens():
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=1)
    report = evaluate_retry_budget([rec("api", t, True) for t in range(5)], {"api": policy})
    assert report.transitions == ()
    assert report.services[0].retry_ratio == 1.0


def test_window_evicts_entries_at_exact_boundary():
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5)
    report = evaluate_retry_budget(
        [rec("api", 0, True), rec("api", 0, False), rec("api", 10, False)], {"api": policy}
    )
    # Entries at t=0 fall out of the (0, 10] window.
    assert report.services[0].requests == 1
    assert report.services[0].retries == 0


def test_window_keeps_entries_just_inside_boundary():
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5)
    report = evaluate_retry_budget([rec("api", 1, True), rec("api", 10, False)], {"api": policy})
    assert report.services[0].requests == 2
    assert report.services[0].retries == 1


def test_closes_only_after_cooldown_and_within_budget():
    records = [
        rec("api", 0, True),
        rec("api", 1, True),  # opens at t=1
        rec("api", 3, False),  # ratio 2/3, still over budget
        rec("api", 4, False),  # ratio 1/2 but cooldown not elapsed (3 < 5)
        rec("api", 6, False),  # cooldown elapsed (5 >= 5), ratio 2/5
    ]
    report = evaluate_retry_budget(records, {"api": POLICY})
    assert [(t.timestamp, t.state) for t in report.transitions] == [(1, "open"), (6, "closed")]
    assert report.services == (ServiceSnapshot("api", "closed", 5, 2, 0.4, None),)


def test_reopens_after_closing():
    policy = RetryBudgetPolicy(window_s=2, max_retry_ratio=0.5)
    records = [rec("api", 0, True), rec("api", 5, False), rec("api", 10, True)]
    report = evaluate_retry_budget(records, {"api": policy})
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (0, "open"),
        (5, "closed"),
        (10, "open"),
    ]


def test_ordering_is_deterministic_regardless_of_input_order():
    records = [
        rec("b", 2, True),
        rec("a", 1, True),
        rec("a", 2, True),
        rec("b", 1, True),
    ]
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=2)
    forward = evaluate_retry_budget(records, {"a": policy, "b": policy})
    backward = evaluate_retry_budget(list(reversed(records)), {"b": policy, "a": policy})
    assert forward == backward
    assert [(t.service, t.timestamp) for t in forward.transitions] == [("a", 2), ("b", 2)]
    assert [s.service for s in forward.services] == ["a", "b"]


def test_same_timestamp_keeps_input_order_within_service():
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.0, min_requests=1)
    report = evaluate_retry_budget(
        [rec("api", 1, False), rec("api", 1, True)], {"api": policy}
    )
    assert report.transitions[0].requests == 2


def test_services_are_independent():
    records = [rec("a", 1, True), rec("b", 1, False)]
    policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5)
    report = evaluate_retry_budget(records, {"a": policy, "b": policy})
    assert [t.service for t in report.transitions] == ["a"]
    assert [s.state for s in report.services] == ["open", "closed"]


def test_default_policy_applies_to_unknown_service():
    report = evaluate_retry_budget(
        [rec("new", 1, True)], {}, default_policy=RetryBudgetPolicy(1, 0.0)
    )
    assert report.services[0].service == "new"
    assert report.services[0].state == "open"


def test_unknown_service_without_default_raises():
    with pytest.raises(ValueError, match="no policy"):
        evaluate_retry_budget([rec("api", 1, False)], {})


def test_accepts_generator_input():
    report = evaluate_retry_budget((rec("api", t, False) for t in range(3)), {"api": POLICY})
    assert report.services[0].requests == 3


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"window_s": 0, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": -1, "max_retry_ratio": 0.5}, ValueError),
        ({"window_s": 1.5, "max_retry_ratio": 0.5}, TypeError),
        ({"window_s": True, "max_retry_ratio": 0.5}, TypeError),
        ({"window_s": "10", "max_retry_ratio": 0.5}, TypeError),
        ({"window_s": 10, "max_retry_ratio": -0.01}, ValueError),
        ({"window_s": 10, "max_retry_ratio": 1.01}, ValueError),
        ({"window_s": 10, "max_retry_ratio": math.nan}, ValueError),
        ({"window_s": 10, "max_retry_ratio": math.inf}, ValueError),
        ({"window_s": 10, "max_retry_ratio": "0.5"}, TypeError),
        ({"window_s": 10, "max_retry_ratio": False}, TypeError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 0}, ValueError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "min_requests": None}, TypeError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "cooldown_s": -1}, ValueError),
        ({"window_s": 10, "max_retry_ratio": 0.5, "cooldown_s": 1.0}, TypeError),
    ],
)
def test_policy_validation(kwargs, error):
    with pytest.raises(error):
        RetryBudgetPolicy(**kwargs)


def test_policy_boundaries_accepted():
    assert RetryBudgetPolicy(window_s=1, max_retry_ratio=0, min_requests=1, cooldown_s=0)
    assert RetryBudgetPolicy(window_s=1, max_retry_ratio=1.0)


@pytest.mark.parametrize(
    "service, timestamp, is_retry, error",
    [
        ("", 0, False, ValueError),
        ("API", 0, False, ValueError),
        ("-api", 0, False, ValueError),
        ("api\n", 0, False, ValueError),
        ("a b", 0, False, ValueError),
        ("a" * 65, 0, False, ValueError),
        (None, 0, False, TypeError),
        ("api", -1, False, ValueError),
        ("api", 1.0, False, TypeError),
        ("api", True, False, TypeError),
        ("api", "1", False, TypeError),
        ("api", 0, 1, TypeError),
        ("api", 0, "yes", TypeError),
    ],
)
def test_record_validation(service, timestamp, is_retry, error):
    with pytest.raises(error):
        RequestRecord(service=service, timestamp=timestamp, is_retry=is_retry)


def test_record_boundaries_accepted():
    assert rec("a" * 64, 0, True).timestamp == 0
    assert rec("svc.v2_api-1", 0, False).service == "svc.v2_api-1"


def test_parse_record_happy_path():
    assert parse_record({"service": "api", "timestamp": 3, "is_retry": True}) == rec(
        "api", 3, True
    )


@pytest.mark.parametrize(
    "raw, error, match",
    [
        ([], TypeError, "mapping"),
        ("service", TypeError, "mapping"),
        ({"service": "api", "timestamp": 1}, ValueError, "missing keys: is_retry"),
        (
            {"service": "api", "timestamp": 1, "is_retry": False, "extra": 1},
            ValueError,
            "unexpected",
        ),
        ({"service": "api", "timestamp": "1", "is_retry": False}, TypeError, "timestamp"),
    ],
)
def test_parse_record_rejects_malformed(raw, error, match):
    with pytest.raises(error, match=match):
        parse_record(raw)


def test_parse_records_reports_index():
    raw = [
        {"service": "api", "timestamp": 1, "is_retry": False},
        {"service": "api", "timestamp": -1, "is_retry": False},
    ]
    with pytest.raises(ValueError, match="record 1: timestamp"):
        parse_records(raw)


def test_parse_records_empty_and_happy():
    assert parse_records([]) == []
    assert parse_records([{"service": "a", "timestamp": 0, "is_retry": False}]) == [
        rec("a", 0, False)
    ]


@pytest.mark.parametrize("raw", ["abc", b"abc", {"service": "a"}])
def test_parse_records_rejects_non_list(raw):
    with pytest.raises(TypeError):
        parse_records(raw)


def test_evaluate_rejects_bad_arguments():
    with pytest.raises(TypeError):
        evaluate_retry_budget([], [("api", POLICY)])
    with pytest.raises(TypeError):
        evaluate_retry_budget([], {"api": {"window_s": 1}})
    with pytest.raises(ValueError):
        evaluate_retry_budget([], {"API": POLICY})
    with pytest.raises(TypeError):
        evaluate_retry_budget([], {}, default_policy={"window_s": 1})
    with pytest.raises(TypeError, match="record 0"):
        evaluate_retry_budget([{"service": "api", "timestamp": 1, "is_retry": False}], {})
    with pytest.raises(TypeError):
        evaluate_retry_budget("api", {})
