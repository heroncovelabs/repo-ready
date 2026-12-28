import math

import pytest

from repo_ready.d28d_retry_policy_005 import (
    DEFAULT_NON_IDEMPOTENT_STATUSES,
    DEFAULT_RETRYABLE_STATUSES,
    RetryDecision,
    RetryPolicy,
    RetryReason,
    RetryRequest,
    evaluate_records,
    evaluate_retry,
    parse_request,
)


def _record(request_id="r1", status=503, idempotent=True, attempt=1, budget=5.0):
    return {
        "request_id": request_id,
        "status": status,
        "idempotent": idempotent,
        "attempt": attempt,
        "remaining_budget_s": budget,
    }


def _decide(policy=None, **kwargs):
    defaults = {"status": 503, "idempotent": True, "attempt": 1, "remaining_budget_s": 5.0}
    defaults.update(kwargs)
    return evaluate_retry(policy or RetryPolicy(), RetryRequest(**defaults))


# --- happy paths -----------------------------------------------------------


def test_retryable_idempotent_request_is_retried_with_base_delay():
    decision = _decide(request_id="a")
    assert decision == RetryDecision("a", True, 0.1, RetryReason.RETRY)


def test_backoff_grows_exponentially_and_is_capped():
    policy = RetryPolicy(base_delay_s=1.0, multiplier=3.0, max_delay_s=5.0, max_attempts=10)
    assert [policy.backoff_delay(n) for n in range(1, 5)] == [1.0, 3.0, 5.0, 5.0]


def test_backoff_handles_huge_attempt_without_overflow():
    policy = RetryPolicy()
    assert policy.backoff_delay(10_000) == policy.max_delay_s


def test_zero_base_delay_always_zero():
    policy = RetryPolicy(base_delay_s=0.0, max_delay_s=0.0)
    assert policy.backoff_delay(10_000) == 0.0
    assert _decide(policy, remaining_budget_s=0.001).should_retry


@pytest.mark.parametrize("status", sorted(DEFAULT_NON_IDEMPOTENT_STATUSES))
def test_non_idempotent_retried_for_unprocessed_statuses(status):
    decision = _decide(status=status, idempotent=False)
    assert decision.should_retry
    assert decision.reason is RetryReason.RETRY


def test_custom_policy_statuses():
    policy = RetryPolicy(retryable_statuses=frozenset({418}), non_idempotent_statuses=frozenset())
    assert _decide(policy, status=418).should_retry
    assert _decide(policy, status=503).reason is RetryReason.STATUS_NOT_RETRYABLE


# --- refusals --------------------------------------------------------------


@pytest.mark.parametrize("status", [200, 301, 400, 404, 501])
def test_non_retryable_status(status):
    decision = _decide(status=status)
    assert decision == RetryDecision("", False, 0.0, RetryReason.STATUS_NOT_RETRYABLE)


@pytest.mark.parametrize("status", [500, 502, 504, 408])
def test_non_idempotent_not_retried_for_ambiguous_failures(status):
    decision = _decide(status=status, idempotent=False)
    assert decision.reason is RetryReason.NOT_IDEMPOTENT
    assert not decision.should_retry
    assert decision.delay_s == 0.0


def test_attempts_exhausted_at_boundary():
    policy = RetryPolicy(max_attempts=3)
    assert _decide(policy, attempt=2).should_retry
    assert _decide(policy, attempt=3).reason is RetryReason.ATTEMPTS_EXHAUSTED
    assert _decide(policy, attempt=4).reason is RetryReason.ATTEMPTS_EXHAUSTED


def test_single_attempt_policy_never_retries():
    assert _decide(RetryPolicy(max_attempts=1)).reason is RetryReason.ATTEMPTS_EXHAUSTED


def test_deadline_boundary_requires_delay_strictly_below_budget():
    policy = RetryPolicy(base_delay_s=1.0)
    assert _decide(policy, remaining_budget_s=1.0).reason is RetryReason.DEADLINE_EXCEEDED
    assert _decide(policy, remaining_budget_s=1.0001).should_retry
    assert _decide(policy, remaining_budget_s=0).reason is RetryReason.DEADLINE_EXCEEDED


def test_rule_precedence_status_before_idempotency_before_attempts():
    policy = RetryPolicy(max_attempts=1)
    assert _decide(policy, status=404, idempotent=False, remaining_budget_s=0).reason is (
        RetryReason.STATUS_NOT_RETRYABLE
    )
    assert _decide(policy, status=500, idempotent=False, remaining_budget_s=0).reason is (
        RetryReason.NOT_IDEMPOTENT
    )
    assert _decide(policy, status=500, remaining_budget_s=0).reason is (
        RetryReason.ATTEMPTS_EXHAUSTED
    )


# --- policy validation -----------------------------------------------------


def test_default_policy_values():
    policy = RetryPolicy()
    assert policy.retryable_statuses == DEFAULT_RETRYABLE_STATUSES
    assert policy.non_idempotent_statuses <= policy.retryable_statuses


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"retryable_statuses": {503}}, TypeError),
        ({"retryable_statuses": frozenset({"503"})}, TypeError),
        ({"retryable_statuses": frozenset({True})}, TypeError),
        ({"retryable_statuses": frozenset({99})}, ValueError),
        ({"retryable_statuses": frozenset({600})}, ValueError),
        ({"non_idempotent_statuses": frozenset({418})}, ValueError),
        ({"max_attempts": 0}, ValueError),
        ({"max_attempts": 2.0}, TypeError),
        ({"max_attempts": True}, TypeError),
        ({"base_delay_s": -0.1}, ValueError),
        ({"base_delay_s": "1"}, TypeError),
        ({"base_delay_s": math.nan}, ValueError),
        ({"multiplier": 0.5}, ValueError),
        ({"multiplier": math.inf}, ValueError),
        ({"max_delay_s": 0.05}, ValueError),
    ],
)
def test_invalid_policy(kwargs, error):
    with pytest.raises(error):
        RetryPolicy(**kwargs)


@pytest.mark.parametrize(("attempt", "error"), [(0, ValueError), (1.5, TypeError), (False, TypeError)])
def test_backoff_delay_rejects_invalid_attempt(attempt, error):
    with pytest.raises(error):
        RetryPolicy().backoff_delay(attempt)


# --- request validation ----------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"status": "503"}, TypeError),
        ({"status": 99}, ValueError),
        ({"status": 600}, ValueError),
        ({"idempotent": 1}, TypeError),
        ({"attempt": 0}, ValueError),
        ({"attempt": None}, TypeError),
        ({"remaining_budget_s": -1.0}, ValueError),
        ({"remaining_budget_s": math.inf}, ValueError),
        ({"remaining_budget_s": None}, TypeError),
        ({"request_id": 7}, TypeError),
    ],
)
def test_invalid_request(kwargs, error):
    with pytest.raises(error):
        _decide(**kwargs)


def test_evaluate_retry_rejects_wrong_argument_types():
    request = RetryRequest(503, True, 1, 1.0)
    with pytest.raises(TypeError):
        evaluate_retry(object(), request)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_retry(RetryPolicy(), _record())  # type: ignore[arg-type]


# --- record parsing and batch evaluation -----------------------------------


def test_parse_request_round_trip():
    request = parse_request(_record("x", 429, False, 2, 3))
    assert request == RetryRequest(429, False, 2, 3, "x")


def test_parse_request_rejects_non_mapping():
    with pytest.raises(TypeError):
        parse_request([("status", 503)])  # type: ignore[arg-type]


def test_parse_request_reports_missing_fields_sorted():
    record = _record()
    del record["status"]
    del record["attempt"]
    with pytest.raises(ValueError, match="missing fields: attempt, status"):
        parse_request(record)


def test_parse_request_rejects_unknown_fields():
    with pytest.raises(ValueError, match="unknown fields: extra"):
        parse_request({**_record(), "extra": 1})


@pytest.mark.parametrize(("request_id", "error"), [("", ValueError), ("  ", ValueError), (5, TypeError)])
def test_parse_request_rejects_bad_request_id(request_id, error):
    with pytest.raises(error):
        parse_request(_record(request_id=request_id))


def test_parse_request_rejects_malformed_values():
    with pytest.raises(TypeError):
        parse_request(_record(idempotent="yes"))
    with pytest.raises(ValueError):
        parse_request(_record(budget=-1))


def test_evaluate_records_empty_input():
    assert evaluate_records(RetryPolicy(), []) == []


def test_evaluate_records_sorted_by_request_id_regardless_of_input_order():
    records = [
        _record("c", status=404),
        _record("a", status=503),
        _record("b", status=500, idempotent=False),
    ]
    forward = evaluate_records(RetryPolicy(), records)
    backward = evaluate_records(RetryPolicy(), iter(reversed(records)))
    assert forward == backward
    assert [(d.request_id, d.reason) for d in forward] == [
        ("a", RetryReason.RETRY),
        ("b", RetryReason.NOT_IDEMPOTENT),
        ("c", RetryReason.STATUS_NOT_RETRYABLE),
    ]


def test_evaluate_records_rejects_bad_policy_even_for_empty_input():
    with pytest.raises(TypeError):
        evaluate_records(object(), [])  # type: ignore[arg-type]


def test_evaluate_records_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate request_id: a"):
        evaluate_records(RetryPolicy(), [_record("a"), _record("a")])


def test_evaluate_records_propagates_malformed_record_errors():
    with pytest.raises(ValueError):
        evaluate_records(RetryPolicy(), [_record("a"), {"request_id": "b"}])


def test_reason_values_are_stable_strings():
    assert [reason.value for reason in RetryReason] == [
        "retry",
        "status_not_retryable",
        "not_idempotent",
        "attempts_exhausted",
        "deadline_exceeded",
    ]
