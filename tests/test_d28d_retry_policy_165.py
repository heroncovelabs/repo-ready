from __future__ import annotations

import math

import pytest

from repo_ready.d28d_retry_policy_165 import (
    RetryDecision,
    RetryPolicy,
    RetryPolicyError,
    RetryReason,
    RetryRequest,
    evaluate,
    evaluate_records,
    parse_record,
)


def _request(**overrides: object) -> RetryRequest:
    fields: dict[str, object] = {
        "request_id": "req-1",
        "status": 503,
        "attempt": 1,
        "idempotent": True,
        "remaining_budget_s": 10.0,
    }
    fields.update(overrides)
    return RetryRequest(**fields)  # type: ignore[arg-type]


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "request_id": "req-1",
        "status": 503,
        "attempt": 1,
        "idempotent": True,
        "remaining_budget_s": 10.0,
    }
    record.update(overrides)
    return record


# --- happy paths ---------------------------------------------------------


def test_retryable_status_schedules_retry_with_base_delay() -> None:
    decision = evaluate(RetryPolicy(), _request())
    assert decision == RetryDecision("req-1", True, 0.5, RetryReason.RETRYABLE)


def test_backoff_grows_exponentially_and_is_capped() -> None:
    policy = RetryPolicy(base_delay_s=1, backoff_multiplier=2, max_delay_s=5)
    assert [policy.backoff_delay(n) for n in range(1, 6)] == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_backoff_huge_attempt_does_not_overflow() -> None:
    policy = RetryPolicy(max_delay_s=30)
    assert policy.backoff_delay(10**6) == 30.0


def test_zero_base_delay_always_zero() -> None:
    policy = RetryPolicy(base_delay_s=0, max_delay_s=0)
    assert policy.backoff_delay(10**6) == 0.0
    assert evaluate(policy, _request(remaining_budget_s=0.001)).retry is True


def test_non_idempotent_retried_for_safe_status() -> None:
    decision = evaluate(RetryPolicy(), _request(status=429, idempotent=False))
    assert decision.retry is True
    assert decision.reason is RetryReason.RETRYABLE


def test_policy_normalizes_status_collections_and_numbers() -> None:
    policy = RetryPolicy(
        retryable_statuses=[503, 500, 503],  # type: ignore[arg-type]
        non_idempotent_statuses=(503,),  # type: ignore[arg-type]
        base_delay_s=1,
        backoff_multiplier=3,
        max_delay_s=9,
    )
    assert policy.retryable_statuses == frozenset({500, 503})
    assert policy.non_idempotent_statuses == frozenset({503})
    assert isinstance(policy.base_delay_s, float)
    assert isinstance(policy.max_delay_s, float)


# --- decline reasons -----------------------------------------------------


@pytest.mark.parametrize("status", [100, 200, 304, 399])
def test_non_error_status_is_not_retried(status: int) -> None:
    decision = evaluate(RetryPolicy(), _request(status=status))
    assert decision == RetryDecision("req-1", False, 0.0, RetryReason.NOT_AN_ERROR)


def test_attempts_exhausted_at_max_attempts_boundary() -> None:
    policy = RetryPolicy(max_attempts=3)
    assert evaluate(policy, _request(attempt=2)).retry is True
    decision = evaluate(policy, _request(attempt=3))
    assert decision.reason is RetryReason.ATTEMPTS_EXHAUSTED
    assert decision.delay_s == 0.0


def test_single_attempt_policy_never_retries() -> None:
    decision = evaluate(RetryPolicy(max_attempts=1), _request())
    assert decision.reason is RetryReason.ATTEMPTS_EXHAUSTED


@pytest.mark.parametrize("status", [400, 404, 501, 599])
def test_status_outside_retryable_set(status: int) -> None:
    decision = evaluate(RetryPolicy(), _request(status=status))
    assert decision.reason is RetryReason.STATUS_NOT_RETRYABLE


def test_non_idempotent_declined_for_unsafe_status() -> None:
    decision = evaluate(RetryPolicy(), _request(status=500, idempotent=False))
    assert decision.reason is RetryReason.NOT_IDEMPOTENT
    assert decision.retry is False


def test_budget_boundary_requires_strictly_more_than_delay() -> None:
    policy = RetryPolicy(base_delay_s=1, max_delay_s=1)
    assert evaluate(policy, _request(remaining_budget_s=1.0)).reason is (
        RetryReason.BUDGET_EXHAUSTED
    )
    assert evaluate(policy, _request(remaining_budget_s=1.01)).retry is True
    assert evaluate(policy, _request(remaining_budget_s=0)).reason is (
        RetryReason.BUDGET_EXHAUSTED
    )


def test_checks_apply_in_documented_order() -> None:
    # Exhausted attempts win over an unretryable status and empty budget.
    request = _request(status=404, attempt=5, idempotent=False, remaining_budget_s=0)
    assert evaluate(RetryPolicy(), request).reason is RetryReason.ATTEMPTS_EXHAUSTED
    # Non-idempotency wins over an empty budget.
    request = _request(status=500, idempotent=False, remaining_budget_s=0)
    assert evaluate(RetryPolicy(), request).reason is RetryReason.NOT_IDEMPOTENT


def test_empty_retryable_set_never_retries_errors() -> None:
    policy = RetryPolicy(retryable_statuses=frozenset(), non_idempotent_statuses=frozenset())
    assert evaluate(policy, _request()).reason is RetryReason.STATUS_NOT_RETRYABLE


# --- records -------------------------------------------------------------


def test_evaluate_records_empty_input() -> None:
    assert evaluate_records(RetryPolicy(), []) == ()


def test_evaluate_records_sorted_by_request_id() -> None:
    records = [
        _record(request_id="c", status=200),
        _record(request_id="a"),
        _record(request_id="b", status=500, idempotent=False),
    ]
    decisions = evaluate_records(RetryPolicy(), iter(records))
    assert [d.request_id for d in decisions] == ["a", "b", "c"]
    assert [d.reason for d in decisions] == [
        RetryReason.RETRYABLE,
        RetryReason.NOT_IDEMPOTENT,
        RetryReason.NOT_AN_ERROR,
    ]
    assert evaluate_records(RetryPolicy(), reversed(records)) == decisions


def test_parse_record_round_trip() -> None:
    assert parse_record(_record()) == _request()


def test_parse_record_rejects_missing_keys() -> None:
    record = _record()
    del record["status"]
    with pytest.raises(RetryPolicyError, match=r"missing keys: \['status'\]"):
        parse_record(record)


def test_parse_record_rejects_unknown_keys() -> None:
    with pytest.raises(RetryPolicyError, match="unknown keys"):
        parse_record(_record(extra=1))


def test_parse_record_rejects_non_mapping() -> None:
    with pytest.raises(RetryPolicyError, match="must be a mapping"):
        parse_record(["request_id"])  # type: ignore[arg-type]


def test_evaluate_records_reports_malformed_record_index() -> None:
    records = [_record(request_id="a"), _record(request_id="b", attempt=0)]
    with pytest.raises(RetryPolicyError, match=r"record 1: attempt must be >= 1"):
        evaluate_records(RetryPolicy(), records)


def test_evaluate_records_rejects_duplicate_ids() -> None:
    records = [_record(request_id="a"), _record(request_id="a")]
    with pytest.raises(RetryPolicyError, match="record 1: duplicate request_id 'a'"):
        evaluate_records(RetryPolicy(), records)


@pytest.mark.parametrize("records", ["abc", b"abc", {"a": 1}, 5, None])
def test_evaluate_records_rejects_non_iterables(records: object) -> None:
    with pytest.raises(RetryPolicyError, match="iterable of mappings"):
        evaluate_records(RetryPolicy(), records)  # type: ignore[arg-type]


# --- invalid inputs ------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"request_id": ""}, "request_id"),
        ({"request_id": "   "}, "request_id"),
        ({"request_id": 7}, "request_id"),
        ({"status": 99}, "status must be >= 100"),
        ({"status": 600}, "status must be between"),
        ({"status": "503"}, "status must be an integer"),
        ({"status": True}, "status must be an integer"),
        ({"status": 503.0}, "status must be an integer"),
        ({"attempt": 0}, "attempt must be >= 1"),
        ({"attempt": False}, "attempt must be an integer"),
        ({"idempotent": 1}, "idempotent must be a bool"),
        ({"idempotent": "yes"}, "idempotent must be a bool"),
        ({"remaining_budget_s": -0.1}, "remaining_budget_s"),
        ({"remaining_budget_s": math.inf}, "remaining_budget_s"),
        ({"remaining_budget_s": math.nan}, "remaining_budget_s"),
        ({"remaining_budget_s": "1"}, "remaining_budget_s must be a number"),
        ({"remaining_budget_s": True}, "remaining_budget_s must be a number"),
    ],
)
def test_request_validation(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(RetryPolicyError, match=message):
        _request(**overrides)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_attempts": 0}, "max_attempts must be >= 1"),
        ({"max_attempts": 2.0}, "max_attempts must be an integer"),
        ({"retryable_statuses": "503"}, "iterable of status codes"),
        ({"retryable_statuses": 503}, "iterable of status codes"),
        ({"retryable_statuses": {200, 503}}, "only contain error statuses"),
        ({"retryable_statuses": {700}}, "must be between"),
        ({"non_idempotent_statuses": {501}}, r"subset of retryable_statuses.*\[501\]"),
        ({"base_delay_s": -1}, "base_delay_s"),
        ({"base_delay_s": math.nan}, "base_delay_s"),
        ({"backoff_multiplier": 0.5}, "backoff_multiplier must be >= 1"),
        ({"backoff_multiplier": True}, "backoff_multiplier must be a number"),
        ({"max_delay_s": math.inf}, "max_delay_s"),
        ({"base_delay_s": 5, "max_delay_s": 1}, "max_delay_s must be >= base_delay_s"),
    ],
)
def test_policy_validation(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(RetryPolicyError, match=message):
        RetryPolicy(**kwargs)  # type: ignore[arg-type]


def test_backoff_delay_rejects_invalid_attempt() -> None:
    with pytest.raises(RetryPolicyError, match="attempt must be >= 1"):
        RetryPolicy().backoff_delay(0)


def test_evaluate_rejects_wrong_argument_types() -> None:
    with pytest.raises(RetryPolicyError, match="policy must be a RetryPolicy"):
        evaluate(object(), _request())  # type: ignore[arg-type]
    with pytest.raises(RetryPolicyError, match="request must be a RetryRequest"):
        evaluate(RetryPolicy(), _record())  # type: ignore[arg-type]


def test_error_is_value_error() -> None:
    assert issubclass(RetryPolicyError, ValueError)
