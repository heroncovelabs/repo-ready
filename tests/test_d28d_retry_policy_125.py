import math

import pytest

from repo_ready.d28d_retry_policy_125 import (
    DEFAULT_NON_IDEMPOTENT_STATUSES,
    DEFAULT_RETRYABLE_STATUSES,
    REASON_ATTEMPTS_EXHAUSTED,
    REASON_BUDGET_EXHAUSTED,
    REASON_NOT_ERROR,
    REASON_NOT_IDEMPOTENT,
    REASON_RETRY,
    REASON_STATUS_NOT_RETRYABLE,
    RetryDecision,
    RetryPolicy,
    RetryReport,
    RetryRequest,
    evaluate_retries,
    evaluate_retry,
    parse_request,
)


def _request(status=503, attempt=1, idempotent=True, budget=5.0):
    return RetryRequest(
        status=status, attempt=attempt, idempotent=idempotent, remaining_budget_s=budget
    )


def _record(status=503, attempt=1, idempotent=True, budget=5.0):
    return {
        "status": status,
        "attempt": attempt,
        "idempotent": idempotent,
        "remaining_budget_s": budget,
    }


# --- RetryPolicy ---------------------------------------------------------


def test_default_policy_values():
    policy = RetryPolicy()
    assert policy.max_attempts == 3
    assert policy.retryable_statuses == DEFAULT_RETRYABLE_STATUSES
    assert policy.non_idempotent_statuses == DEFAULT_NON_IDEMPOTENT_STATUSES


def test_policy_normalises_status_iterables_and_numbers():
    policy = RetryPolicy(
        base_delay_s=1,
        multiplier=2,
        max_delay_s=4,
        retryable_statuses=[503, 500, 503],
        non_idempotent_statuses=(503,),
    )
    assert policy.retryable_statuses == frozenset({500, 503})
    assert policy.non_idempotent_statuses == frozenset({503})
    assert isinstance(policy.base_delay_s, float)
    assert isinstance(policy.max_delay_s, float)


def test_policy_accepts_empty_status_sets():
    policy = RetryPolicy(retryable_statuses=(), non_idempotent_statuses=())
    assert evaluate_retry(policy, _request()).reason == REASON_STATUS_NOT_RETRYABLE


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"max_attempts": 0}, ValueError),
        ({"max_attempts": True}, TypeError),
        ({"max_attempts": 2.0}, TypeError),
        ({"base_delay_s": -0.1}, ValueError),
        ({"base_delay_s": math.nan}, ValueError),
        ({"base_delay_s": "1"}, TypeError),
        ({"multiplier": 0.5}, ValueError),
        ({"multiplier": math.inf}, ValueError),
        ({"max_delay_s": math.inf}, ValueError),
        ({"base_delay_s": 2.0, "max_delay_s": 1.0}, ValueError),
        ({"retryable_statuses": "503"}, TypeError),
        ({"retryable_statuses": 503}, TypeError),
        ({"retryable_statuses": [99]}, ValueError),
        ({"retryable_statuses": [600]}, ValueError),
        ({"retryable_statuses": ["503"]}, TypeError),
        ({"retryable_statuses": [500], "non_idempotent_statuses": [503]}, ValueError),
    ],
)
def test_policy_rejects_invalid_values(kwargs, error):
    with pytest.raises(error):
        RetryPolicy(**kwargs)


def test_delay_grows_exponentially_and_is_capped():
    policy = RetryPolicy(base_delay_s=0.5, multiplier=2.0, max_delay_s=3.0)
    assert [policy.delay_for(n) for n in range(1, 6)] == [0.5, 1.0, 2.0, 3.0, 3.0]


def test_delay_handles_huge_attempts_without_overflow():
    policy = RetryPolicy(base_delay_s=0.1, multiplier=10.0, max_delay_s=60.0)
    assert policy.delay_for(10**9) == 60.0


def test_delay_constant_and_zero_cases():
    assert RetryPolicy(base_delay_s=0.25, multiplier=1.0).delay_for(50) == 0.25
    assert RetryPolicy(base_delay_s=0.0, max_delay_s=0.0).delay_for(7) == 0.0


@pytest.mark.parametrize("attempt, error", [(0, ValueError), (True, TypeError)])
def test_delay_rejects_invalid_attempt(attempt, error):
    with pytest.raises(error):
        RetryPolicy().delay_for(attempt)


# --- RetryRequest --------------------------------------------------------


def test_request_coerces_integer_budget_to_float():
    request = _request(budget=2)
    assert request.remaining_budget_s == 2.0
    assert isinstance(request.remaining_budget_s, float)


@pytest.mark.parametrize("status", [100, 599])
def test_request_accepts_status_boundaries(status):
    assert _request(status=status).status == status


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"status": 99}, ValueError),
        ({"status": 600}, ValueError),
        ({"status": "503"}, TypeError),
        ({"status": 503.0}, TypeError),
        ({"attempt": 0}, ValueError),
        ({"attempt": False}, TypeError),
        ({"idempotent": 1}, TypeError),
        ({"idempotent": None}, TypeError),
        ({"budget": -1.0}, ValueError),
        ({"budget": math.inf}, ValueError),
        ({"budget": None}, TypeError),
    ],
)
def test_request_rejects_invalid_values(kwargs, error):
    with pytest.raises(error):
        _request(**kwargs)


# --- evaluate_retry ------------------------------------------------------


def test_retry_happy_path_returns_delay():
    policy = RetryPolicy(base_delay_s=0.5, multiplier=2.0, max_delay_s=10.0)
    assert evaluate_retry(policy, _request(attempt=2)) == RetryDecision(True, REASON_RETRY, 1.0)


@pytest.mark.parametrize("status", [200, 204, 301, 399])
def test_non_error_statuses_are_not_retried(status):
    assert evaluate_retry(RetryPolicy(), _request(status=status)) == RetryDecision(
        False, REASON_NOT_ERROR
    )


def test_attempt_boundary():
    policy = RetryPolicy(max_attempts=3)
    assert evaluate_retry(policy, _request(attempt=2)).retry is True
    assert evaluate_retry(policy, _request(attempt=3)).reason == REASON_ATTEMPTS_EXHAUSTED
    assert evaluate_retry(RetryPolicy(max_attempts=1), _request()).reason == (
        REASON_ATTEMPTS_EXHAUSTED
    )


@pytest.mark.parametrize("status", [400, 404, 501, 599])
def test_non_retryable_error_statuses(status):
    decision = evaluate_retry(RetryPolicy(), _request(status=status))
    assert decision == RetryDecision(False, REASON_STATUS_NOT_RETRYABLE)


def test_non_idempotent_requests_only_retry_safe_statuses():
    policy = RetryPolicy()
    assert evaluate_retry(policy, _request(status=500, idempotent=False)).reason == (
        REASON_NOT_IDEMPOTENT
    )
    assert evaluate_retry(policy, _request(status=429, idempotent=False)).retry is True
    assert evaluate_retry(policy, _request(status=500, idempotent=True)).retry is True


def test_budget_boundary_is_inclusive():
    policy = RetryPolicy(base_delay_s=1.0, multiplier=2.0, max_delay_s=10.0)
    assert evaluate_retry(policy, _request(budget=1.0)) == RetryDecision(True, REASON_RETRY, 1.0)
    assert evaluate_retry(policy, _request(budget=0.999)) == RetryDecision(
        False, REASON_BUDGET_EXHAUSTED
    )


def test_zero_budget_allows_zero_delay_retry():
    policy = RetryPolicy(base_delay_s=0.0, max_delay_s=0.0)
    assert evaluate_retry(policy, _request(budget=0.0)) == RetryDecision(True, REASON_RETRY, 0.0)


def test_rule_order_attempts_before_status_and_idempotency():
    policy = RetryPolicy(max_attempts=2)
    decision = evaluate_retry(policy, _request(status=404, attempt=2, idempotent=False))
    assert decision.reason == REASON_ATTEMPTS_EXHAUSTED


def test_evaluate_retry_rejects_wrong_types():
    with pytest.raises(TypeError):
        evaluate_retry(object(), _request())
    with pytest.raises(TypeError):
        evaluate_retry(RetryPolicy(), _record())


# --- parse_request / evaluate_retries -----------------------------------


def test_parse_request_round_trip():
    assert parse_request(_record(status=429, attempt=2)) == _request(status=429, attempt=2)


@pytest.mark.parametrize(
    "record, error",
    [
        ([("status", 503)], TypeError),
        ({}, ValueError),
        ({"status": 503, "attempt": 1, "idempotent": True}, ValueError),
        ({**_record(), "extra": 1}, ValueError),
        (_record(status="bad"), TypeError),
    ],
)
def test_parse_request_rejects_malformed(record, error):
    with pytest.raises(error):
        parse_request(record)


def test_evaluate_retries_empty_input():
    assert evaluate_retries(RetryPolicy(), []) == RetryReport((), (), ())


def test_evaluate_retries_mixed_records_keep_order_and_skip_malformed():
    policy = RetryPolicy(base_delay_s=1.0, multiplier=2.0, max_delay_s=10.0)
    records = [
        _record(status=503),
        "not a mapping",
        _record(status=404),
        _record(status=500, idempotent=False),
        {"status": 503},
        _record(status=503, budget=0.5),
        _record(status=200),
        _record(attempt=-1),
        _record(status=502),
    ]
    report = evaluate_retries(policy, records)
    assert [index for index, _ in report.decisions] == [0, 2, 3, 5, 6, 8]
    assert [d.reason for _, d in report.decisions] == [
        REASON_RETRY,
        REASON_STATUS_NOT_RETRYABLE,
        REASON_NOT_IDEMPOTENT,
        REASON_BUDGET_EXHAUSTED,
        REASON_NOT_ERROR,
        REASON_RETRY,
    ]
    assert report.skipped == (1, 4, 7)
    assert report.reason_counts == (
        (REASON_BUDGET_EXHAUSTED, 1),
        (REASON_NOT_ERROR, 1),
        (REASON_NOT_IDEMPOTENT, 1),
        (REASON_RETRY, 2),
        (REASON_STATUS_NOT_RETRYABLE, 1),
    )


def test_evaluate_retries_is_deterministic():
    records = [_record(status=s) for s in (503, 404, 429, 200)]
    assert evaluate_retries(RetryPolicy(), records) == evaluate_retries(RetryPolicy(), records)


@pytest.mark.parametrize("records", ["abc", None, {"status": 503}])
def test_evaluate_retries_rejects_non_sequence(records):
    with pytest.raises(TypeError):
        evaluate_retries(RetryPolicy(), records)


def test_evaluate_retries_rejects_bad_policy():
    with pytest.raises(TypeError):
        evaluate_retries(None, [])
