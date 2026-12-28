import pytest

from repo_ready.d28d_retry_policy_015 import (
    REASONS,
    RetryDecision,
    RetryPolicy,
    RetryRequest,
    evaluate_retries,
    evaluate_retry,
)


def _request(**overrides):
    values = {
        "status": 503,
        "attempt": 1,
        "idempotent": True,
        "deadline_remaining_ms": 5_000,
    }
    values.update(overrides)
    return RetryRequest(**values)


def _record(record_id, **overrides):
    values = {
        "id": record_id,
        "status": 503,
        "attempt": 1,
        "idempotent": True,
        "deadline_remaining_ms": 5_000,
    }
    values.update(overrides)
    return values


# --- policy ---------------------------------------------------------------


def test_default_policy_values():
    policy = RetryPolicy()
    assert policy.max_attempts == 3
    assert policy.retryable_statuses == frozenset({408, 429, 500, 502, 503, 504})
    assert policy.safe_non_idempotent_statuses == frozenset({429, 503})


def test_policy_normalises_status_collections_to_frozensets():
    policy = RetryPolicy(
        retryable_statuses=[503, 500, 503], safe_non_idempotent_statuses=(503,)
    )
    assert policy.retryable_statuses == frozenset({500, 503})
    assert policy.safe_non_idempotent_statuses == frozenset({503})


def test_policy_accepts_empty_status_sets():
    policy = RetryPolicy(retryable_statuses=(), safe_non_idempotent_statuses=())
    decision = evaluate_retry(_request(), policy)
    assert decision.reason == "non_retryable_status"


def test_exponential_backoff_is_capped():
    policy = RetryPolicy(base_delay_ms=100, max_delay_ms=500, multiplier=2)
    assert [policy.delay_ms(n) for n in range(1, 6)] == [100, 200, 400, 500, 500]


def test_backoff_with_huge_attempt_does_not_overflow():
    policy = RetryPolicy(base_delay_ms=1, max_delay_ms=1_000, multiplier=10)
    assert policy.delay_ms(10_000) == 1_000


def test_constant_backoff_with_multiplier_one():
    policy = RetryPolicy(base_delay_ms=250, max_delay_ms=1_000, multiplier=1.0)
    assert policy.delay_ms(1) == policy.delay_ms(7) == 250


def test_fractional_backoff_rounds_down():
    policy = RetryPolicy(base_delay_ms=3, max_delay_ms=100, multiplier=1.5)
    assert policy.delay_ms(2) == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"max_attempts": True},
        {"max_attempts": 2.0},
        {"base_delay_ms": -1},
        {"max_delay_ms": -1},
        {"base_delay_ms": 200, "max_delay_ms": 100},
        {"multiplier": 0.5},
        {"multiplier": float("nan")},
        {"multiplier": float("inf")},
        {"multiplier": "2"},
        {"multiplier": True},
        {"retryable_statuses": "503"},
        {"retryable_statuses": 503},
        {"retryable_statuses": {99}},
        {"retryable_statuses": {600}},
        {"retryable_statuses": {"503"}},
        {"retryable_statuses": {500}, "safe_non_idempotent_statuses": {503}},
    ],
)
def test_invalid_policy_is_rejected(kwargs):
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


def test_delay_rejects_invalid_attempt():
    with pytest.raises(ValueError):
        RetryPolicy().delay_ms(0)


# --- single request -------------------------------------------------------


def test_retryable_idempotent_request_is_retried():
    decision = evaluate_retry(_request(id="a"), RetryPolicy())
    assert decision == RetryDecision(retry=True, delay_ms=100, reason="retry", id="a")


def test_second_attempt_uses_grown_delay():
    decision = evaluate_retry(_request(attempt=2), RetryPolicy())
    assert decision.retry is True
    assert decision.delay_ms == 200


@pytest.mark.parametrize("status", [100, 200, 204, 304, 399])
def test_non_error_status_is_not_retried(status):
    decision = evaluate_retry(_request(status=status), RetryPolicy())
    assert decision == RetryDecision(retry=False, delay_ms=0, reason="not_an_error")


@pytest.mark.parametrize("status", [400, 401, 404, 501, 599])
def test_non_retryable_status(status):
    decision = evaluate_retry(_request(status=status), RetryPolicy())
    assert decision.retry is False
    assert decision.reason == "non_retryable_status"


def test_attempts_exhausted_at_boundary():
    policy = RetryPolicy(max_attempts=3)
    assert evaluate_retry(_request(attempt=2), policy).retry is True
    decision = evaluate_retry(_request(attempt=3), policy)
    assert decision.reason == "attempts_exhausted"
    assert decision.delay_ms == 0


def test_single_attempt_policy_never_retries():
    decision = evaluate_retry(_request(), RetryPolicy(max_attempts=1))
    assert decision.reason == "attempts_exhausted"


@pytest.mark.parametrize("status", [500, 502, 504, 408])
def test_non_idempotent_request_is_not_retried_on_unsafe_status(status):
    decision = evaluate_retry(_request(status=status, idempotent=False), RetryPolicy())
    assert decision.reason == "not_idempotent"


@pytest.mark.parametrize("status", [429, 503])
def test_non_idempotent_request_is_retried_on_safe_status(status):
    decision = evaluate_retry(_request(status=status, idempotent=False), RetryPolicy())
    assert decision.retry is True


def test_deadline_boundary_requires_strictly_more_budget_than_delay():
    policy = RetryPolicy(base_delay_ms=100)
    assert evaluate_retry(_request(deadline_remaining_ms=101), policy).retry is True
    at_limit = evaluate_retry(_request(deadline_remaining_ms=100), policy)
    assert at_limit.reason == "deadline_exceeded"
    assert at_limit.delay_ms == 0


def test_zero_deadline_is_exceeded_even_with_zero_delay():
    policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
    decision = evaluate_retry(_request(deadline_remaining_ms=0), policy)
    assert decision.reason == "deadline_exceeded"


def test_rule_precedence():
    policy = RetryPolicy(max_attempts=2)
    exhausted = _request(status=404, attempt=2, idempotent=False, deadline_remaining_ms=0)
    assert evaluate_retry(exhausted, policy).reason == "attempts_exhausted"
    unsafe = _request(status=500, idempotent=False, deadline_remaining_ms=0)
    assert evaluate_retry(unsafe, policy).reason == "not_idempotent"


def test_reasons_are_listed_in_rule_order():
    assert REASONS == (
        "not_an_error",
        "attempts_exhausted",
        "non_retryable_status",
        "not_idempotent",
        "deadline_exceeded",
        "retry",
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": 99},
        {"status": 600},
        {"status": "503"},
        {"status": True},
        {"attempt": 0},
        {"attempt": 1.5},
        {"idempotent": 1},
        {"idempotent": "yes"},
        {"deadline_remaining_ms": -1},
        {"deadline_remaining_ms": 1.0},
        {"id": 7},
    ],
)
def test_invalid_request_is_rejected(kwargs):
    with pytest.raises(ValueError):
        _request(**kwargs)


def test_evaluate_retry_rejects_wrong_types():
    with pytest.raises(TypeError):
        evaluate_retry({"status": 503}, RetryPolicy())
    with pytest.raises(TypeError):
        evaluate_retry(_request(), {"max_attempts": 3})


# --- batches of records ---------------------------------------------------


def test_empty_records_give_no_decisions():
    assert evaluate_retries([], RetryPolicy()) == []


def test_records_are_ordered_by_id():
    records = [
        _record("c", status=404),
        _record("a"),
        _record("b", attempt=3),
    ]
    decisions = evaluate_retries(records, RetryPolicy())
    assert [(d.id, d.reason) for d in decisions] == [
        ("a", "retry"),
        ("b", "attempts_exhausted"),
        ("c", "non_retryable_status"),
    ]


def test_ordering_is_independent_of_input_order():
    records = [_record(name) for name in ("z", "m", "a")]
    forward = evaluate_retries(records, RetryPolicy())
    backward = evaluate_retries(reversed(records), RetryPolicy())
    assert forward == backward


def test_record_ids_are_stripped():
    decisions = evaluate_retries([_record("  req-1 ")], RetryPolicy())
    assert decisions[0].id == "req-1"


def test_records_accept_generators():
    decisions = evaluate_retries((_record(str(n)) for n in range(3)), RetryPolicy())
    assert [d.id for d in decisions] == ["0", "1", "2"]


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate record id"):
        evaluate_retries([_record("a"), _record(" a")], RetryPolicy())


@pytest.mark.parametrize("records", [None, "abc", {"id": "a"}, 5])
def test_records_must_be_an_iterable_of_mappings(records):
    with pytest.raises(ValueError):
        evaluate_retries(records, RetryPolicy())


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (["a", 503], "must be a mapping"),
        ({"id": "a", "status": 503}, "missing keys"),
        ({**_record("a"), "extra": 1}, "unknown keys"),
        (_record(""), "non-empty string"),
        (_record("   "), "non-empty string"),
        (_record(None), "non-empty string"),
        (_record("a", status="503"), "status must be an integer"),
        (_record("a", attempt=0), "attempt must be >= 1"),
        (_record("a", idempotent="true"), "idempotent must be a bool"),
        (_record("a", deadline_remaining_ms=-5), "deadline_remaining_ms"),
    ],
)
def test_malformed_records_are_rejected(record, message):
    with pytest.raises(ValueError, match=message):
        evaluate_retries([_record("ok"), record], RetryPolicy())


def test_malformed_record_error_names_its_index():
    with pytest.raises(ValueError, match=r"record 1 \('b'\)"):
        evaluate_retries([_record("a"), _record("b", status=700)], RetryPolicy())
