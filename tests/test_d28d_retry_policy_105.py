import math
import unittest

from repo_ready.d28d_retry_policy_105 import (
    REASON_ATTEMPTS_EXHAUSTED,
    REASON_BUDGET_EXHAUSTED,
    REASON_REQUIRES_IDEMPOTENCY,
    REASON_RETRY,
    REASON_STATUS_NOT_RETRYABLE,
    RetryDecision,
    RetryPolicy,
    RetryPolicyError,
    RetryRequest,
    evaluate,
    evaluate_records,
    parse_request,
)


def make_request(**overrides: object) -> RetryRequest:
    fields: dict[str, object] = {
        "request_id": "req-1",
        "status": 503,
        "attempt": 1,
        "idempotent": True,
        "remaining_budget_s": 10.0,
    }
    fields.update(overrides)
    return RetryRequest(**fields)  # type: ignore[arg-type]


def make_record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "request_id": "req-1",
        "status": 503,
        "attempt": 1,
        "idempotent": True,
        "remaining_budget_s": 10.0,
    }
    record.update(overrides)
    return record


class TestRetryPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.retryable_statuses, frozenset({429, 503}))
        self.assertEqual(policy.idempotent_statuses, frozenset({500, 502, 504}))
        self.assertEqual(policy.max_attempts, 3)

    def test_statuses_normalized_to_frozenset(self) -> None:
        policy = RetryPolicy(retryable_statuses=[503, 429, 503], idempotent_statuses=())  # type: ignore[arg-type]
        self.assertEqual(policy.retryable_statuses, frozenset({429, 503}))
        self.assertEqual(policy.idempotent_statuses, frozenset())

    def test_numeric_fields_coerced_to_float(self) -> None:
        policy = RetryPolicy(base_delay_s=1, multiplier=3, max_delay_s=9)
        self.assertIsInstance(policy.base_delay_s, float)
        self.assertIsInstance(policy.multiplier, float)
        self.assertIsInstance(policy.max_delay_s, float)

    def test_boundary_values_accepted(self) -> None:
        policy = RetryPolicy(
            retryable_statuses={100, 599},
            idempotent_statuses=(),
            max_attempts=1,
            base_delay_s=0,
            multiplier=1,
            max_delay_s=0,
        )
        self.assertEqual(policy.delay_for(5), 0.0)

    def test_invalid_policies(self) -> None:
        cases = {
            "status too low": {"retryable_statuses": {99}},
            "status too high": {"retryable_statuses": {600}},
            "status bool": {"retryable_statuses": {True}},
            "status string": {"retryable_statuses": {"503"}},
            "statuses as string": {"retryable_statuses": "503"},
            "statuses not iterable": {"retryable_statuses": 503},
            "overlap": {"retryable_statuses": {503}, "idempotent_statuses": {503}},
            "zero attempts": {"max_attempts": 0},
            "float attempts": {"max_attempts": 2.0},
            "bool attempts": {"max_attempts": True},
            "negative base": {"base_delay_s": -0.1},
            "nan base": {"base_delay_s": math.nan},
            "inf max": {"max_delay_s": math.inf},
            "multiplier below one": {"multiplier": 0.5},
            "max below base": {"base_delay_s": 2.0, "max_delay_s": 1.0},
            "string delay": {"base_delay_s": "1"},
        }
        for label, kwargs in cases.items():
            with self.subTest(label), self.assertRaises(RetryPolicyError):
                RetryPolicy(**kwargs)  # type: ignore[arg-type]

    def test_delay_for_exponential_and_capped(self) -> None:
        policy = RetryPolicy(base_delay_s=0.5, multiplier=2.0, max_delay_s=3.0)
        self.assertEqual([policy.delay_for(n) for n in range(1, 6)], [0.5, 1.0, 2.0, 3.0, 3.0])

    def test_delay_for_constant_multiplier(self) -> None:
        policy = RetryPolicy(base_delay_s=1.5, multiplier=1.0, max_delay_s=10.0)
        self.assertEqual(policy.delay_for(1), 1.5)
        self.assertEqual(policy.delay_for(1000), 1.5)

    def test_delay_for_huge_attempt_does_not_overflow(self) -> None:
        policy = RetryPolicy(base_delay_s=0.5, multiplier=2.0, max_delay_s=30.0)
        self.assertEqual(policy.delay_for(10**9), 30.0)

    def test_delay_for_rejects_invalid_attempt(self) -> None:
        policy = RetryPolicy()
        for attempt in (0, -1, 1.0, True, "1"):
            with self.subTest(attempt=attempt), self.assertRaises(RetryPolicyError):
                policy.delay_for(attempt)  # type: ignore[arg-type]


class TestRetryRequest(unittest.TestCase):
    def test_valid_request(self) -> None:
        request = make_request(remaining_budget_s=0)
        self.assertEqual(request.remaining_budget_s, 0.0)
        self.assertIsInstance(request.remaining_budget_s, float)

    def test_invalid_requests(self) -> None:
        cases = {
            "empty id": {"request_id": ""},
            "blank id": {"request_id": "   "},
            "non-string id": {"request_id": 7},
            "status too low": {"status": 99},
            "status too high": {"status": 600},
            "status bool": {"status": False},
            "status float": {"status": 503.0},
            "zero attempt": {"attempt": 0},
            "idempotent int": {"idempotent": 1},
            "idempotent string": {"idempotent": "yes"},
            "negative budget": {"remaining_budget_s": -0.001},
            "nan budget": {"remaining_budget_s": math.nan},
            "inf budget": {"remaining_budget_s": math.inf},
            "none budget": {"remaining_budget_s": None},
        }
        for label, overrides in cases.items():
            with self.subTest(label), self.assertRaises(RetryPolicyError):
                make_request(**overrides)


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RetryPolicy(base_delay_s=0.5, multiplier=2.0, max_delay_s=30.0, max_attempts=3)

    def test_retryable_status_retries_regardless_of_idempotency(self) -> None:
        for idempotent in (True, False):
            with self.subTest(idempotent=idempotent):
                decision = evaluate(self.policy, make_request(status=429, idempotent=idempotent))
                self.assertEqual(decision, RetryDecision("req-1", True, 0.5, REASON_RETRY))

    def test_idempotent_status_retries_only_idempotent_requests(self) -> None:
        retried = evaluate(self.policy, make_request(status=502, idempotent=True))
        self.assertTrue(retried.retry)
        declined = evaluate(self.policy, make_request(status=502, idempotent=False))
        self.assertEqual(declined, RetryDecision("req-1", False, 0.0, REASON_REQUIRES_IDEMPOTENCY))

    def test_unlisted_statuses_not_retried(self) -> None:
        for status in (200, 301, 400, 404, 501):
            with self.subTest(status=status):
                decision = evaluate(self.policy, make_request(status=status))
                self.assertFalse(decision.retry)
                self.assertEqual(decision.reason, REASON_STATUS_NOT_RETRYABLE)
                self.assertEqual(decision.delay_s, 0.0)

    def test_attempt_limit_boundary(self) -> None:
        below = evaluate(self.policy, make_request(attempt=2))
        self.assertEqual((below.retry, below.delay_s), (True, 1.0))
        at_limit = evaluate(self.policy, make_request(attempt=3))
        self.assertEqual(at_limit.reason, REASON_ATTEMPTS_EXHAUSTED)
        self.assertFalse(at_limit.retry)

    def test_single_attempt_policy_never_retries(self) -> None:
        policy = RetryPolicy(max_attempts=1)
        self.assertEqual(evaluate(policy, make_request()).reason, REASON_ATTEMPTS_EXHAUSTED)

    def test_budget_boundary(self) -> None:
        just_enough = evaluate(self.policy, make_request(remaining_budget_s=0.5001))
        self.assertTrue(just_enough.retry)
        exactly_delay = evaluate(self.policy, make_request(remaining_budget_s=0.5))
        self.assertEqual(exactly_delay.reason, REASON_BUDGET_EXHAUSTED)
        no_budget = evaluate(self.policy, make_request(remaining_budget_s=0))
        self.assertEqual(no_budget.reason, REASON_BUDGET_EXHAUSTED)

    def test_zero_delay_needs_positive_budget(self) -> None:
        policy = RetryPolicy(base_delay_s=0, max_delay_s=0)
        self.assertTrue(evaluate(policy, make_request(remaining_budget_s=0.01)).retry)
        self.assertFalse(evaluate(policy, make_request(remaining_budget_s=0)).retry)

    def test_check_order(self) -> None:
        # Every check fails here; the status check is reported first.
        request = make_request(status=404, attempt=9, idempotent=False, remaining_budget_s=0)
        self.assertEqual(evaluate(self.policy, request).reason, REASON_STATUS_NOT_RETRYABLE)
        request = make_request(status=500, attempt=9, idempotent=False, remaining_budget_s=0)
        self.assertEqual(evaluate(self.policy, request).reason, REASON_REQUIRES_IDEMPOTENCY)
        request = make_request(status=500, attempt=9, idempotent=True, remaining_budget_s=0)
        self.assertEqual(evaluate(self.policy, request).reason, REASON_ATTEMPTS_EXHAUSTED)

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(RetryPolicyError):
            evaluate(object(), make_request())  # type: ignore[arg-type]
        with self.assertRaises(RetryPolicyError):
            evaluate(self.policy, make_record())  # type: ignore[arg-type]


class TestParseRequest(unittest.TestCase):
    def test_round_trip(self) -> None:
        self.assertEqual(parse_request(make_record()), make_request())

    def test_malformed_records(self) -> None:
        missing = make_record()
        del missing["status"]
        cases = {
            "not a mapping": [("request_id", "req-1")],
            "missing field": missing,
            "unknown field": make_record(extra=1),
            "bad value": make_record(status="503"),
        }
        for label, record in cases.items():
            with self.subTest(label), self.assertRaises(RetryPolicyError):
                parse_request(record)  # type: ignore[arg-type]

    def test_error_lists_missing_fields_sorted(self) -> None:
        with self.assertRaisesRegex(RetryPolicyError, r"\['attempt', 'idempotent', 'remaining_budget_s', 'status'\]"):
            parse_request({"request_id": "req-1"})


class TestEvaluateRecords(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_records(RetryPolicy(), []), ())
        self.assertEqual(evaluate_records(RetryPolicy(), iter(())), ())

    def test_sorted_by_request_id(self) -> None:
        records = [
            make_record(request_id="c", status=404),
            make_record(request_id="a", status=503),
            make_record(request_id="b", status=500, idempotent=False),
        ]
        decisions = evaluate_records(RetryPolicy(), records)
        self.assertEqual([d.request_id for d in decisions], ["a", "b", "c"])
        self.assertEqual(
            [d.reason for d in decisions],
            [REASON_RETRY, REASON_REQUIRES_IDEMPOTENCY, REASON_STATUS_NOT_RETRYABLE],
        )
        self.assertEqual(evaluate_records(RetryPolicy(), reversed(records)), decisions)

    def test_duplicate_request_id_rejected(self) -> None:
        records = [make_record(), make_record(attempt=2)]
        with self.assertRaisesRegex(RetryPolicyError, r"record 1: duplicate request_id 'req-1'"):
            evaluate_records(RetryPolicy(), records)

    def test_malformed_record_reports_index(self) -> None:
        records = [make_record(request_id="a"), make_record(request_id="b", attempt=0)]
        with self.assertRaisesRegex(RetryPolicyError, r"^record 1: attempt must be >= 1"):
            evaluate_records(RetryPolicy(), records)

    def test_rejects_non_iterable_records(self) -> None:
        for records in (None, "records", make_record()):
            with self.subTest(records=records), self.assertRaises(RetryPolicyError):
                evaluate_records(RetryPolicy(), records)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
