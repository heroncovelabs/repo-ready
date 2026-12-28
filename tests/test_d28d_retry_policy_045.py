import unittest

from repo_ready.d28d_retry_policy_045 import (
    DEFAULT_RETRYABLE_STATUSES,
    REASON_ATTEMPTS_EXHAUSTED,
    REASON_DEADLINE_EXCEEDED,
    REASON_NON_RETRYABLE_STATUS,
    REASON_NOT_IDEMPOTENT,
    REASON_RETRY,
    RetryDecision,
    RetryPolicy,
    RetryRequest,
    evaluate_records,
    evaluate_retry,
    parse_request,
)


def make_record(**overrides) -> dict:
    record = {
        "request_id": "req-1",
        "status": 503,
        "attempt": 1,
        "idempotent": True,
        "remaining_ms": 5_000,
    }
    record.update(overrides)
    return record


def make_request(**overrides) -> RetryRequest:
    return RetryRequest(**make_record(**overrides))


class TestRetryPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.max_attempts, 3)
        self.assertEqual(policy.retryable_statuses, DEFAULT_RETRYABLE_STATUSES)
        self.assertFalse(policy.retry_non_idempotent)

    def test_backoff_doubles_and_caps(self) -> None:
        policy = RetryPolicy(max_attempts=10, base_delay_ms=100, max_delay_ms=500)
        delays = [policy.backoff_ms(attempt) for attempt in range(1, 6)]
        self.assertEqual(delays, [100, 200, 400, 500, 500])

    def test_zero_base_delay(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        self.assertEqual(policy.backoff_ms(4), 0)

    def test_set_statuses_are_frozen(self) -> None:
        policy = RetryPolicy(retryable_statuses={500})
        self.assertIsInstance(policy.retryable_statuses, frozenset)

    def test_empty_statuses_never_retry(self) -> None:
        policy = RetryPolicy(retryable_statuses=frozenset())
        decision = evaluate_retry(policy, make_request())
        self.assertEqual(decision.reason, REASON_NON_RETRYABLE_STATUS)

    def test_invalid_values(self) -> None:
        cases = [
            {"max_attempts": 0},
            {"base_delay_ms": -1},
            {"base_delay_ms": 200, "max_delay_ms": 100},
            {"retryable_statuses": frozenset({99})},
            {"retryable_statuses": frozenset({600})},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RetryPolicy(**kwargs)

    def test_invalid_types(self) -> None:
        cases = [
            {"max_attempts": True},
            {"max_attempts": 2.0},
            {"base_delay_ms": "100"},
            {"retryable_statuses": [500]},
            {"retryable_statuses": frozenset({"500"})},
            {"retry_non_idempotent": 1},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TypeError):
                    RetryPolicy(**kwargs)

    def test_backoff_rejects_bad_attempt(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy().backoff_ms(0)
        with self.assertRaises(TypeError):
            RetryPolicy().backoff_ms(True)


class TestRetryRequest(unittest.TestCase):
    def test_boundary_values_accepted(self) -> None:
        request = make_request(status=100, attempt=1, remaining_ms=0, retry_after_ms=0)
        self.assertEqual(request.remaining_ms, 0)
        self.assertEqual(make_request(status=599).status, 599)

    def test_invalid_values(self) -> None:
        cases = [
            {"request_id": ""},
            {"request_id": "   "},
            {"status": 99},
            {"status": 600},
            {"attempt": 0},
            {"remaining_ms": -1},
            {"retry_after_ms": -5},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    make_request(**overrides)

    def test_invalid_types(self) -> None:
        cases = [
            {"request_id": 7},
            {"status": "503"},
            {"status": True},
            {"attempt": 1.5},
            {"idempotent": "yes"},
            {"remaining_ms": None},
            {"retry_after_ms": False},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(TypeError):
                    make_request(**overrides)


class TestEvaluateRetry(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RetryPolicy(max_attempts=3, base_delay_ms=100, max_delay_ms=1_000)

    def test_retry_with_backoff(self) -> None:
        self.assertEqual(
            evaluate_retry(self.policy, make_request(attempt=2)),
            RetryDecision("req-1", True, 200, REASON_RETRY),
        )

    def test_non_retryable_status(self) -> None:
        for status in (200, 301, 400, 404, 501):
            with self.subTest(status=status):
                decision = evaluate_retry(self.policy, make_request(status=status))
                self.assertEqual(
                    decision, RetryDecision("req-1", False, 0, REASON_NON_RETRYABLE_STATUS)
                )

    def test_not_idempotent(self) -> None:
        decision = evaluate_retry(self.policy, make_request(idempotent=False))
        self.assertEqual(decision.reason, REASON_NOT_IDEMPOTENT)
        self.assertFalse(decision.retry)

    def test_non_idempotent_allowed_by_policy(self) -> None:
        policy = RetryPolicy(retry_non_idempotent=True)
        decision = evaluate_retry(policy, make_request(idempotent=False))
        self.assertTrue(decision.retry)

    def test_attempts_exhausted_at_boundary(self) -> None:
        self.assertTrue(evaluate_retry(self.policy, make_request(attempt=2)).retry)
        decision = evaluate_retry(self.policy, make_request(attempt=3))
        self.assertEqual(decision.reason, REASON_ATTEMPTS_EXHAUSTED)

    def test_single_attempt_policy_never_retries(self) -> None:
        decision = evaluate_retry(RetryPolicy(max_attempts=1), make_request())
        self.assertEqual(decision.reason, REASON_ATTEMPTS_EXHAUSTED)

    def test_deadline_boundary(self) -> None:
        # The delay must fit strictly inside the remaining budget.
        decision = evaluate_retry(self.policy, make_request(remaining_ms=100))
        self.assertEqual(decision.reason, REASON_DEADLINE_EXCEEDED)
        decision = evaluate_retry(self.policy, make_request(remaining_ms=101))
        self.assertEqual(decision, RetryDecision("req-1", True, 100, REASON_RETRY))

    def test_zero_remaining_budget(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        decision = evaluate_retry(policy, make_request(remaining_ms=0))
        self.assertEqual(decision.reason, REASON_DEADLINE_EXCEEDED)

    def test_retry_after_extends_delay(self) -> None:
        decision = evaluate_retry(self.policy, make_request(status=429, retry_after_ms=2_500))
        self.assertEqual(decision, RetryDecision("req-1", True, 2_500, REASON_RETRY))

    def test_retry_after_shorter_than_backoff_is_ignored(self) -> None:
        decision = evaluate_retry(self.policy, make_request(retry_after_ms=10))
        self.assertEqual(decision.delay_ms, 100)

    def test_retry_after_beyond_deadline(self) -> None:
        decision = evaluate_retry(
            self.policy, make_request(retry_after_ms=6_000, remaining_ms=5_000)
        )
        self.assertEqual(decision.reason, REASON_DEADLINE_EXCEEDED)

    def test_check_order_status_first(self) -> None:
        request = make_request(status=404, idempotent=False, attempt=9, remaining_ms=0)
        decision = evaluate_retry(self.policy, request)
        self.assertEqual(decision.reason, REASON_NON_RETRYABLE_STATUS)

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry({}, make_request())
        with self.assertRaises(TypeError):
            evaluate_retry(self.policy, make_record())


class TestParseRequest(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(
            parse_request(make_record(retry_after_ms=50)), make_request(retry_after_ms=50)
        )

    def test_missing_fields(self) -> None:
        record = make_record()
        del record["status"]
        del record["attempt"]
        with self.assertRaisesRegex(ValueError, "missing fields: status, attempt"):
            parse_request(record)

    def test_unknown_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown fields: extra"):
            parse_request(make_record(extra=1))

    def test_not_a_mapping(self) -> None:
        with self.assertRaises(TypeError):
            parse_request([("request_id", "req-1")])


class TestEvaluateRecords(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_records(RetryPolicy(), []), [])

    def test_rejects_wrong_policy_type_even_when_empty(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_records({}, [])

    def test_sorted_by_request_id(self) -> None:
        records = [
            make_record(request_id="c", status=404),
            make_record(request_id="a"),
            make_record(request_id="b", idempotent=False),
        ]
        decisions = evaluate_records(RetryPolicy(), records)
        self.assertEqual([d.request_id for d in decisions], ["a", "b", "c"])
        self.assertEqual(
            [d.reason for d in decisions],
            [REASON_RETRY, REASON_NOT_IDEMPOTENT, REASON_NON_RETRYABLE_STATUS],
        )

    def test_deterministic_across_input_order(self) -> None:
        records = [make_record(request_id=name) for name in ("z", "m", "a")]
        policy = RetryPolicy()
        self.assertEqual(
            evaluate_records(policy, records), evaluate_records(policy, list(reversed(records)))
        )

    def test_accepts_generator(self) -> None:
        records = (make_record(request_id=f"r{i}") for i in range(3))
        self.assertEqual(len(evaluate_records(RetryPolicy(), records)), 3)

    def test_duplicate_request_id(self) -> None:
        records = [make_record(), make_record()]
        with self.assertRaisesRegex(ValueError, "record 1: duplicate request_id"):
            evaluate_records(RetryPolicy(), records)

    def test_malformed_record_reports_index(self) -> None:
        records = [make_record(request_id="ok"), make_record(request_id="bad", status=700)]
        with self.assertRaisesRegex(ValueError, "record 1: status"):
            evaluate_records(RetryPolicy(), records)

    def test_malformed_record_type_reports_index(self) -> None:
        with self.assertRaisesRegex(TypeError, "record 0: record must be a mapping"):
            evaluate_records(RetryPolicy(), ["not-a-record"])


if __name__ == "__main__":
    unittest.main()
