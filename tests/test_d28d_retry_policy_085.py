import unittest

from repo_ready.d28d_retry_policy_085 import (
    MAX_ATTEMPTS_LIMIT,
    AttemptRecord,
    RetryDecision,
    RetryPolicy,
    RetryPolicyError,
    evaluate_retries,
    evaluate_retry,
    parse_policy,
    parse_record,
)


def record(**changes: object) -> AttemptRecord:
    values = {
        "request_id": "req",
        "status_code": 503,
        "attempt": 1,
        "idempotent": True,
        "remaining_deadline_ms": 60_000,
    }
    values.update(changes)
    return AttemptRecord(**values)


class TestEvaluateRetry(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(evaluate_retry(RetryPolicy(), record()), RetryDecision("req", 1, True, "retry", 100))

    def test_backoff_grows_and_is_capped(self) -> None:
        policy = RetryPolicy(max_attempts=6, max_delay_ms=500)
        delays = [evaluate_retry(policy, record(attempt=n)).delay_ms for n in range(1, 6)]
        self.assertEqual(delays, [100, 200, 400, 500, 500])

    def test_retry_after(self) -> None:
        policy = RetryPolicy(max_delay_ms=500)
        self.assertEqual(evaluate_retry(policy, record(retry_after_ms=0)).delay_ms, 100)
        self.assertEqual(evaluate_retry(policy, record(retry_after_ms=900)).delay_ms, 900)

    def test_stop_reasons(self) -> None:
        cases = (
            ({"status_code": 200}, "status_not_retryable"),
            ({"status_code": 404}, "status_not_retryable"),
            ({"idempotent": False}, "not_idempotent"),
            ({"attempt": 3}, "attempts_exhausted"),
            ({"attempt": 10**9}, "attempts_exhausted"),
            ({"remaining_deadline_ms": 0}, "deadline_exceeded"),
            ({"remaining_deadline_ms": 100}, "deadline_exceeded"),
            ({"retry_after_ms": 60_000}, "deadline_exceeded"),
        )
        for changes, reason in cases:
            with self.subTest(changes=changes):
                decision = evaluate_retry(RetryPolicy(), record(**changes))
                self.assertEqual((decision.retry, decision.reason, decision.delay_ms), (False, reason, None))

    def test_boundaries_that_retry(self) -> None:
        self.assertTrue(evaluate_retry(RetryPolicy(), record(remaining_deadline_ms=101)).retry)
        self.assertTrue(evaluate_retry(RetryPolicy(), record(attempt=2)).retry)
        opted_in = RetryPolicy(retry_non_idempotent=True)
        self.assertTrue(evaluate_retry(opted_in, record(idempotent=False)).retry)

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(RetryPolicyError):
            evaluate_retry({}, record())
        with self.assertRaises(RetryPolicyError):
            evaluate_retry(RetryPolicy(), {})


class TestEvaluateRetries(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(evaluate_retries(RetryPolicy(), []), ())

    def test_order_does_not_depend_on_input(self) -> None:
        records = [record(request_id="b"), record(request_id="a", attempt=2), record(request_id="a")]
        result = evaluate_retries(RetryPolicy(), records)
        self.assertEqual([(d.request_id, d.attempt) for d in result], [("a", 1), ("a", 2), ("b", 1)])
        self.assertEqual(result, evaluate_retries(RetryPolicy(), reversed(records)))

    def test_rejects_invalid_input(self) -> None:
        for records in (None, "", {}, [None], [record(), record(status_code=500)]):
            with self.subTest(records=records):
                with self.assertRaises(RetryPolicyError):
                    evaluate_retries(RetryPolicy(), records)
        with self.assertRaises(RetryPolicyError):
            evaluate_retries(None, [])


class TestValidation(unittest.TestCase):
    def test_policy_values(self) -> None:
        cases = (
            {"max_attempts": 0},
            {"max_attempts": MAX_ATTEMPTS_LIMIT + 1},
            {"max_attempts": True},
            {"base_delay_ms": -1},
            {"base_delay_ms": 2, "max_delay_ms": 1},
            {"max_delay_ms": 1.5},
            {"multiplier": 0},
            {"retry_non_idempotent": 1},
            {"retryable_statuses": "503"},
            {"retryable_statuses": [399]},
            {"retryable_statuses": [600]},
            {"retryable_statuses": [None]},
            {"retryable_statuses": [503, 503]},
        )
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(RetryPolicyError):
                    RetryPolicy(**values)

    def test_record_values(self) -> None:
        cases = (
            {"request_id": ""},
            {"request_id": " a"},
            {"request_id": 1},
            {"status_code": 99},
            {"status_code": 600},
            {"status_code": "503"},
            {"attempt": 0},
            {"idempotent": "yes"},
            {"remaining_deadline_ms": -1},
            {"retry_after_ms": -1},
        )
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(RetryPolicyError):
                    record(**values)

    def test_parsing(self) -> None:
        self.assertEqual(parse_policy({}), RetryPolicy())
        self.assertEqual(parse_policy({"retryable_statuses": [503, 429]}).retryable_statuses, (429, 503))
        data = {
            "request_id": "req",
            "status_code": 503,
            "attempt": 1,
            "idempotent": True,
            "remaining_deadline_ms": 60_000,
        }
        self.assertEqual(parse_record(data), record())
        for parse, bad in (
            (parse_policy, None),
            (parse_policy, {"jitter": 1}),
            (parse_record, []),
            (parse_record, {}),
            (parse_record, {**data, "extra": 1}),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(RetryPolicyError):
                    parse(bad)


if __name__ == "__main__":
    unittest.main()
