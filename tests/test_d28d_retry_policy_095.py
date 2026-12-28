import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_retry_policy_095 import (
    DEFAULT_RETRYABLE_STATUSES,
    REASONS,
    RetryDecision,
    RetryPolicy,
    RetryRequest,
    evaluate_retries,
    evaluate_retry,
)

POLICY = RetryPolicy(max_attempts=4, base_delay_ms=100, max_delay_ms=300)


def record(request_id: str = "req", **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "request_id": request_id,
        "status": 503,
        "idempotent": True,
        "attempt": 1,
        "remaining_ms": 5_000,
    }
    values.update(overrides)
    return values


def decide(**overrides: object) -> RetryDecision:
    return evaluate_retry(RetryRequest(**record(**overrides)), POLICY)  # type: ignore[arg-type]


class TestRetryPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.max_attempts, 3)
        self.assertEqual(policy.retryable_statuses, DEFAULT_RETRYABLE_STATUSES)
        self.assertLessEqual(policy.unsafe_retryable_statuses, policy.retryable_statuses)

    def test_status_collections_are_frozen(self) -> None:
        policy = RetryPolicy(retryable_statuses=[503, 500, 503], unsafe_retryable_statuses=())  # type: ignore[arg-type]
        self.assertEqual(policy.retryable_statuses, frozenset({500, 503}))
        self.assertEqual(policy.unsafe_retryable_statuses, frozenset())

    def test_backoff_doubles_and_caps(self) -> None:
        self.assertEqual([POLICY.backoff_ms(n) for n in range(1, 6)], [100, 200, 300, 300, 300])
        self.assertEqual(POLICY.backoff_ms(10**9), 300)
        self.assertEqual(RetryPolicy(base_delay_ms=0, max_delay_ms=0).backoff_ms(50), 0)

    def test_backoff_rejects_bad_attempt(self) -> None:
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                POLICY.backoff_ms(bad)  # type: ignore[arg-type]

    def test_invalid_policies_raise(self) -> None:
        for kwargs in (
            {"max_attempts": 0},
            {"max_attempts": True},
            {"max_attempts": 2.0},
            {"base_delay_ms": -1},
            {"base_delay_ms": 500, "max_delay_ms": 499},
            {"retryable_statuses": "503"},
            {"retryable_statuses": 503},
            {"retryable_statuses": {99}},
            {"retryable_statuses": {600}},
            {"retryable_statuses": {500}, "unsafe_retryable_statuses": {429}},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryPolicy(**kwargs)  # type: ignore[arg-type]

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            POLICY.max_attempts = 9  # type: ignore[misc]


class TestRetryRequest(unittest.TestCase):
    def test_strips_request_id(self) -> None:
        self.assertEqual(RetryRequest(**record(" a ")).request_id, "a")  # type: ignore[arg-type]

    def test_boundary_values_accepted(self) -> None:
        for overrides in ({"status": 100}, {"status": 599}, {"attempt": 1}, {"remaining_ms": 0}):
            with self.subTest(overrides=overrides):
                RetryRequest(**record(**overrides))  # type: ignore[arg-type]

    def test_invalid_requests_raise(self) -> None:
        for overrides in (
            {"request_id": ""},
            {"request_id": "  "},
            {"request_id": 7},
            {"status": 99},
            {"status": 600},
            {"status": "503"},
            {"status": True},
            {"idempotent": 1},
            {"idempotent": "yes"},
            {"attempt": 0},
            {"remaining_ms": -1},
            {"remaining_ms": 1.0},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                RetryRequest(**record(**overrides))  # type: ignore[arg-type]


class TestEvaluateRetry(unittest.TestCase):
    def test_retries_with_backoff(self) -> None:
        self.assertEqual(
            decide(attempt=2),
            RetryDecision(request_id="req", retry=True, delay_ms=200, reason="retry"),
        )

    def test_success_and_redirect_are_not_errors(self) -> None:
        for status in (100, 200, 304, 399):
            with self.subTest(status=status):
                self.assertEqual(decide(status=status).reason, "not_error")

    def test_non_retryable_status(self) -> None:
        for status in (400, 401, 404, 501, 599):
            with self.subTest(status=status):
                decision = decide(status=status)
                self.assertFalse(decision.retry)
                self.assertEqual(decision.delay_ms, 0)
                self.assertEqual(decision.reason, "status_not_retryable")

    def test_idempotency_gate(self) -> None:
        self.assertEqual(decide(status=500, idempotent=False).reason, "not_idempotent")
        self.assertEqual(decide(status=504, idempotent=False).reason, "not_idempotent")
        self.assertTrue(decide(status=429, idempotent=False).retry)
        self.assertTrue(decide(status=500, idempotent=True).retry)

    def test_attempt_boundary(self) -> None:
        self.assertTrue(decide(attempt=3).retry)
        self.assertEqual(decide(attempt=4).reason, "attempts_exhausted")
        self.assertEqual(decide(attempt=99).reason, "attempts_exhausted")

    def test_single_attempt_policy_never_retries(self) -> None:
        request = RetryRequest(**record())  # type: ignore[arg-type]
        decision = evaluate_retry(request, RetryPolicy(max_attempts=1))
        self.assertEqual(decision.reason, "attempts_exhausted")

    def test_deadline_boundary(self) -> None:
        self.assertEqual(decide(remaining_ms=101).delay_ms, 100)
        self.assertEqual(decide(remaining_ms=100).reason, "deadline_exceeded")
        self.assertEqual(decide(remaining_ms=0).reason, "deadline_exceeded")

    def test_zero_delay_needs_some_budget(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        exhausted = RetryRequest(**record(remaining_ms=0))  # type: ignore[arg-type]
        available = RetryRequest(**record(remaining_ms=1))  # type: ignore[arg-type]
        self.assertEqual(evaluate_retry(exhausted, policy).reason, "deadline_exceeded")
        self.assertEqual(evaluate_retry(available, policy).delay_ms, 0)

    def test_check_order_reports_first_failure(self) -> None:
        decision = decide(status=500, idempotent=False, attempt=99, remaining_ms=0)
        self.assertEqual(decision.reason, "not_idempotent")
        self.assertEqual(decide(attempt=99, remaining_ms=0).reason, "attempts_exhausted")

    def test_reasons_are_known(self) -> None:
        for status in (200, 404, 500, 503):
            for idempotent in (True, False):
                with self.subTest(status=status, idempotent=idempotent):
                    self.assertIn(decide(status=status, idempotent=idempotent).reason, REASONS)

    def test_rejects_wrong_argument_types(self) -> None:
        request = RetryRequest(**record())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry(record(), POLICY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry(request, {"max_attempts": 3})  # type: ignore[arg-type]


class TestEvaluateRetries(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_retries([], POLICY), [])
        self.assertEqual(evaluate_retries(iter(()), POLICY), [])

    def test_ordered_by_request_id(self) -> None:
        records = [
            record("c", status=404),
            record("a", attempt=2),
            record("b", idempotent=False, status=502),
        ]
        decisions = evaluate_retries(records, POLICY)
        self.assertEqual(
            [(d.request_id, d.retry, d.delay_ms, d.reason) for d in decisions],
            [
                ("a", True, 200, "retry"),
                ("b", False, 0, "not_idempotent"),
                ("c", False, 0, "status_not_retryable"),
            ],
        )

    def test_order_independent_of_input_order(self) -> None:
        records = [record(name, attempt=n) for n, name in enumerate(("z", "m", "a"), start=1)]
        forward = evaluate_retries(records, POLICY)
        backward = evaluate_retries(reversed(records), POLICY)
        self.assertEqual(forward, backward)

    def test_accepts_generator_input(self) -> None:
        decisions = evaluate_retries((record(name) for name in ("b", "a")), POLICY)
        self.assertEqual([d.request_id for d in decisions], ["a", "b"])

    def test_duplicate_request_ids_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate request_id 'a'"):
            evaluate_retries([record("a"), record(" a ")], POLICY)

    def test_malformed_records_raise(self) -> None:
        missing = record()
        del missing["remaining_ms"]
        for bad, message in (
            ("not a mapping", "record 0 must be a mapping"),
            (missing, "record 0 is missing remaining_ms"),
            ({**record(), "extra": 1}, "record 0 has unknown keys extra"),
            (record(status="503"), "record 0: status must be an integer"),
            (record(idempotent=None), "record 0: idempotent must be a bool"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                evaluate_retries([bad], POLICY)  # type: ignore[list-item]

    def test_error_reports_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1: attempt must be >= 1"):
            evaluate_retries([record("a"), record("b", attempt=0)], POLICY)

    def test_decision_is_frozen(self) -> None:
        (decision,) = evaluate_retries([record()], POLICY)
        with self.assertRaises(FrozenInstanceError):
            decision.retry = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
