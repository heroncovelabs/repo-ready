import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_retry_policy_115 import (
    DEFAULT_NON_IDEMPOTENT_STATUSES,
    DEFAULT_RETRYABLE_STATUSES,
    REASONS,
    RetryAttempt,
    RetryDecision,
    RetryPolicy,
    backoff_delay_ms,
    evaluate_records,
    evaluate_retry,
)

POLICY = RetryPolicy(max_attempts=4, base_delay_ms=100, max_delay_ms=1_000)


def record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "req-1",
        "status": 503,
        "idempotent": True,
        "attempt": 1,
        "remaining_ms": 5_000,
    }
    base.update(overrides)
    return base


class TestRetryPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.max_attempts, 3)
        self.assertEqual(policy.retryable_statuses, DEFAULT_RETRYABLE_STATUSES)
        self.assertEqual(policy.non_idempotent_statuses, DEFAULT_NON_IDEMPOTENT_STATUSES)
        self.assertLessEqual(DEFAULT_NON_IDEMPOTENT_STATUSES, DEFAULT_RETRYABLE_STATUSES)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            POLICY.max_attempts = 9  # type: ignore[misc]

    def test_boundary_values_accepted(self) -> None:
        policy = RetryPolicy(
            max_attempts=1,
            base_delay_ms=0,
            max_delay_ms=0,
            retryable_statuses=frozenset({100, 599}),
            non_idempotent_statuses=frozenset(),
        )
        self.assertEqual(policy.max_attempts, 1)

    def test_empty_status_sets_never_retry(self) -> None:
        policy = RetryPolicy(retryable_statuses=frozenset(), non_idempotent_statuses=frozenset())
        decision = evaluate_retry(policy, RetryAttempt(503, True, 1, 5_000))
        self.assertEqual(decision.reason, "non_retryable_status")

    def test_invalid_values(self) -> None:
        cases = [
            {"max_attempts": 0},
            {"base_delay_ms": -1},
            {"base_delay_ms": 200, "max_delay_ms": 100},
            {"retryable_statuses": frozenset({99})},
            {"retryable_statuses": frozenset({600})},
            {"non_idempotent_statuses": frozenset({404})},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryPolicy(**kwargs)  # type: ignore[arg-type]

    def test_invalid_types(self) -> None:
        cases = [
            {"max_attempts": True},
            {"max_attempts": 3.0},
            {"base_delay_ms": "100"},
            {"retryable_statuses": {503}},
            {"retryable_statuses": frozenset({"503"})},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                RetryPolicy(**kwargs)  # type: ignore[arg-type]


class TestRetryAttempt(unittest.TestCase):
    def test_invalid_values(self) -> None:
        cases = [
            (99, True, 1, 0),
            (600, True, 1, 0),
            (503, True, 0, 0),
            (503, True, 1, -1),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                RetryAttempt(*args)  # type: ignore[arg-type]

    def test_invalid_types(self) -> None:
        cases = [
            ("503", True, 1, 0),
            (503, 1, 1, 0),
            (503, None, 1, 0),
            (503, True, False, 0),
            (503, True, 1, 1.5),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(TypeError):
                RetryAttempt(*args)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryAttempt(503, True, 1, 0, request_id=7)  # type: ignore[arg-type]


class TestBackoffDelay(unittest.TestCase):
    def test_doubles_then_caps(self) -> None:
        delays = [backoff_delay_ms(POLICY, n) for n in range(1, 7)]
        self.assertEqual(delays, [100, 200, 400, 800, 1_000, 1_000])

    def test_huge_attempt_stays_capped(self) -> None:
        self.assertEqual(backoff_delay_ms(POLICY, 10**9), 1_000)

    def test_zero_base_delay(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        self.assertEqual(backoff_delay_ms(policy, 5), 0)

    def test_rejects_invalid_attempt(self) -> None:
        with self.assertRaises(ValueError):
            backoff_delay_ms(POLICY, 0)
        with self.assertRaises(TypeError):
            backoff_delay_ms(POLICY, "1")  # type: ignore[arg-type]


class TestEvaluateRetry(unittest.TestCase):
    def test_retries_idempotent_server_error(self) -> None:
        decision = evaluate_retry(POLICY, RetryAttempt(503, True, 2, 5_000, "a"))
        self.assertEqual(decision, RetryDecision("a", 2, True, 200, "retry"))

    def test_non_retryable_status(self) -> None:
        for status in (200, 301, 400, 404, 501):
            with self.subTest(status=status):
                decision = evaluate_retry(POLICY, RetryAttempt(status, True, 1, 5_000))
                self.assertFalse(decision.retry)
                self.assertEqual(decision.reason, "non_retryable_status")
                self.assertEqual(decision.delay_ms, 0)

    def test_non_idempotent_only_retries_unprocessed_statuses(self) -> None:
        refused = evaluate_retry(POLICY, RetryAttempt(503, False, 1, 5_000))
        self.assertEqual(refused.reason, "not_idempotent")
        allowed = evaluate_retry(POLICY, RetryAttempt(429, False, 1, 5_000))
        self.assertEqual(allowed.reason, "retry")
        self.assertTrue(allowed.retry)

    def test_attempts_exhausted_at_boundary(self) -> None:
        last_retry = evaluate_retry(POLICY, RetryAttempt(503, True, 3, 5_000))
        self.assertEqual(last_retry.reason, "retry")
        exhausted = evaluate_retry(POLICY, RetryAttempt(503, True, 4, 5_000))
        self.assertEqual(exhausted.reason, "attempts_exhausted")
        self.assertEqual(exhausted.delay_ms, 0)

    def test_single_attempt_policy_never_retries(self) -> None:
        policy = RetryPolicy(max_attempts=1)
        decision = evaluate_retry(policy, RetryAttempt(503, True, 1, 5_000))
        self.assertEqual(decision.reason, "attempts_exhausted")

    def test_deadline_budget_boundary(self) -> None:
        exact = evaluate_retry(POLICY, RetryAttempt(503, True, 1, 100))
        self.assertEqual(exact.reason, "deadline_exceeded")
        self.assertEqual(exact.delay_ms, 0)
        one_more = evaluate_retry(POLICY, RetryAttempt(503, True, 1, 101))
        self.assertEqual(one_more, RetryDecision("", 1, True, 100, "retry"))

    def test_zero_budget_with_zero_delay_is_exceeded(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        decision = evaluate_retry(policy, RetryAttempt(503, True, 1, 0))
        self.assertEqual(decision.reason, "deadline_exceeded")

    def test_check_order(self) -> None:
        # A non-retryable status wins over every later check.
        decision = evaluate_retry(POLICY, RetryAttempt(404, False, 9, 0))
        self.assertEqual(decision.reason, "non_retryable_status")
        decision = evaluate_retry(POLICY, RetryAttempt(500, False, 9, 0))
        self.assertEqual(decision.reason, "not_idempotent")
        decision = evaluate_retry(POLICY, RetryAttempt(500, True, 9, 0))
        self.assertEqual(decision.reason, "attempts_exhausted")

    def test_reasons_cover_all_outcomes(self) -> None:
        self.assertEqual(
            REASONS,
            ("non_retryable_status", "not_idempotent", "attempts_exhausted", "deadline_exceeded", "retry"),
        )


class TestEvaluateRecords(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_records(POLICY, []), [])
        self.assertEqual(evaluate_records(POLICY, iter(())), [])

    def test_sorted_by_id_then_attempt(self) -> None:
        records = [
            record(id="b", attempt=2),
            record(id="a", attempt=3, status=404),
            record(id="b", attempt=1),
            record(id="a", attempt=1, idempotent=False),
        ]
        decisions = evaluate_records(POLICY, records)
        self.assertEqual(
            [(d.request_id, d.attempt, d.reason) for d in decisions],
            [
                ("a", 1, "not_idempotent"),
                ("a", 3, "non_retryable_status"),
                ("b", 1, "retry"),
                ("b", 2, "retry"),
            ],
        )
        self.assertEqual(evaluate_records(POLICY, reversed(records)), decisions)

    def test_malformed_records(self) -> None:
        cases = [
            "not a mapping",
            None,
            {"id": "x"},
            record(extra=1),
            record(id=""),
            record(id="   "),
            record(id=5),
            record(status="503"),
            record(status=700),
            record(idempotent="yes"),
            record(attempt=0),
            record(remaining_ms=-5),
        ]
        for bad in cases:
            with self.subTest(record=bad), self.assertRaisesRegex(ValueError, r"^record 1: "):
                evaluate_records(POLICY, [record(id="ok"), bad])  # type: ignore[list-item]

    def test_duplicate_attempt_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1: duplicate attempt 1 for id 'a'"):
            evaluate_records(POLICY, [record(id="a"), record(id="a", status=500)])

    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_records({"max_attempts": 3}, [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
