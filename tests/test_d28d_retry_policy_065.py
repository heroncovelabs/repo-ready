import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_retry_policy_065 import (
    DEFAULT_RETRYABLE_STATUSES,
    MAX_ATTEMPTS_LIMIT,
    RetryDecision,
    RetryPolicy,
    RetryPolicyError,
    evaluate_retry,
)


class TestRetryPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.retryable_statuses, DEFAULT_RETRYABLE_STATUSES)
        self.assertEqual(policy.max_attempts, 3)
        self.assertFalse(policy.retry_non_idempotent)
        self.assertEqual(policy.min_budget_s, 0.0)
        self.assertEqual(policy.base_backoff_s, 0.5)

    def test_statuses_normalized_sorted_unique(self) -> None:
        policy = RetryPolicy(retryable_statuses=[503, 429, 503])
        self.assertEqual(policy.retryable_statuses, (429, 503))

    def test_status_boundaries_accepted(self) -> None:
        policy = RetryPolicy(retryable_statuses=(100, 599))
        self.assertEqual(policy.retryable_statuses, (100, 599))

    def test_invalid_statuses(self) -> None:
        for value in ("503", 503, None):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryPolicy(retryable_statuses=value)
        for status in (99, 600, True, "500", 500.0):
            with self.subTest(status=status):
                with self.assertRaises(RetryPolicyError):
                    RetryPolicy(retryable_statuses=(status,))

    def test_empty_statuses_allowed(self) -> None:
        self.assertEqual(RetryPolicy(retryable_statuses=()).retryable_statuses, ())

    def test_max_attempts_bounds(self) -> None:
        self.assertEqual(RetryPolicy(max_attempts=1).max_attempts, 1)
        self.assertEqual(
            RetryPolicy(max_attempts=MAX_ATTEMPTS_LIMIT).max_attempts, MAX_ATTEMPTS_LIMIT
        )
        for value in (0, -1, MAX_ATTEMPTS_LIMIT + 1, True, 2.0, "3"):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryPolicy(max_attempts=value)

    def test_retry_non_idempotent_must_be_bool(self) -> None:
        with self.assertRaises(RetryPolicyError):
            RetryPolicy(retry_non_idempotent=1)

    def test_budget_and_backoff_validation(self) -> None:
        self.assertEqual(RetryPolicy(min_budget_s=0, base_backoff_s=0).base_backoff_s, 0)
        for field in ("min_budget_s", "base_backoff_s"):
            for value in (-0.1, float("nan"), float("inf"), True, "1"):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RetryPolicyError):
                        RetryPolicy(**{field: value})

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            RetryPolicy().max_attempts = 9  # type: ignore[misc]


class TestEvaluateRetry(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RetryPolicy(
            retryable_statuses=(429, 503),
            max_attempts=3,
            retry_non_idempotent=False,
            min_budget_s=1.0,
            base_backoff_s=0.5,
        )

    def evaluate(self, **overrides) -> RetryDecision:
        values = {
            "status": 503,
            "idempotent": True,
            "remaining_budget_s": 10.0,
            "attempt": 1,
        }
        values.update(overrides)
        return evaluate_retry(self.policy, **values)

    def test_retry_with_first_backoff(self) -> None:
        self.assertEqual(self.evaluate(), RetryDecision(True, "retry", 0.5))

    def test_backoff_doubles_per_attempt(self) -> None:
        self.assertEqual(self.evaluate(attempt=2).delay_s, 1.0)

    def test_status_not_retryable(self) -> None:
        self.assertEqual(
            self.evaluate(status=500), RetryDecision(False, "status_not_retryable", 0.0)
        )

    def test_non_idempotent_blocked_by_default(self) -> None:
        self.assertEqual(
            self.evaluate(idempotent=False), RetryDecision(False, "non_idempotent", 0.0)
        )

    def test_non_idempotent_allowed_when_enabled(self) -> None:
        policy = RetryPolicy(
            retryable_statuses=(503,), retry_non_idempotent=True, base_backoff_s=0.5
        )
        decision = evaluate_retry(
            policy, status=503, idempotent=False, remaining_budget_s=5, attempt=1
        )
        self.assertEqual(decision, RetryDecision(True, "retry", 0.5))

    def test_attempts_exhausted_at_max(self) -> None:
        self.assertEqual(
            self.evaluate(attempt=3), RetryDecision(False, "attempts_exhausted", 0.0)
        )

    def test_last_allowed_attempt_before_limit(self) -> None:
        self.assertEqual(self.evaluate(attempt=2).reason, "retry")

    def test_budget_exactly_enough_retries(self) -> None:
        # needs min_budget 1.0 + delay 0.5 = 1.5
        self.assertTrue(self.evaluate(remaining_budget_s=1.5).retry)

    def test_budget_just_short_is_rejected(self) -> None:
        self.assertEqual(
            self.evaluate(remaining_budget_s=1.4),
            RetryDecision(False, "budget_exhausted", 0.0),
        )

    def test_zero_budget_rejected(self) -> None:
        self.assertEqual(self.evaluate(remaining_budget_s=0).reason, "budget_exhausted")

    def test_check_order_status_before_idempotency(self) -> None:
        self.assertEqual(
            self.evaluate(status=404, idempotent=False).reason, "status_not_retryable"
        )

    def test_check_order_attempts_before_budget(self) -> None:
        self.assertEqual(
            self.evaluate(attempt=3, remaining_budget_s=0).reason, "attempts_exhausted"
        )

    def test_zero_backoff_and_budget(self) -> None:
        policy = RetryPolicy(retryable_statuses=(503,), min_budget_s=0, base_backoff_s=0)
        decision = evaluate_retry(
            policy, status=503, idempotent=True, remaining_budget_s=0, attempt=1
        )
        self.assertEqual(decision, RetryDecision(True, "retry", 0.0))

    def test_invalid_inputs(self) -> None:
        cases = [
            {"status": 99},
            {"status": 600},
            {"status": True},
            {"idempotent": "yes"},
            {"remaining_budget_s": -1},
            {"remaining_budget_s": float("nan")},
            {"attempt": 0},
            {"attempt": True},
            {"attempt": 1.0},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(RetryPolicyError):
                    self.evaluate(**overrides)

    def test_empty_status_list_never_retries(self) -> None:
        policy = RetryPolicy(retryable_statuses=())
        decision = evaluate_retry(
            policy, status=503, idempotent=True, remaining_budget_s=10, attempt=1
        )
        self.assertEqual(decision, RetryDecision(False, "status_not_retryable", 0.0))

    def test_single_attempt_policy_never_retries(self) -> None:
        policy = RetryPolicy(retryable_statuses=(503,), max_attempts=1)
        decision = evaluate_retry(
            policy, status=503, idempotent=True, remaining_budget_s=10, attempt=1
        )
        self.assertEqual(decision, RetryDecision(False, "attempts_exhausted", 0.0))

    def test_status_absent_from_middle_of_list_is_rejected(self) -> None:
        self.assertEqual(self.evaluate(status=502).reason, "status_not_retryable")

    def test_policy_type_checked(self) -> None:
        with self.assertRaises(RetryPolicyError):
            evaluate_retry(
                "policy", status=503, idempotent=True, remaining_budget_s=1, attempt=1
            )

    def test_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(status=0)


if __name__ == "__main__":
    unittest.main()
