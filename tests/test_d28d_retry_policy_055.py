import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_retry_policy_055 import (
    DEFAULT_RETRY_STATUSES,
    RetryDecision,
    RetryPolicy,
    RetryReason,
    backoff_delay_ms,
    evaluate_retry,
)


class TestRetryPolicyValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.max_attempts, 3)
        self.assertEqual(policy.base_delay_ms, 100)
        self.assertEqual(policy.max_delay_ms, 5000)
        self.assertEqual(policy.retry_statuses, DEFAULT_RETRY_STATUSES)
        self.assertEqual(policy.retry_on_non_idempotent, ())

    def test_statuses_are_sorted_and_deduplicated_by_validation(self) -> None:
        policy = RetryPolicy(retry_statuses=[503, 429], retry_on_non_idempotent=[503])
        self.assertEqual(policy.retry_statuses, (429, 503))
        self.assertEqual(policy.retry_on_non_idempotent, (503,))

    def test_duplicate_statuses_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy(retry_statuses=(500, 500))

    def test_string_statuses_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy(retry_statuses="500")  # type: ignore[arg-type]

    def test_status_out_of_range_rejected(self) -> None:
        for bad in (99, 600, 0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryPolicy(retry_statuses=(bad,))

    def test_status_bool_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy(retry_statuses=(True,))  # type: ignore[arg-type]

    def test_non_idempotent_must_be_subset(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy(retry_statuses=(500,), retry_on_non_idempotent=(503,))

    def test_max_attempts_bounds(self) -> None:
        self.assertEqual(RetryPolicy(max_attempts=1).max_attempts, 1)
        for bad in (0, -2, 2.0, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryPolicy(max_attempts=bad)  # type: ignore[arg-type]

    def test_delay_validation(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy(base_delay_ms=-1)
        with self.assertRaises(ValueError):
            RetryPolicy(max_delay_ms=-1)
        with self.assertRaises(ValueError):
            RetryPolicy(base_delay_ms=200, max_delay_ms=100)
        self.assertEqual(RetryPolicy(base_delay_ms=0, max_delay_ms=0).max_delay_ms, 0)

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            RetryPolicy().max_attempts = 5  # type: ignore[misc]


class TestBackoffDelay(unittest.TestCase):
    def test_exponential_growth(self) -> None:
        policy = RetryPolicy(base_delay_ms=100, max_delay_ms=10_000)
        self.assertEqual([backoff_delay_ms(policy, a) for a in (1, 2, 3, 4)], [100, 200, 400, 800])

    def test_cap_applies(self) -> None:
        policy = RetryPolicy(base_delay_ms=100, max_delay_ms=300)
        self.assertEqual([backoff_delay_ms(policy, a) for a in (1, 2, 3, 4)], [100, 200, 300, 300])

    def test_zero_base_delay(self) -> None:
        self.assertEqual(backoff_delay_ms(RetryPolicy(base_delay_ms=0), 5), 0)

    def test_huge_attempt_is_capped(self) -> None:
        policy = RetryPolicy(base_delay_ms=1, max_delay_ms=7)
        self.assertEqual(backoff_delay_ms(policy, 10_000), 7)

    def test_attempt_must_be_positive(self) -> None:
        for bad in (0, -1, 1.0, False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                backoff_delay_ms(RetryPolicy(), bad)  # type: ignore[arg-type]


class TestEvaluateRetry(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RetryPolicy(
            max_attempts=3,
            base_delay_ms=100,
            max_delay_ms=1000,
            retry_statuses=(429, 500, 503),
            retry_on_non_idempotent=(429,),
        )

    def call(self, **overrides) -> RetryDecision:
        params = {"status": 503, "idempotent": True, "attempt": 1, "remaining_budget_ms": 5000}
        params.update(overrides)
        return evaluate_retry(self.policy, **params)

    def test_idempotent_retryable_status_retries_with_delay(self) -> None:
        decision = self.call(status=503, attempt=2)
        self.assertEqual(decision, RetryDecision(True, RetryReason.RETRY, 200))

    def test_first_attempt_delay(self) -> None:
        self.assertEqual(self.call().delay_ms, 100)

    def test_max_attempts_reached(self) -> None:
        decision = self.call(attempt=3)
        self.assertEqual(decision, RetryDecision(False, RetryReason.MAX_ATTEMPTS_REACHED, 0))

    def test_status_not_retryable(self) -> None:
        decision = self.call(status=404)
        self.assertEqual(decision, RetryDecision(False, RetryReason.STATUS_NOT_RETRYABLE, 0))

    def test_non_idempotent_only_allowed_statuses(self) -> None:
        self.assertEqual(
            self.call(status=429, idempotent=False),
            RetryDecision(True, RetryReason.RETRY, 100),
        )
        self.assertEqual(
            self.call(status=500, idempotent=False),
            RetryDecision(False, RetryReason.NON_IDEMPOTENT, 0),
        )

    def test_deadline_exceeded_reports_needed_delay(self) -> None:
        decision = self.call(attempt=2, remaining_budget_ms=199)
        self.assertEqual(decision, RetryDecision(False, RetryReason.DEADLINE_EXCEEDED, 200))

    def test_budget_exactly_equal_to_delay_retries(self) -> None:
        decision = self.call(attempt=2, remaining_budget_ms=200)
        self.assertTrue(decision.retry)

    def test_zero_budget_with_zero_delay_retries(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0, retry_statuses=(500,))
        decision = evaluate_retry(
            policy, status=500, idempotent=True, attempt=1, remaining_budget_ms=0
        )
        self.assertEqual(decision, RetryDecision(True, RetryReason.RETRY, 0))

    def test_float_budget_accepted(self) -> None:
        self.assertTrue(self.call(remaining_budget_ms=100.0).retry)

    def test_order_of_checks_attempts_before_status(self) -> None:
        decision = self.call(status=404, attempt=3)
        self.assertEqual(decision.reason, RetryReason.MAX_ATTEMPTS_REACHED)

    def test_malformed_inputs_rejected(self) -> None:
        bad_calls = [
            {"status": 99},
            {"status": "503"},
            {"status": True},
            {"idempotent": 1},
            {"attempt": 0},
            {"attempt": 1.5},
            {"remaining_budget_ms": -1},
            {"remaining_budget_ms": float("nan")},
            {"remaining_budget_ms": "10"},
            {"remaining_budget_ms": True},
        ]
        for overrides in bad_calls:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.call(**overrides)

    def test_empty_retry_statuses_never_retry(self) -> None:
        policy = RetryPolicy(retry_statuses=())
        decision = evaluate_retry(
            policy, status=503, idempotent=True, attempt=1, remaining_budget_ms=10_000
        )
        self.assertEqual(decision, RetryDecision(False, RetryReason.STATUS_NOT_RETRYABLE, 0))

    def test_last_allowed_attempt_still_retries(self) -> None:
        decision = self.call(attempt=2, remaining_budget_ms=200)
        self.assertEqual(decision, RetryDecision(True, RetryReason.RETRY, 200))

    def test_non_idempotent_allowed_status_over_budget_reports_deadline(self) -> None:
        decision = self.call(status=429, idempotent=False, attempt=2, remaining_budget_ms=50)
        self.assertEqual(decision, RetryDecision(False, RetryReason.DEADLINE_EXCEEDED, 200))

    def test_policy_type_checked(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry(
                None,  # type: ignore[arg-type]
                status=500,
                idempotent=True,
                attempt=1,
                remaining_budget_ms=1,
            )

    def test_keyword_only_arguments(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry(self.policy, 503, True, 1, 1000)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
