import unittest

from repo_ready.d28d_retry_policy_025 import (
    DEFAULT_RETRY_STATUSES,
    REASON_ATTEMPTS_EXHAUSTED,
    REASON_DEADLINE_EXHAUSTED,
    REASON_NON_IDEMPOTENT,
    REASON_RETRY,
    REASON_STATUS_NOT_RETRYABLE,
    RetryDecision,
    RetryPolicy,
    RetryPolicyError,
    RetryRequest,
    evaluate_many,
    evaluate_retry,
)


class TestRetryPolicyValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.max_attempts, 3)
        self.assertEqual(policy.retry_statuses, DEFAULT_RETRY_STATUSES)
        self.assertFalse(policy.retry_non_idempotent)
        self.assertEqual(policy.base_delay_seconds, 0.5)
        self.assertEqual(policy.max_delay_seconds, 30.0)

    def test_statuses_are_sorted(self) -> None:
        policy = RetryPolicy(retry_statuses=[503, 429, 500])
        self.assertEqual(policy.retry_statuses, (429, 500, 503))

    def test_rejects_bad_max_attempts(self) -> None:
        for value in (0, -1, True, 2.0, "3"):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryPolicy(max_attempts=value)

    def test_max_attempts_one_is_allowed(self) -> None:
        self.assertEqual(RetryPolicy(max_attempts=1).max_attempts, 1)

    def test_rejects_bad_status_lists(self) -> None:
        for value in ("503", b"503", None, 503, {500}):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryPolicy(retry_statuses=value)

    def test_rejects_bad_status_entries(self) -> None:
        for value in ([99], [600], [True], [503.0], ["503"]):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryPolicy(retry_statuses=value)

    def test_status_bounds_are_inclusive(self) -> None:
        self.assertEqual(RetryPolicy(retry_statuses=[100, 599]).retry_statuses, (100, 599))

    def test_rejects_duplicate_statuses(self) -> None:
        with self.assertRaises(RetryPolicyError):
            RetryPolicy(retry_statuses=[500, 500])

    def test_empty_status_list_is_allowed(self) -> None:
        self.assertEqual(RetryPolicy(retry_statuses=[]).retry_statuses, ())

    def test_rejects_bad_flag(self) -> None:
        with self.assertRaises(RetryPolicyError):
            RetryPolicy(retry_non_idempotent=1)  # type: ignore[arg-type]

    def test_rejects_bad_delays(self) -> None:
        for field in ("base_delay_seconds", "max_delay_seconds"):
            for value in (-1, float("nan"), float("inf"), True, "1"):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RetryPolicyError):
                        RetryPolicy(**{field: value})

    def test_base_cannot_exceed_max(self) -> None:
        with self.assertRaises(RetryPolicyError):
            RetryPolicy(base_delay_seconds=2, max_delay_seconds=1)

    def test_delay_for_doubles_then_caps(self) -> None:
        policy = RetryPolicy(base_delay_seconds=1, max_delay_seconds=5)
        self.assertEqual([policy.delay_for(n) for n in (1, 2, 3, 4, 5)], [1, 2, 4, 5, 5])

    def test_delay_for_huge_attempt_stays_capped(self) -> None:
        policy = RetryPolicy(base_delay_seconds=0.5, max_delay_seconds=30)
        self.assertEqual(policy.delay_for(10**6), 30.0)

    def test_delay_for_rejects_bad_attempt(self) -> None:
        for value in (0, -2, False, 1.0):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryPolicy().delay_for(value)


class TestRetryRequestValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        request = RetryRequest(status=503)
        self.assertEqual(request.attempt, 1)
        self.assertTrue(request.idempotent)
        self.assertIsNone(request.remaining_budget_seconds)

    def test_rejects_bad_status(self) -> None:
        for value in (99, 600, True, "500", None):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryRequest(status=value)  # type: ignore[arg-type]

    def test_rejects_bad_attempt(self) -> None:
        with self.assertRaises(RetryPolicyError):
            RetryRequest(status=500, attempt=0)

    def test_rejects_bad_budget(self) -> None:
        for value in (-0.1, float("nan"), "5", False):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryRequest(status=500, remaining_budget_seconds=value)

    def test_zero_budget_is_allowed(self) -> None:
        self.assertEqual(
            RetryRequest(status=500, remaining_budget_seconds=0).remaining_budget_seconds, 0.0
        )


class TestEvaluateRetry(unittest.TestCase):
    def test_retryable_status_retries_with_first_delay(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=503))
        self.assertEqual(decision, RetryDecision(True, REASON_RETRY, 0.5))

    def test_second_attempt_uses_doubled_delay(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=503, attempt=2))
        self.assertEqual(decision, RetryDecision(True, REASON_RETRY, 1.0))

    def test_last_allowed_attempt_is_exhausted(self) -> None:
        decision = evaluate_retry(RetryPolicy(max_attempts=3), RetryRequest(status=503, attempt=3))
        self.assertEqual(decision, RetryDecision(False, REASON_ATTEMPTS_EXHAUSTED, 0.0))

    def test_single_attempt_policy_never_retries(self) -> None:
        decision = evaluate_retry(RetryPolicy(max_attempts=1), RetryRequest(status=500))
        self.assertFalse(decision.retry)
        self.assertEqual(decision.reason, REASON_ATTEMPTS_EXHAUSTED)

    def test_non_retryable_status(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=404))
        self.assertEqual(decision, RetryDecision(False, REASON_STATUS_NOT_RETRYABLE, 0.0))

    def test_attempt_limit_checked_before_status(self) -> None:
        decision = evaluate_retry(RetryPolicy(max_attempts=2), RetryRequest(status=404, attempt=2))
        self.assertEqual(decision.reason, REASON_ATTEMPTS_EXHAUSTED)

    def test_non_idempotent_blocked_by_default(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=503, idempotent=False))
        self.assertEqual(decision, RetryDecision(False, REASON_NON_IDEMPOTENT, 0.0))

    def test_non_idempotent_allowed_when_policy_opts_in(self) -> None:
        policy = RetryPolicy(retry_non_idempotent=True)
        decision = evaluate_retry(policy, RetryRequest(status=503, idempotent=False))
        self.assertEqual(decision, RetryDecision(True, REASON_RETRY, 0.5))

    def test_deadline_budget_smaller_than_delay_stops(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=503, remaining_budget_seconds=0.4))
        self.assertEqual(decision, RetryDecision(False, REASON_DEADLINE_EXHAUSTED, 0.0))

    def test_deadline_budget_equal_to_delay_stops(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=503, remaining_budget_seconds=0.5))
        self.assertEqual(decision.reason, REASON_DEADLINE_EXHAUSTED)

    def test_deadline_budget_larger_than_delay_retries(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=503, remaining_budget_seconds=0.6))
        self.assertEqual(decision, RetryDecision(True, REASON_RETRY, 0.5))

    def test_no_budget_means_no_deadline(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=503, remaining_budget_seconds=None))
        self.assertTrue(decision.retry)

    def test_attempt_limit_wins_over_zero_budget(self) -> None:
        decision = evaluate_retry(
            RetryPolicy(max_attempts=2),
            RetryRequest(status=503, attempt=2, remaining_budget_seconds=0),
        )
        self.assertEqual(decision.reason, REASON_ATTEMPTS_EXHAUSTED)

    def test_status_checked_before_idempotency(self) -> None:
        decision = evaluate_retry(RetryPolicy(), RetryRequest(status=404, idempotent=False))
        self.assertEqual(decision.reason, REASON_STATUS_NOT_RETRYABLE)

    def test_idempotency_checked_before_deadline(self) -> None:
        decision = evaluate_retry(
            RetryPolicy(), RetryRequest(status=503, idempotent=False, remaining_budget_seconds=0)
        )
        self.assertEqual(decision.reason, REASON_NON_IDEMPOTENT)

    def test_rejects_non_boolean_idempotent_flag(self) -> None:
        for value in (1, 0, None, "yes"):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    RetryRequest(status=503, idempotent=value)  # type: ignore[arg-type]

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(RetryPolicyError):
            evaluate_retry("policy", RetryRequest(status=503))  # type: ignore[arg-type]
        with self.assertRaises(RetryPolicyError):
            evaluate_retry(RetryPolicy(), 503)  # type: ignore[arg-type]


class TestEvaluateMany(unittest.TestCase):
    def test_preserves_order(self) -> None:
        policy = RetryPolicy()
        requests = [
            RetryRequest(status=503),
            RetryRequest(status=404),
            RetryRequest(status=429, attempt=3),
        ]
        decisions = evaluate_many(policy, requests)
        self.assertEqual(
            [d.reason for d in decisions],
            [REASON_RETRY, REASON_STATUS_NOT_RETRYABLE, REASON_ATTEMPTS_EXHAUSTED],
        )

    def test_empty_sequence_gives_empty_tuple(self) -> None:
        self.assertEqual(evaluate_many(RetryPolicy(), []), ())

    def test_rejects_non_sequence(self) -> None:
        for value in ("abc", None, RetryRequest(status=500)):
            with self.subTest(value=value):
                with self.assertRaises(RetryPolicyError):
                    evaluate_many(RetryPolicy(), value)  # type: ignore[arg-type]

    def test_bad_item_after_valid_ones_is_rejected(self) -> None:
        requests = [RetryRequest(status=503), RetryRequest(status=429, attempt=2), 503]
        with self.assertRaises(RetryPolicyError):
            evaluate_many(RetryPolicy(), requests)  # type: ignore[arg-type]

    def test_last_item_decided_independently(self) -> None:
        decisions = evaluate_many(
            RetryPolicy(), [RetryRequest(status=503), RetryRequest(status=503, attempt=3)]
        )
        self.assertEqual(decisions[-1].reason, REASON_ATTEMPTS_EXHAUSTED)
        self.assertEqual(decisions[0].reason, REASON_RETRY)

    def test_rejects_non_request_item(self) -> None:
        with self.assertRaises(RetryPolicyError):
            evaluate_many(RetryPolicy(), [RetryRequest(status=500), 500])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
