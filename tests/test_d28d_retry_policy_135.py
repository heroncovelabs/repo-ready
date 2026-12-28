import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_retry_policy_135 import (
    DEFAULT_RETRYABLE_STATUSES,
    DEFAULT_UNPROCESSED_STATUSES,
    REASONS,
    RetryDecision,
    RetryPolicy,
    evaluate_retries,
    evaluate_retry,
)

POLICY = RetryPolicy(max_attempts=4, base_delay_ms=100, max_delay_ms=1_000, multiplier=2.0)


def decide(status: int = 503, attempt: int = 1, idempotent: bool = True, remaining_ms: int = 10_000) -> RetryDecision:
    return evaluate_retry(
        POLICY, status=status, attempt=attempt, idempotent=idempotent, remaining_ms=remaining_ms
    )


def record(request_id: str = "a", **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": request_id,
        "status": 503,
        "attempt": 1,
        "idempotent": True,
        "remaining_ms": 10_000,
    }
    base.update(overrides)
    return base


class TestRetryPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.max_attempts, 3)
        self.assertEqual(policy.retryable_statuses, DEFAULT_RETRYABLE_STATUSES)
        self.assertEqual(policy.unprocessed_statuses, DEFAULT_UNPROCESSED_STATUSES)
        self.assertLessEqual(DEFAULT_UNPROCESSED_STATUSES, DEFAULT_RETRYABLE_STATUSES)

    def test_status_iterables_are_normalized_to_frozensets(self) -> None:
        policy = RetryPolicy(retryable_statuses=[503, 500, 503], unprocessed_statuses=(503,))  # type: ignore[arg-type]
        self.assertEqual(policy.retryable_statuses, frozenset({500, 503}))
        self.assertIsInstance(policy.unprocessed_statuses, frozenset)

    def test_exponential_delay_is_capped(self) -> None:
        self.assertEqual([POLICY.delay_ms(n) for n in range(1, 7)], [100, 200, 400, 800, 1_000, 1_000])

    def test_delay_with_fractional_multiplier_truncates(self) -> None:
        policy = RetryPolicy(base_delay_ms=100, multiplier=1.5)
        self.assertEqual([policy.delay_ms(n) for n in (1, 2, 3)], [100, 150, 225])

    def test_delay_boundaries(self) -> None:
        self.assertEqual(RetryPolicy(base_delay_ms=0, max_delay_ms=0).delay_ms(5), 0)
        self.assertEqual(RetryPolicy(multiplier=1).delay_ms(10), 100)
        self.assertEqual(RetryPolicy(max_delay_ms=500).delay_ms(10_000), 500)

    def test_delay_rejects_invalid_attempt(self) -> None:
        for bad in (0, -1, True, 1.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                POLICY.delay_ms(bad)  # type: ignore[arg-type]

    def test_invalid_policies_raise(self) -> None:
        for kwargs in (
            {"max_attempts": 0},
            {"max_attempts": True},
            {"max_attempts": 2.0},
            {"base_delay_ms": -1},
            {"base_delay_ms": 200, "max_delay_ms": 100},
            {"multiplier": 0.5},
            {"multiplier": float("inf")},
            {"multiplier": float("nan")},
            {"multiplier": "2"},
            {"multiplier": True},
            {"retryable_statuses": "503"},
            {"retryable_statuses": 503},
            {"retryable_statuses": [99]},
            {"retryable_statuses": [600]},
            {"retryable_statuses": [True]},
            {"unprocessed_statuses": [418]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryPolicy(**kwargs)  # type: ignore[arg-type]

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            POLICY.max_attempts = 10  # type: ignore[misc]


class TestEvaluateRetry(unittest.TestCase):
    def test_retries_retryable_status_with_backoff(self) -> None:
        self.assertEqual(
            decide(status=503, attempt=2),
            RetryDecision(request_id="", status=503, attempt=2, retry=True, delay_ms=200, reason="retry"),
        )

    def test_success_and_redirect_are_not_errors(self) -> None:
        for status in (100, 200, 204, 301, 399):
            with self.subTest(status=status):
                result = decide(status=status)
                self.assertFalse(result.retry)
                self.assertEqual(result.reason, "not_error")
                self.assertIsNone(result.delay_ms)

    def test_non_retryable_statuses(self) -> None:
        for status in (400, 401, 404, 418, 501, 599):
            with self.subTest(status=status):
                self.assertEqual(decide(status=status).reason, "status_not_retryable")

    def test_non_idempotent_only_retries_unprocessed_statuses(self) -> None:
        self.assertEqual(decide(status=500, idempotent=False).reason, "not_idempotent")
        self.assertEqual(decide(status=504, idempotent=False).reason, "not_idempotent")
        for status in (425, 429, 503):
            with self.subTest(status=status):
                self.assertTrue(decide(status=status, idempotent=False).retry)

    def test_attempt_boundary(self) -> None:
        self.assertTrue(decide(attempt=3).retry)
        self.assertEqual(decide(attempt=4).reason, "attempts_exhausted")
        self.assertEqual(decide(attempt=99).reason, "attempts_exhausted")

    def test_single_attempt_policy_never_retries(self) -> None:
        policy = RetryPolicy(max_attempts=1)
        result = evaluate_retry(policy, status=503, attempt=1, idempotent=True, remaining_ms=10_000)
        self.assertEqual(result.reason, "attempts_exhausted")

    def test_deadline_budget_boundary(self) -> None:
        self.assertEqual(decide(attempt=2, remaining_ms=200).delay_ms, 200)
        self.assertEqual(decide(attempt=2, remaining_ms=199).reason, "deadline_exceeded")
        self.assertEqual(decide(remaining_ms=0).reason, "deadline_exceeded")

    def test_zero_delay_fits_empty_budget(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        result = evaluate_retry(policy, status=429, attempt=1, idempotent=True, remaining_ms=0)
        self.assertEqual((result.retry, result.delay_ms), (True, 0))

    def test_check_order_reports_first_failure(self) -> None:
        result = decide(status=500, attempt=4, idempotent=False, remaining_ms=0)
        self.assertEqual(result.reason, "not_idempotent")
        self.assertEqual(decide(status=503, attempt=4, remaining_ms=0).reason, "attempts_exhausted")

    def test_every_reason_is_reachable(self) -> None:
        reached = {
            decide(status=200).reason,
            decide(status=404).reason,
            decide(status=500, idempotent=False).reason,
            decide(attempt=4).reason,
            decide(remaining_ms=0).reason,
            decide().reason,
        }
        self.assertEqual(reached, set(REASONS))

    def test_arguments_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry(POLICY, 503, 1, True, 1_000)  # type: ignore[misc]

    def test_invalid_arguments_raise(self) -> None:
        for kwargs in (
            {"status": 99},
            {"status": 600},
            {"status": "503"},
            {"status": True},
            {"attempt": 0},
            {"attempt": 1.5},
            {"idempotent": 1},
            {"idempotent": "yes"},
            {"remaining_ms": -1},
            {"remaining_ms": 10.0},
            {"request_id": 7},
        ):
            arguments: dict[str, object] = {
                "status": 503,
                "attempt": 1,
                "idempotent": True,
                "remaining_ms": 1_000,
            }
            arguments.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                evaluate_retry(POLICY, **arguments)  # type: ignore[arg-type]

    def test_invalid_policy_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry(
                {"max_attempts": 3},  # type: ignore[arg-type]
                status=503,
                attempt=1,
                idempotent=True,
                remaining_ms=1_000,
            )

    def test_decision_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            decide().retry = False  # type: ignore[misc]


class TestEvaluateRetries(unittest.TestCase):
    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(evaluate_retries(POLICY, []), [])
        decisions = evaluate_retries(POLICY, (record(name) for name in ("b", "a")))
        self.assertEqual([d.request_id for d in decisions], ["a", "b"])

    def test_batch_decisions(self) -> None:
        records = [
            record("pay", status=500, idempotent=False, attempt=1),
            record("get", status=503, attempt=3, remaining_ms=500, extra="ignored"),
            record("get", status=504, attempt=1),
        ]
        self.assertEqual(
            [(d.request_id, d.attempt, d.reason, d.delay_ms) for d in evaluate_retries(POLICY, records)],
            [
                ("get", 1, "retry", 100),
                ("get", 3, "retry", 400),
                ("pay", 1, "not_idempotent", None),
            ],
        )

    def test_order_independent_of_input_order(self) -> None:
        records = [record(name, attempt=attempt) for name in ("c", "a", "b") for attempt in (3, 1, 2)]
        forward = evaluate_retries(POLICY, records)
        backward = evaluate_retries(POLICY, list(reversed(records)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(d.request_id, d.attempt) for d in forward],
            [(name, attempt) for name in ("a", "b", "c") for attempt in (1, 2, 3)],
        )

    def test_attempts_sort_numerically(self) -> None:
        decisions = evaluate_retries(POLICY, [record(attempt=10), record(attempt=2)])
        self.assertEqual([d.attempt for d in decisions], [2, 10])

    def test_request_id_is_stripped(self) -> None:
        (decision,) = evaluate_retries(POLICY, [record(" req-1 ")])
        self.assertEqual(decision.request_id, "req-1")

    def test_duplicate_id_and_attempt_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "repeats"):
            evaluate_retries(POLICY, [record("a"), record(" a ", status=429)])

    def test_malformed_records_raise(self) -> None:
        missing = record()
        del missing["remaining_ms"]
        for bad in (
            ["not a mapping"],
            [None],
            [missing],
            [{}],
            [record("")],
            [record("   ")],
            [record(3)],  # type: ignore[arg-type]
            [record(status="503")],
            [record(status=700)],
            [record(attempt=0)],
            [record(idempotent="true")],
            [record(remaining_ms=-5)],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_retries(POLICY, bad)  # type: ignore[arg-type]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^record 1: status"):
            evaluate_retries(POLICY, [record("a"), record("b", status=42)])
        with self.assertRaisesRegex(ValueError, "record 0 is missing id"):
            evaluate_retries(POLICY, [{"status": 503, "attempt": 1, "idempotent": True, "remaining_ms": 1}])


if __name__ == "__main__":
    unittest.main()
