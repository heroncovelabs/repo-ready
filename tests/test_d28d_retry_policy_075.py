import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_retry_policy_075 import (
    DEFAULT_RETRYABLE_STATUSES,
    REASONS,
    RetryAttempt,
    RetryDecision,
    RetryPolicy,
    evaluate_retry,
    evaluate_retry_records,
)


def attempt(**overrides: object) -> RetryAttempt:
    fields: dict[str, object] = {
        "request_id": "req-1",
        "status": 503,
        "idempotent": True,
        "attempt": 1,
        "remaining_ms": 5_000,
    }
    fields.update(overrides)
    return RetryAttempt(**fields)  # type: ignore[arg-type]


def record(request_id: str, **overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "id": request_id,
        "status": 503,
        "idempotent": True,
        "attempt": 1,
        "remaining_ms": 5_000,
    }
    fields.update(overrides)
    return fields


class TestRetryPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.max_attempts, 3)
        self.assertEqual(policy.retryable_statuses, DEFAULT_RETRYABLE_STATUSES)

    def test_backoff_grows_exponentially_and_caps(self) -> None:
        policy = RetryPolicy(base_delay_ms=100, max_delay_ms=1_000, multiplier=2)
        self.assertEqual([policy.backoff_ms(n) for n in range(1, 7)], [100, 200, 400, 800, 1_000, 1_000])

    def test_backoff_with_huge_attempt_is_capped(self) -> None:
        self.assertEqual(RetryPolicy(max_delay_ms=500).backoff_ms(10**6), 500)

    def test_backoff_constant_and_zero(self) -> None:
        self.assertEqual(RetryPolicy(multiplier=1).backoff_ms(5), 100)
        self.assertEqual(RetryPolicy(base_delay_ms=0, max_delay_ms=0).backoff_ms(4), 0)

    def test_backoff_rejects_bad_attempt(self) -> None:
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryPolicy().backoff_ms(bad)  # type: ignore[arg-type]

    def test_invalid_policies_raise(self) -> None:
        for kwargs in (
            {"max_attempts": 0},
            {"max_attempts": True},
            {"base_delay_ms": -1},
            {"base_delay_ms": 1.0},
            {"base_delay_ms": 200, "max_delay_ms": 100},
            {"multiplier": 0},
            {"retryable_statuses": {503}},
            {"retryable_statuses": frozenset({99})},
            {"retryable_statuses": frozenset({600})},
            {"retryable_statuses": frozenset({"503"})},
            {"unprocessed_statuses": frozenset({418})},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryPolicy(**kwargs)  # type: ignore[arg-type]

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            RetryPolicy().max_attempts = 5  # type: ignore[misc]


class TestRetryAttempt(unittest.TestCase):
    def test_invalid_attempts_raise(self) -> None:
        for overrides in (
            {"request_id": ""},
            {"request_id": "   "},
            {"request_id": 7},
            {"status": 99},
            {"status": 600},
            {"status": "503"},
            {"status": True},
            {"idempotent": "yes"},
            {"idempotent": 1},
            {"attempt": 0},
            {"remaining_ms": -1},
            {"remaining_ms": 1.5},
            {"retry_after_ms": -5},
            {"retry_after_ms": "10"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                attempt(**overrides)

    def test_status_boundaries_accepted(self) -> None:
        self.assertEqual(attempt(status=100).status, 100)
        self.assertEqual(attempt(status=599).status, 599)


class TestEvaluateRetry(unittest.TestCase):
    def test_retries_idempotent_transient_failure(self) -> None:
        self.assertEqual(
            evaluate_retry(attempt(status=502)),
            RetryDecision("req-1", retry=True, delay_ms=100, reason="retry"),
        )

    def test_non_retryable_statuses(self) -> None:
        for status in (200, 301, 400, 404, 501):
            with self.subTest(status=status):
                decision = evaluate_retry(attempt(status=status))
                self.assertFalse(decision.retry)
                self.assertEqual(decision.reason, "not_retryable_status")
                self.assertEqual(decision.delay_ms, 0)

    def test_non_idempotent_only_retried_when_unprocessed(self) -> None:
        self.assertEqual(evaluate_retry(attempt(status=500, idempotent=False)).reason, "not_idempotent")
        self.assertEqual(evaluate_retry(attempt(status=504, idempotent=False)).reason, "not_idempotent")
        for status in (425, 429, 503):
            with self.subTest(status=status):
                self.assertTrue(evaluate_retry(attempt(status=status, idempotent=False)).retry)

    def test_attempt_boundary(self) -> None:
        policy = RetryPolicy(max_attempts=3)
        self.assertTrue(evaluate_retry(attempt(attempt=2), policy).retry)
        self.assertEqual(evaluate_retry(attempt(attempt=3), policy).reason, "attempts_exhausted")
        self.assertEqual(evaluate_retry(attempt(attempt=9), policy).reason, "attempts_exhausted")

    def test_single_attempt_policy_never_retries(self) -> None:
        self.assertEqual(evaluate_retry(attempt(), RetryPolicy(max_attempts=1)).reason, "attempts_exhausted")

    def test_deadline_boundary(self) -> None:
        policy = RetryPolicy(base_delay_ms=100)
        self.assertEqual(evaluate_retry(attempt(remaining_ms=100), policy).delay_ms, 100)
        self.assertEqual(evaluate_retry(attempt(remaining_ms=99), policy).reason, "deadline_exceeded")
        self.assertEqual(evaluate_retry(attempt(remaining_ms=0), policy).reason, "deadline_exceeded")

    def test_zero_delay_fits_zero_budget(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        self.assertTrue(evaluate_retry(attempt(remaining_ms=0), policy).retry)

    def test_retry_after_raises_delay(self) -> None:
        decision = evaluate_retry(attempt(status=429, retry_after_ms=2_000))
        self.assertEqual(decision.delay_ms, 2_000)
        self.assertEqual(evaluate_retry(attempt(retry_after_ms=10)).delay_ms, 100)

    def test_retry_after_beyond_budget(self) -> None:
        decision = evaluate_retry(attempt(status=429, retry_after_ms=6_000, remaining_ms=5_000))
        self.assertEqual(decision.reason, "deadline_exceeded")

    def test_reason_precedence(self) -> None:
        exhausted_and_late = attempt(attempt=3, remaining_ms=0)
        self.assertEqual(evaluate_retry(exhausted_and_late).reason, "attempts_exhausted")
        unsafe_and_exhausted = attempt(status=500, idempotent=False, attempt=3)
        self.assertEqual(evaluate_retry(unsafe_and_exhausted).reason, "not_idempotent")

    def test_custom_statuses(self) -> None:
        policy = RetryPolicy(retryable_statuses=frozenset({418}), unprocessed_statuses=frozenset())
        self.assertTrue(evaluate_retry(attempt(status=418), policy).retry)
        self.assertEqual(evaluate_retry(attempt(status=503), policy).reason, "not_retryable_status")

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry({"status": 503})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry(attempt(), policy={"max_attempts": 2})  # type: ignore[arg-type]

    def test_reasons_are_listed(self) -> None:
        self.assertIn(evaluate_retry(attempt()).reason, REASONS)
        self.assertEqual(len(set(REASONS)), 5)


class TestEvaluateRetryRecords(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_retry_records([]), [])
        self.assertEqual(evaluate_retry_records(iter(())), [])

    def test_sorted_by_id_regardless_of_input_order(self) -> None:
        records = [
            record("c", status=404),
            record("a"),
            record("b", idempotent=False, status=500),
        ]
        forward = evaluate_retry_records(records)
        backward = evaluate_retry_records(list(reversed(records)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(d.request_id, d.reason) for d in forward],
            [("a", "retry"), ("b", "not_idempotent"), ("c", "not_retryable_status")],
        )

    def test_generator_input_and_policy(self) -> None:
        records = (record(name, attempt=2) for name in ("y", "x"))
        decisions = evaluate_retry_records(records, RetryPolicy(max_attempts=2))
        self.assertEqual([d.reason for d in decisions], ["attempts_exhausted", "attempts_exhausted"])

    def test_retry_after_optional(self) -> None:
        (decision,) = evaluate_retry_records([record("a", status=429, retry_after_ms=750)])
        self.assertEqual(decision.delay_ms, 750)
        (decision,) = evaluate_retry_records([record("a", retry_after_ms=None)])
        self.assertEqual(decision.delay_ms, 100)

    def test_malformed_records_raise(self) -> None:
        missing_status = record("a")
        del missing_status["status"]
        for bad in (
            ["not a mapping"],
            [None],
            [{}],
            [missing_status],
            [record("a", status="503")],
            [record("a", idempotent=None)],
            [record("a", attempt=-1)],
            [record(" ")],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_retry_records(bad)  # type: ignore[arg-type]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"record 1: status"):
            evaluate_retry_records([record("a"), record("b", status=700)])
        with self.assertRaisesRegex(ValueError, r"record 0 is missing remaining_ms"):
            evaluate_retry_records([{"id": "a", "status": 503, "idempotent": True, "attempt": 1}])

    def test_duplicate_ids_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate request id 'a'"):
            evaluate_retry_records([record("a"), record("b"), record("a")])

    def test_decision_is_frozen(self) -> None:
        (decision,) = evaluate_retry_records([record("a")])
        with self.assertRaises(FrozenInstanceError):
            decision.retry = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
