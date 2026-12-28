import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_retry_policy_155 import (
    DEFAULT_RETRYABLE_STATUSES,
    REASONS,
    RetryDecision,
    RetryPolicy,
    RetryRequest,
    evaluate_retries,
    evaluate_retry,
)

POLICY = RetryPolicy(max_attempts=4, base_delay_ms=100, max_delay_ms=1_000)


def request(**overrides: object) -> RetryRequest:
    fields: dict[str, object] = {
        "request_id": "req-1",
        "status": 503,
        "idempotent": True,
        "attempt": 1,
        "remaining_ms": 5_000,
    }
    fields.update(overrides)
    return RetryRequest(**fields)  # type: ignore[arg-type]


def record(request_id: str, **overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "request_id": request_id,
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
        self.assertEqual(policy.unprocessed_statuses, frozenset({425, 429}))

    def test_statuses_are_normalised_to_frozensets(self) -> None:
        policy = RetryPolicy(retryable_statuses=[503, 429, 503], unprocessed_statuses=(429,))  # type: ignore[arg-type]
        self.assertEqual(policy.retryable_statuses, frozenset({429, 503}))
        self.assertIsInstance(policy.unprocessed_statuses, frozenset)

    def test_exponential_backoff_is_capped(self) -> None:
        self.assertEqual([POLICY.delay_ms(n) for n in range(1, 7)], [100, 200, 400, 800, 1_000, 1_000])

    def test_backoff_handles_huge_attempts_and_zero_delays(self) -> None:
        self.assertEqual(POLICY.delay_ms(10**9), 1_000)
        self.assertEqual(RetryPolicy(base_delay_ms=0, max_delay_ms=0).delay_ms(50), 0)

    def test_invalid_policy_raises(self) -> None:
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
            {"unprocessed_statuses": {418}},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryPolicy(**kwargs)  # type: ignore[arg-type]

    def test_invalid_delay_attempt_raises(self) -> None:
        for bad in (0, -1, True, "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                POLICY.delay_ms(bad)  # type: ignore[arg-type]

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            POLICY.max_attempts = 9  # type: ignore[misc]


class TestRetryRequest(unittest.TestCase):
    def test_request_id_is_stripped(self) -> None:
        self.assertEqual(request(request_id="  req-9 ").request_id, "req-9")

    def test_status_boundaries_accepted(self) -> None:
        self.assertEqual(request(status=100).status, 100)
        self.assertEqual(request(status=599).status, 599)

    def test_invalid_fields_raise(self) -> None:
        for overrides in (
            {"request_id": ""},
            {"request_id": "   "},
            {"request_id": 7},
            {"status": 99},
            {"status": 600},
            {"status": "503"},
            {"status": True},
            {"idempotent": 1},
            {"idempotent": "yes"},
            {"attempt": 0},
            {"attempt": 1.5},
            {"remaining_ms": -1},
            {"remaining_ms": None},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                request(**overrides)


class TestEvaluateRetry(unittest.TestCase):
    def test_retries_with_backoff(self) -> None:
        self.assertEqual(
            evaluate_retry(request(attempt=2), POLICY),
            RetryDecision(request_id="req-1", retry=True, delay_ms=200, reason="retry"),
        )

    def test_every_default_retryable_status_retries(self) -> None:
        for status in sorted(DEFAULT_RETRYABLE_STATUSES):
            with self.subTest(status=status):
                self.assertTrue(evaluate_retry(request(status=status), POLICY).retry)

    def test_non_retryable_statuses(self) -> None:
        for status in (200, 301, 400, 404, 501):
            with self.subTest(status=status):
                decision = evaluate_retry(request(status=status), POLICY)
                self.assertEqual((decision.retry, decision.delay_ms, decision.reason), (False, 0, "not_retryable"))

    def test_attempt_boundary(self) -> None:
        self.assertEqual(evaluate_retry(request(attempt=3), POLICY).reason, "retry")
        self.assertEqual(evaluate_retry(request(attempt=4), POLICY).reason, "attempts_exhausted")
        self.assertEqual(evaluate_retry(request(attempt=99), POLICY).reason, "attempts_exhausted")

    def test_single_attempt_policy_never_retries(self) -> None:
        decision = evaluate_retry(request(), RetryPolicy(max_attempts=1))
        self.assertEqual(decision.reason, "attempts_exhausted")

    def test_non_idempotent_only_retries_unprocessed_statuses(self) -> None:
        self.assertEqual(evaluate_retry(request(idempotent=False, status=503), POLICY).reason, "not_idempotent")
        self.assertEqual(evaluate_retry(request(idempotent=False, status=429), POLICY).reason, "retry")
        self.assertEqual(evaluate_retry(request(idempotent=False, status=425), POLICY).reason, "retry")

    def test_deadline_boundary(self) -> None:
        # The first backoff is 100 ms; the budget must leave time beyond it.
        self.assertEqual(evaluate_retry(request(remaining_ms=101), POLICY).reason, "retry")
        self.assertEqual(evaluate_retry(request(remaining_ms=100), POLICY).reason, "deadline_exceeded")
        self.assertEqual(evaluate_retry(request(remaining_ms=0), POLICY).reason, "deadline_exceeded")

    def test_zero_delay_still_needs_budget(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        self.assertEqual(evaluate_retry(request(remaining_ms=1), policy), RetryDecision("req-1", True, 0, "retry"))
        self.assertEqual(evaluate_retry(request(remaining_ms=0), policy).reason, "deadline_exceeded")

    def test_check_order_reports_first_failure(self) -> None:
        everything_wrong = {"status": 503, "idempotent": False, "attempt": 4, "remaining_ms": 0}
        self.assertEqual(evaluate_retry(request(**everything_wrong), POLICY).reason, "attempts_exhausted")
        self.assertEqual(
            evaluate_retry(request(**{**everything_wrong, "status": 404}), POLICY).reason, "not_retryable"
        )
        self.assertEqual(
            evaluate_retry(request(**{**everything_wrong, "attempt": 1}), POLICY).reason, "not_idempotent"
        )

    def test_custom_status_sets(self) -> None:
        policy = RetryPolicy(retryable_statuses={418}, unprocessed_statuses=set())  # type: ignore[arg-type]
        self.assertEqual(evaluate_retry(request(status=418), policy).reason, "retry")
        self.assertEqual(evaluate_retry(request(status=503), policy).reason, "not_retryable")
        self.assertEqual(evaluate_retry(request(status=418, idempotent=False), policy).reason, "not_idempotent")

    def test_reasons_are_declared(self) -> None:
        cases = (
            request(),
            request(status=404),
            request(attempt=4),
            request(idempotent=False),
            request(remaining_ms=0),
        )
        self.assertEqual({evaluate_retry(case, POLICY).reason for case in cases}, set(REASONS))

    def test_wrong_argument_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry(record("req-1"), POLICY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry(request(), {"max_attempts": 3})  # type: ignore[arg-type]

    def test_decision_is_frozen(self) -> None:
        decision = evaluate_retry(request(), POLICY)
        with self.assertRaises(FrozenInstanceError):
            decision.retry = False  # type: ignore[misc]


class TestEvaluateRetries(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_retries([], POLICY), [])

    def test_batch_is_ordered_by_request_id(self) -> None:
        records = [
            record("c", status=404),
            record("a", attempt=3),
            record("b", idempotent=False, status=429, remaining_ms=150),
        ]
        self.assertEqual(
            evaluate_retries(records, POLICY),
            [
                RetryDecision("a", True, 400, "retry"),
                RetryDecision("b", True, 100, "retry"),
                RetryDecision("c", False, 0, "not_retryable"),
            ],
        )

    def test_order_independent_of_input_order(self) -> None:
        records = [record(name, attempt=attempt) for name, attempt in (("z", 1), ("m", 2), ("a", 3))]
        forward = evaluate_retries(records, POLICY)
        backward = evaluate_retries(list(reversed(records)), POLICY)
        self.assertEqual(forward, backward)
        self.assertEqual([d.request_id for d in forward], ["a", "m", "z"])

    def test_accepts_generators_and_ignores_extra_keys(self) -> None:
        records = (record(name, method="GET") for name in ("b", "a"))
        self.assertEqual([d.request_id for d in evaluate_retries(records, POLICY)], ["a", "b"])

    def test_malformed_records_raise(self) -> None:
        for bad in (
            ["not a mapping"],
            [None],
            [{"request_id": "a", "status": 503}],
            [record("a", status="503")],
            [record("a", idempotent=None)],
            [record("a", remaining_ms=-5)],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_retries(bad, POLICY)  # type: ignore[arg-type]

    def test_error_names_record_and_missing_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, r"record 1 is missing fields: attempt, remaining_ms"):
            evaluate_retries([record("a"), {"request_id": "b", "status": 503, "idempotent": True}], POLICY)
        with self.assertRaisesRegex(ValueError, r"record 0: status"):
            evaluate_retries([record("a", status=700)], POLICY)

    def test_duplicate_request_ids_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate request_id 'a'"):
            evaluate_retries([record("a"), record(" a ")], POLICY)


if __name__ == "__main__":
    unittest.main()
