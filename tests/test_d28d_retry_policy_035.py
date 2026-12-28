import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_retry_policy_035 import (
    DEFAULT_RETRYABLE_STATUSES,
    REASONS,
    RetryDecision,
    RetryPolicy,
    RetryRequest,
    backoff_delay_ms,
    evaluate_retries,
    evaluate_retry,
)

POLICY = RetryPolicy(max_attempts=3, base_delay_ms=100, max_delay_ms=1_000, multiplier=2)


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


def record(**overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "request_id": "req-1",
        "status": 503,
        "idempotent": True,
        "attempt": 1,
        "remaining_ms": 5_000,
    }
    fields.update(overrides)
    return fields


class TestBackoffDelay(unittest.TestCase):
    def test_exponential_growth(self) -> None:
        self.assertEqual([backoff_delay_ms(POLICY, a) for a in (1, 2, 3, 4)], [100, 200, 400, 800])

    def test_capped_at_max_delay(self) -> None:
        self.assertEqual(backoff_delay_ms(POLICY, 5), 1_000)
        self.assertEqual(backoff_delay_ms(POLICY, 10**9), 1_000)

    def test_constant_and_zero_delay(self) -> None:
        constant = RetryPolicy(base_delay_ms=250, max_delay_ms=250, multiplier=1)
        self.assertEqual(backoff_delay_ms(constant, 10**9), 250)
        zero = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        self.assertEqual(backoff_delay_ms(zero, 7), 0)

    def test_invalid_attempt_raises(self) -> None:
        for bad in (0, -1, 1.5, True, "2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                backoff_delay_ms(POLICY, bad)  # type: ignore[arg-type]


class TestEvaluateRetry(unittest.TestCase):
    def test_retries_transient_failure(self) -> None:
        self.assertEqual(
            evaluate_retry(request(attempt=2), POLICY),
            RetryDecision(request_id="req-1", attempt=2, retry=True, delay_ms=200, reason="retry"),
        )

    def test_success_and_redirect_are_not_errors(self) -> None:
        for status in (100, 200, 204, 301, 399):
            with self.subTest(status=status):
                decision = evaluate_retry(request(status=status), POLICY)
                self.assertEqual((decision.retry, decision.reason), (False, "not_an_error"))

    def test_non_retryable_status(self) -> None:
        for status in (400, 401, 404, 409, 501, 599):
            with self.subTest(status=status):
                decision = evaluate_retry(request(status=status), POLICY)
                self.assertEqual((decision.retry, decision.reason), (False, "status_not_retryable"))
                self.assertEqual(decision.delay_ms, 0)

    def test_every_default_retryable_status_retries(self) -> None:
        for status in sorted(DEFAULT_RETRYABLE_STATUSES):
            with self.subTest(status=status):
                self.assertTrue(evaluate_retry(request(status=status), POLICY).retry)

    def test_non_idempotent_only_retries_unprocessed_statuses(self) -> None:
        expectations = {
            425: "retry",
            429: "retry",
            503: "retry",
            500: "not_idempotent",
            504: "not_idempotent",
        }
        for status, expected in expectations.items():
            with self.subTest(status=status):
                decision = evaluate_retry(request(status=status, idempotent=False), POLICY)
                self.assertEqual(decision.reason, expected)

    def test_attempt_boundary(self) -> None:
        self.assertEqual(evaluate_retry(request(attempt=2), POLICY).reason, "retry")
        self.assertEqual(evaluate_retry(request(attempt=3), POLICY).reason, "attempts_exhausted")
        self.assertEqual(evaluate_retry(request(attempt=50), POLICY).reason, "attempts_exhausted")

    def test_single_attempt_policy_never_retries(self) -> None:
        policy = RetryPolicy(max_attempts=1)
        self.assertEqual(evaluate_retry(request(), policy).reason, "attempts_exhausted")

    def test_deadline_boundary(self) -> None:
        # Attempt 1 backs off 100 ms; the budget must outlast the delay.
        self.assertEqual(evaluate_retry(request(remaining_ms=101), POLICY).reason, "retry")
        self.assertEqual(evaluate_retry(request(remaining_ms=100), POLICY).reason, "deadline_exceeded")
        self.assertEqual(evaluate_retry(request(remaining_ms=0), POLICY).reason, "deadline_exceeded")

    def test_zero_delay_still_needs_budget(self) -> None:
        policy = RetryPolicy(base_delay_ms=0, max_delay_ms=0)
        self.assertEqual(evaluate_retry(request(remaining_ms=1), policy).delay_ms, 0)
        self.assertTrue(evaluate_retry(request(remaining_ms=1), policy).retry)
        self.assertEqual(evaluate_retry(request(remaining_ms=0), policy).reason, "deadline_exceeded")

    def test_rule_order(self) -> None:
        # A non-retryable status wins over exhausted attempts and deadline.
        decision = evaluate_retry(request(status=404, attempt=9, remaining_ms=0), POLICY)
        self.assertEqual(decision.reason, "status_not_retryable")
        decision = evaluate_retry(request(status=500, idempotent=False, attempt=9), POLICY)
        self.assertEqual(decision.reason, "not_idempotent")
        decision = evaluate_retry(request(attempt=3, remaining_ms=0), POLICY)
        self.assertEqual(decision.reason, "attempts_exhausted")

    def test_custom_statuses(self) -> None:
        policy = RetryPolicy(retryable_statuses=frozenset({409}), unprocessed_statuses=frozenset())
        self.assertTrue(evaluate_retry(request(status=409), policy).retry)
        self.assertEqual(evaluate_retry(request(status=503), policy).reason, "status_not_retryable")
        self.assertEqual(evaluate_retry(request(status=409, idempotent=False), policy).reason, "not_idempotent")

    def test_reasons_are_known(self) -> None:
        self.assertEqual(len(REASONS), len(set(REASONS)))
        for status in (200, 404, 500, 503):
            with self.subTest(status=status):
                self.assertIn(evaluate_retry(request(status=status), POLICY).reason, REASONS)

    def test_dataclasses_are_frozen(self) -> None:
        decision = evaluate_retry(request(), POLICY)
        for obj, attr in ((decision, "retry"), (request(), "status"), (POLICY, "max_attempts")):
            with self.subTest(obj=type(obj).__name__), self.assertRaises(FrozenInstanceError):
                setattr(obj, attr, 1)


class TestValidation(unittest.TestCase):
    def test_invalid_request_fields(self) -> None:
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
            {"attempt": 2.0},
            {"remaining_ms": -1},
            {"remaining_ms": 1.5},
            {"remaining_ms": None},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                request(**overrides)

    def test_invalid_policy(self) -> None:
        for kwargs in (
            {"max_attempts": 0},
            {"max_attempts": True},
            {"base_delay_ms": -1},
            {"base_delay_ms": 500, "max_delay_ms": 499},
            {"multiplier": 0},
            {"multiplier": 1.5},
            {"retryable_statuses": {503}},
            {"retryable_statuses": frozenset({700})},
            {"unprocessed_statuses": frozenset({"429"})},
            {"unprocessed_statuses": frozenset({418})},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryPolicy(**kwargs)  # type: ignore[arg-type]

    def test_policy_boundaries_accepted(self) -> None:
        policy = RetryPolicy(
            max_attempts=1,
            base_delay_ms=0,
            max_delay_ms=0,
            multiplier=1,
            retryable_statuses=frozenset({100, 599}),
            unprocessed_statuses=frozenset(),
        )
        self.assertEqual(policy.max_attempts, 1)
        self.assertEqual(request(status=100).status, 100)
        self.assertEqual(request(status=599, remaining_ms=0).remaining_ms, 0)


class TestEvaluateRetries(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_retries([], POLICY), [])
        self.assertEqual(evaluate_retries(iter(()), POLICY), [])

    def test_orders_by_request_id_then_attempt(self) -> None:
        records = [
            record(request_id="b", attempt=2),
            record(request_id="a", attempt=2),
            record(request_id="b", attempt=1),
            record(request_id="a", attempt=1, status=404),
        ]
        decisions = evaluate_retries(records, POLICY)
        self.assertEqual([(d.request_id, d.attempt) for d in decisions], [("a", 1), ("a", 2), ("b", 1), ("b", 2)])
        self.assertEqual([d.reason for d in decisions], ["status_not_retryable", "retry", "retry", "retry"])
        self.assertEqual(decisions, evaluate_retries(list(reversed(records)), POLICY))

    def test_generator_input_and_id_trimmed(self) -> None:
        records = (record(request_id=name) for name in (" z ", "y"))
        self.assertEqual([d.request_id for d in evaluate_retries(records, POLICY)], ["y", "z"])

    def test_extra_fields_ignored(self) -> None:
        (decision,) = evaluate_retries([record(method="GET", url="https://example.test")], POLICY)
        self.assertTrue(decision.retry)

    def test_malformed_records_raise(self) -> None:
        bad_records = (
            "not-a-mapping",
            None,
            {"request_id": "x", "status": 503, "idempotent": True, "attempt": 1},
            {},
            record(status="500"),
            record(idempotent=None),
            record(request_id=None),
        )
        for bad in bad_records:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_retries([record(request_id="ok"), bad], POLICY)  # type: ignore[list-item]

    def test_missing_fields_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "attempt, remaining_ms"):
            evaluate_retries([{"request_id": "x", "status": 503, "idempotent": True}], POLICY)

    def test_duplicate_request_attempt_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_retries([record(request_id="a"), record(request_id=" a ")], POLICY)


if __name__ == "__main__":
    unittest.main()
