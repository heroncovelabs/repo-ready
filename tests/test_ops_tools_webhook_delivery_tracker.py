import unittest

from repo_ready.ops_tools_webhook_delivery_tracker import (
    DELIVERED,
    EXHAUSTED,
    FAILED,
    PENDING,
    PERMANENT,
    RETRYABLE,
    RETRYING,
    SIGN_OFF,
    STATUSES,
    SUCCESS,
    RetryPolicy,
    WebhookDeliveryTracker,
    classify_response,
    render_report,
)

PUBLIC_ENDPOINT = "https://hooks.example.test/public-repo"
PRIVATE_ENDPOINT = "https://hooks.example.test/private-repo"


def _tracker(**policy: object) -> WebhookDeliveryTracker:
    return WebhookDeliveryTracker(RetryPolicy(**policy))  # type: ignore[arg-type]


class TestClassifyResponse(unittest.TestCase):
    def test_success_codes(self) -> None:
        for code in (200, 201, 204, 299):
            self.assertEqual(classify_response(code), SUCCESS)

    def test_retryable_codes_and_transport_errors(self) -> None:
        for code in (None, 408, 429, 500, 502, 503, 599):
            self.assertEqual(classify_response(code), RETRYABLE)

    def test_permanent_codes(self) -> None:
        for code in (100, 301, 400, 401, 404, 410, 422):
            self.assertEqual(classify_response(code), PERMANENT)

    def test_invalid_codes(self) -> None:
        for bad in (99, 600, -1):
            with self.assertRaises(ValueError):
                classify_response(bad)
        for bad in (True, "200", 200.0):
            with self.assertRaises(TypeError):
                classify_response(bad)  # type: ignore[arg-type]


class TestRetryPolicy(unittest.TestCase):
    def test_exponential_backoff_with_cap(self) -> None:
        policy = RetryPolicy(max_attempts=10, base_delay_s=10, multiplier=3, max_delay_s=100)
        self.assertEqual([policy.delay_after(n) for n in range(1, 6)], [10.0, 30.0, 90.0, 100.0, 100.0])

    def test_huge_attempt_count_stays_capped(self) -> None:
        self.assertEqual(RetryPolicy().delay_after(10_000), 3600.0)

    def test_constant_backoff(self) -> None:
        policy = RetryPolicy(base_delay_s=5, multiplier=1, max_delay_s=5)
        self.assertEqual(policy.delay_after(4), 5.0)

    def test_invalid_policy(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy(max_attempts=0)
        with self.assertRaises(TypeError):
            RetryPolicy(max_attempts=True)
        with self.assertRaises(TypeError):
            RetryPolicy(max_attempts=2.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryPolicy(base_delay_s=-1)
        with self.assertRaises(ValueError):
            RetryPolicy(base_delay_s=float("nan"))
        with self.assertRaises(ValueError):
            RetryPolicy(multiplier=0.5)
        with self.assertRaises(ValueError):
            RetryPolicy(base_delay_s=60, max_delay_s=30)
        with self.assertRaises(TypeError):
            RetryPolicy(max_delay_s="60")  # type: ignore[arg-type]

    def test_invalid_delay_argument(self) -> None:
        policy = RetryPolicy()
        with self.assertRaises(ValueError):
            policy.delay_after(0)
        with self.assertRaises(TypeError):
            policy.delay_after(True)


class TestTrackerLifecycle(unittest.TestCase):
    def test_register_starts_pending(self) -> None:
        tracker = _tracker()
        record = tracker.register(" d-1 ", PUBLIC_ENDPOINT, "graded.job.accepted", 100)
        self.assertEqual(record.delivery_id, "d-1")
        self.assertEqual(record.status, PENDING)
        self.assertEqual(record.attempts, ())
        self.assertIsNone(record.last_attempt)
        self.assertFalse(record.is_terminal)
        self.assertIs(tracker.get("d-1"), record)

    def test_first_attempt_success(self) -> None:
        tracker = _tracker()
        tracker.register("d-1", PUBLIC_ENDPOINT, "graded.job.accepted", 0)
        record = tracker.record_attempt("d-1", 1, 200)
        self.assertEqual(record.status, DELIVERED)
        self.assertTrue(record.is_terminal)
        self.assertIsNone(record.next_retry_at_s)
        self.assertEqual(record.last_attempt.number, 1)  # type: ignore[union-attr]
        self.assertEqual(record.last_attempt.outcome, SUCCESS)  # type: ignore[union-attr]

    def test_retries_then_success(self) -> None:
        tracker = _tracker(max_attempts=5, base_delay_s=10, multiplier=2, max_delay_s=1000)
        tracker.register("d-1", PRIVATE_ENDPOINT, "private repo scan finished", 0)
        first = tracker.record_attempt("d-1", 0, 503)
        self.assertEqual(first.status, RETRYING)
        self.assertEqual(first.next_retry_at_s, 10.0)
        second = tracker.record_attempt("d-1", 10, None, " connection reset ")
        self.assertEqual(second.status, RETRYING)
        self.assertEqual(second.next_retry_at_s, 30.0)
        self.assertEqual(second.last_attempt.error, "connection reset")  # type: ignore[union-attr]
        final = tracker.record_attempt("d-1", 30, 204)
        self.assertEqual(final.status, DELIVERED)
        self.assertEqual([a.number for a in final.attempts], [1, 2, 3])
        self.assertEqual([a.outcome for a in final.attempts], [RETRYABLE, RETRYABLE, SUCCESS])

    def test_permanent_failure_is_terminal(self) -> None:
        tracker = _tracker()
        tracker.register("d-1", PUBLIC_ENDPOINT, "graded.job.rejected", 0)
        record = tracker.record_attempt("d-1", 5, 410)
        self.assertEqual(record.status, FAILED)
        self.assertIsNone(record.next_retry_at_s)
        with self.assertRaises(ValueError):
            tracker.record_attempt("d-1", 6, 200)

    def test_retries_exhausted(self) -> None:
        tracker = _tracker(max_attempts=3, base_delay_s=1, multiplier=1, max_delay_s=1)
        tracker.register("d-1", PUBLIC_ENDPOINT, "graded.job.accepted", 0)
        tracker.record_attempt("d-1", 0, 500)
        tracker.record_attempt("d-1", 1, 429)
        record = tracker.record_attempt("d-1", 2, None)
        self.assertEqual(record.status, EXHAUSTED)
        self.assertIsNone(record.next_retry_at_s)
        self.assertEqual(len(record.attempts), 3)
        with self.assertRaises(ValueError):
            tracker.record_attempt("d-1", 3, 200)

    def test_single_attempt_policy_exhausts_immediately(self) -> None:
        tracker = _tracker(max_attempts=1)
        tracker.register("d-1", PUBLIC_ENDPOINT, "graded.job.accepted", 0)
        self.assertEqual(tracker.record_attempt("d-1", 0, 502).status, EXHAUSTED)

    def test_snapshots_are_not_mutated(self) -> None:
        tracker = _tracker()
        registered = tracker.register("d-1", PUBLIC_ENDPOINT, "graded.job.accepted", 0)
        tracker.record_attempt("d-1", 0, 200)
        self.assertEqual(registered.status, PENDING)
        self.assertEqual(registered.attempts, ())

    def test_default_policy(self) -> None:
        self.assertEqual(WebhookDeliveryTracker().policy, RetryPolicy())


class TestTrackerValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = _tracker(base_delay_s=10, multiplier=1, max_delay_s=10)
        self.tracker.register("d-1", PUBLIC_ENDPOINT, "graded.job.accepted", 100)

    def test_duplicate_registration(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.register("d-1", PRIVATE_ENDPOINT, "graded.job.accepted", 100)

    def test_invalid_registration_fields(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.register("  ", PUBLIC_ENDPOINT, "graded.job.accepted", 0)
        with self.assertRaises(TypeError):
            self.tracker.register(7, PUBLIC_ENDPOINT, "graded.job.accepted", 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.tracker.register("d-2", "", "graded.job.accepted", 0)
        with self.assertRaises(ValueError):
            self.tracker.register("d-2", PUBLIC_ENDPOINT, "", 0)
        with self.assertRaises(ValueError):
            self.tracker.register("d-2", PUBLIC_ENDPOINT, "graded.job.accepted", -1)
        with self.assertRaises(ValueError):
            self.tracker.register("d-2", PUBLIC_ENDPOINT, "graded.job.accepted", float("inf"))
        with self.assertRaises(TypeError):
            self.tracker.register("d-2", PUBLIC_ENDPOINT, "graded.job.accepted", None)  # type: ignore[arg-type]
        self.assertEqual([r.delivery_id for r in self.tracker.records()], ["d-1"])

    def test_unknown_delivery(self) -> None:
        with self.assertRaises(KeyError):
            self.tracker.record_attempt("missing", 100, 200)
        with self.assertRaises(KeyError):
            self.tracker.get("missing")

    def test_attempt_before_creation(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record_attempt("d-1", 99, 200)

    def test_attempt_before_previous_attempt_or_backoff(self) -> None:
        self.tracker.record_attempt("d-1", 100, 500)
        with self.assertRaises(ValueError):
            self.tracker.record_attempt("d-1", 99, 200)
        with self.assertRaises(ValueError):
            self.tracker.record_attempt("d-1", 109.5, 200)
        self.assertEqual(self.tracker.record_attempt("d-1", 110, 200).status, DELIVERED)

    def test_invalid_attempt_arguments_leave_state_unchanged(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record_attempt("d-1", 100, 700)
        with self.assertRaises(TypeError):
            self.tracker.record_attempt("d-1", 100, "500")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.tracker.record_attempt("d-1", True, 500)
        with self.assertRaises(TypeError):
            self.tracker.record_attempt("d-1", 100, None, None)  # type: ignore[arg-type]
        record = self.tracker.get("d-1")
        self.assertEqual(record.status, PENDING)
        self.assertEqual(record.attempts, ())

    def test_invalid_policy_type(self) -> None:
        with self.assertRaises(TypeError):
            WebhookDeliveryTracker({"max_attempts": 3})  # type: ignore[arg-type]

    def test_invalid_due_time(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.due(-5)


class TestTrackerQueries(unittest.TestCase):
    def _populated(self) -> WebhookDeliveryTracker:
        tracker = _tracker(max_attempts=2, base_delay_s=60, multiplier=2, max_delay_s=600)
        tracker.register("d-3", PUBLIC_ENDPOINT, "graded.job.accepted", 0)
        tracker.register("d-1", PRIVATE_ENDPOINT, "private repo scan finished", 0)
        tracker.register("d-2", PUBLIC_ENDPOINT, "public repo scan finished", 0)
        tracker.register("d-4", PRIVATE_ENDPOINT, "graded.job.rejected", 0)
        tracker.register("d-5", PUBLIC_ENDPOINT, "graded.job.accepted", 0)
        tracker.record_attempt("d-1", 10, 200)
        tracker.record_attempt("d-2", 10, 503)
        tracker.record_attempt("d-4", 10, 404)
        tracker.record_attempt("d-5", 10, None, "timeout")
        tracker.record_attempt("d-5", 70, None, "timeout")
        return tracker

    def test_records_sorted_by_id(self) -> None:
        ids = [r.delivery_id for r in self._populated().records()]
        self.assertEqual(ids, ["d-1", "d-2", "d-3", "d-4", "d-5"])

    def test_summary_counts_every_status(self) -> None:
        summary = self._populated().summary()
        self.assertEqual(list(summary), list(STATUSES))
        self.assertEqual(summary, {PENDING: 1, RETRYING: 1, DELIVERED: 1, FAILED: 1, EXHAUSTED: 1})
        self.assertEqual(set(WebhookDeliveryTracker().summary().values()), {0})

    def test_due_includes_pending_and_elapsed_retries(self) -> None:
        tracker = self._populated()
        self.assertEqual([r.delivery_id for r in tracker.due(69)], ["d-3"])
        self.assertEqual([r.delivery_id for r in tracker.due(70)], ["d-2", "d-3"])

    def test_report_is_deterministic_and_signed(self) -> None:
        report = render_report(self._populated())
        self.assertEqual(report, render_report(self._populated()))
        self.assertIn("pending: 1 | retrying: 1 | delivered: 1 | failed: 1 | exhausted: 1", report)
        self.assertIn(f"| d-1 | private repo scan finished | {PRIVATE_ENDPOINT} | delivered | 1 | 200 |", report)
        self.assertIn(f"| d-3 | graded.job.accepted | {PUBLIC_ENDPOINT} | pending | 0 | - |", report)
        self.assertIn(f"| d-5 | graded.job.accepted | {PUBLIC_ENDPOINT} | exhausted | 2 | error: timeout |", report)
        self.assertTrue(report.endswith(f"-- {SIGN_OFF}\n"))
        self.assertEqual(SIGN_OFF, "The Ormas team")

    def test_report_for_bare_transport_error(self) -> None:
        tracker = _tracker()
        tracker.register("d-1", PUBLIC_ENDPOINT, "graded.job.accepted", 0)
        tracker.record_attempt("d-1", 0)
        self.assertIn("| retrying | 1 | error |", render_report(tracker))

    def test_empty_report(self) -> None:
        report = render_report(WebhookDeliveryTracker())
        self.assertIn("No deliveries tracked.", report)
        self.assertNotIn("| Delivery |", report)

    def test_report_rejects_non_tracker(self) -> None:
        with self.assertRaises(TypeError):
            render_report([])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
