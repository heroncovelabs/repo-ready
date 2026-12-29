import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_retry_budget_027 import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    CircuitSnapshot,
    RequestRecord,
    RetryBudgetTracker,
    ServiceBudget,
    evaluate_retry_budgets,
)


def budget(service="api", window=10.0, ratio=0.5, min_requests=1, cooldown=5.0):
    return ServiceBudget(
        service=service,
        window_seconds=window,
        budget_ratio=ratio,
        min_requests=min_requests,
        cooldown_seconds=cooldown,
    )


class TestServiceBudget(unittest.TestCase):
    def test_defaults_and_float_coercion(self) -> None:
        b = ServiceBudget("svc", 10, 1)
        self.assertEqual(b.window_seconds, 10.0)
        self.assertIsInstance(b.window_seconds, float)
        self.assertEqual(b.budget_ratio, 1.0)
        self.assertEqual(b.min_requests, 1)
        self.assertEqual(b.cooldown_seconds, 30.0)

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            budget().budget_ratio = 0.1  # type: ignore[misc]

    def test_rejects_bad_service(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            budget(service=b"api")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            budget(service="   ")

    def test_rejects_bool_and_non_number_window(self) -> None:
        with self.assertRaises(TypeError):
            budget(window=True)
        with self.assertRaises(TypeError):
            budget(window="10")  # type: ignore[arg-type]

    def test_rejects_non_positive_window(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=0)
        with self.assertRaises(ValueError):
            budget(window=-1)

    def test_rejects_non_finite_window(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=float("nan"))
        with self.assertRaises(ValueError):
            budget(window=float("inf"))

    def test_rejects_huge_int_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=10**400)

    def test_budget_ratio_bounds(self) -> None:
        self.assertEqual(budget(ratio=1).budget_ratio, 1.0)
        with self.assertRaises(ValueError):
            budget(ratio=0)
        with self.assertRaises(ValueError):
            budget(ratio=1.01)
        with self.assertRaises(ValueError):
            budget(ratio=-0.1)
        with self.assertRaises(TypeError):
            budget(ratio=None)  # type: ignore[arg-type]

    def test_min_requests_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        with self.assertRaises(TypeError):
            budget(min_requests=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            budget(min_requests=True)  # type: ignore[arg-type]

    def test_cooldown_zero_allowed_negative_rejected(self) -> None:
        self.assertEqual(budget(cooldown=0).cooldown_seconds, 0.0)
        with self.assertRaises(ValueError):
            budget(cooldown=-1)


class TestRequestRecord(unittest.TestCase):
    def test_valid(self) -> None:
        r = RequestRecord("api", 3, True)
        self.assertEqual(r.timestamp, 3.0)
        self.assertIsInstance(r.timestamp, float)

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(TypeError):
            RequestRecord(1, 0.0, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RequestRecord("", 0.0, False)
        with self.assertRaises(TypeError):
            RequestRecord("api", "1", False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RequestRecord("api", True, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RequestRecord("api", -1.0, False)
        with self.assertRaises(ValueError):
            RequestRecord("api", float("nan"), False)
        with self.assertRaises(ValueError):
            RequestRecord("api", 10**400, False)
        with self.assertRaises(TypeError):
            RequestRecord("api", 1.0, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RequestRecord("api", 1.0, None)  # type: ignore[arg-type]


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_budgets_allowed(self) -> None:
        self.assertEqual(RetryBudgetTracker([]).snapshot(0), ())

    def test_rejects_non_iterable_and_string(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker("api")  # type: ignore[arg-type]

    def test_rejects_wrong_element_type(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([["api", 1, 0.5]])  # type: ignore[list-item]

    def test_rejects_duplicate_service(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("a"), budget("a")])

    def test_unknown_service_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget("a")])
        with self.assertRaises(ValueError):
            tracker.record("b", 0, False)
        with self.assertRaises(ValueError):
            tracker.state("b", 0)
        with self.assertRaises(TypeError):
            tracker.record(None, 0, False)  # type: ignore[arg-type]


class TestTrackerTransitions(unittest.TestCase):
    def test_retry_ratio_in_window(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=1.0)])
        tracker.record("api", 0, False)
        tracker.record("api", 1, True)
        (snap,) = tracker.snapshot(1)
        self.assertEqual((snap.requests, snap.retries), (2, 1))
        self.assertEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.state, CLOSED)

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5)])
        self.assertEqual(tracker.record("api", 0, False), CLOSED)
        self.assertEqual(tracker.record("api", 1, True), CLOSED)  # 0.5 is not > 0.5
        self.assertEqual(tracker.record("api", 2, True), OPEN)  # 2/3 > 0.5
        (snap,) = tracker.snapshot(2)
        self.assertEqual(snap.opened_at, 2.0)

    def test_min_requests_delays_opening(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, min_requests=3)])
        self.assertEqual(tracker.record("api", 0, True), CLOSED)
        self.assertEqual(tracker.record("api", 1, True), CLOSED)
        self.assertEqual(tracker.record("api", 2, True), OPEN)

    def test_window_expires_old_events(self) -> None:
        tracker = RetryBudgetTracker([budget(window=10, ratio=0.5)])
        tracker.record("api", 0, False)
        tracker.record("api", 1, False)
        # The event at t=0 falls out of (5, 15]; the window now holds one retry-free request.
        self.assertEqual(tracker.record("api", 15, True), OPEN)
        (snap,) = tracker.snapshot(15)
        self.assertEqual((snap.requests, snap.retries), (1, 1))

    def test_event_exactly_on_window_edge_is_dropped(self) -> None:
        tracker = RetryBudgetTracker([budget(window=10, ratio=1.0)])
        tracker.record("api", 0, True)
        self.assertEqual(tracker.state("api", 10), CLOSED)
        (snap,) = tracker.snapshot(10)
        self.assertEqual(snap.requests, 0)
        self.assertEqual(snap.retry_ratio, 0.0)

    def test_open_then_half_open_after_cooldown(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, cooldown=5)])
        tracker.record("api", 0, True)
        self.assertEqual(tracker.state("api", 4.9), OPEN)
        self.assertEqual(tracker.state("api", 5), HALF_OPEN)

    def test_half_open_success_closes_and_clears_window(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, cooldown=5)])
        tracker.record("api", 0, True)
        self.assertEqual(tracker.record("api", 6, False), CLOSED)
        (snap,) = tracker.snapshot(6)
        self.assertEqual((snap.requests, snap.opened_at), (0, None))

    def test_half_open_retry_reopens_at_new_time(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, cooldown=5)])
        tracker.record("api", 0, True)
        self.assertEqual(tracker.record("api", 6, True), OPEN)
        (snap,) = tracker.snapshot(6)
        self.assertEqual(snap.opened_at, 6.0)
        self.assertEqual(tracker.state("api", 10.9), OPEN)
        self.assertEqual(tracker.state("api", 11), HALF_OPEN)

    def test_zero_cooldown_is_half_open_immediately(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, cooldown=0)])
        tracker.record("api", 0, True)
        self.assertEqual(tracker.state("api", 0), HALF_OPEN)

    def test_open_circuit_keeps_recording_without_closing(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, cooldown=100)])
        tracker.record("api", 0, True)
        self.assertEqual(tracker.record("api", 1, False), OPEN)
        self.assertEqual(tracker.state("api", 50), OPEN)

    def test_services_are_independent(self) -> None:
        tracker = RetryBudgetTracker([budget("a", ratio=0.5), budget("b", ratio=0.5)])
        tracker.record("a", 0, True)
        self.assertEqual(tracker.state("a", 0), OPEN)
        self.assertEqual(tracker.state("b", 0), CLOSED)

    def test_out_of_order_record_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record("api", 5, False)
        with self.assertRaises(ValueError):
            tracker.record("api", 4, False)
        tracker.record("api", 5, False)  # equal timestamps are fine

    def test_query_before_last_record_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record("api", 5, False)
        with self.assertRaises(ValueError):
            tracker.state("api", 4)
        with self.assertRaises(ValueError):
            tracker.snapshot(4)

    def test_invalid_now_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(TypeError):
            tracker.snapshot("1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshot(-1)
        with self.assertRaises(ValueError):
            tracker.state("api", float("inf"))


class TestSnapshot(unittest.TestCase):
    def test_empty_tracker_snapshot_is_empty(self) -> None:
        self.assertEqual(RetryBudgetTracker([]).snapshot(0.0), ())

    def test_sorted_by_service_name(self) -> None:
        tracker = RetryBudgetTracker([budget("zeta"), budget("alpha"), budget("mid")])
        names = [s.service for s in tracker.snapshot(0)]
        self.assertEqual(names, ["alpha", "mid", "zeta"])

    def test_untouched_service_is_closed_and_empty(self) -> None:
        (snap,) = RetryBudgetTracker([budget()]).snapshot(0)
        self.assertEqual(snap, CircuitSnapshot("api", CLOSED, 0, 0, 0.0, None))


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_records(self) -> None:
        snaps = evaluate_retry_budgets([budget("a"), budget("b")], [], 0)
        self.assertEqual([s.state for s in snaps], [CLOSED, CLOSED])
        self.assertEqual([s.requests for s in snaps], [0, 0])

    def test_empty_budgets_with_records_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [RequestRecord("a", 0, False)], 0)

    def test_order_independent(self) -> None:
        records = [
            RequestRecord("api", 2, True),
            RequestRecord("api", 1, False),
            RequestRecord("api", 1, True),
            RequestRecord("db", 0, False),
        ]
        b = [budget("api", ratio=0.5), budget("db")]
        forward = evaluate_retry_budgets(b, records, 3)
        backward = evaluate_retry_budgets(b, list(reversed(records)), 3)
        self.assertEqual(forward, backward)
        self.assertEqual(forward[0].state, OPEN)

    def test_same_timestamp_ties_resolved_by_retried_flag(self) -> None:
        b = [budget(ratio=0.5)]
        recs = [RequestRecord("api", 1, True), RequestRecord("api", 1, False)]
        (snap,) = evaluate_retry_budgets(b, recs, 1)
        # Sorted as non-retry first: 0 retries then 1 retry out of 2 -> not > 0.5.
        self.assertEqual(snap.state, CLOSED)
        self.assertEqual(snap.retries, 1)

    def test_rejects_wrong_record_type(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [("api", 0, False)], 0)  # type: ignore[list-item]

    def test_rejects_non_iterable_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], None, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], "abc", 0)  # type: ignore[arg-type]

    def test_rejects_invalid_now(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [], None)  # type: ignore[arg-type]

    def test_now_before_last_record_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [RequestRecord("api", 5, False)], 4)


if __name__ == "__main__":
    unittest.main()
