import unittest

from repo_ready.d30b_retry_budget_237 import (
    CircuitState,
    CircuitTransition,
    ErrorBudget,
    RetryBudgetStatus,
    RetryBudgetTracker,
)


def _budget(service: str = "api", ratio: float = 0.5, window: float = 10.0, min_requests: int = 1) -> ErrorBudget:
    return ErrorBudget(service, ratio, window, min_requests)


class TestErrorBudget(unittest.TestCase):
    def test_valid_budget(self) -> None:
        budget = _budget()
        self.assertEqual(budget.service, "api")
        self.assertEqual(budget.min_requests, 1)

    def test_default_min_requests(self) -> None:
        self.assertEqual(ErrorBudget("svc", 0.1, 5).min_requests, 1)

    def test_boundary_ratios_allowed(self) -> None:
        ErrorBudget("svc", 0.0, 1.0)
        ErrorBudget("svc", 1.0, 1.0)

    def test_invalid_service(self) -> None:
        for value in ("", "   ", None, 3):
            with self.subTest(service=value):
                with self.assertRaises(ValueError):
                    ErrorBudget(value, 0.5, 1.0)  # type: ignore[arg-type]

    def test_invalid_ratio_type(self) -> None:
        for value in ("0.5", None, True):
            with self.subTest(ratio=value):
                with self.assertRaises(TypeError):
                    ErrorBudget("svc", value, 1.0)  # type: ignore[arg-type]

    def test_invalid_ratio_range(self) -> None:
        for value in (-0.1, 1.01, float("nan"), float("inf")):
            with self.subTest(ratio=value):
                with self.assertRaises(ValueError):
                    ErrorBudget("svc", value, 1.0)

    def test_invalid_window(self) -> None:
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(window=value):
                with self.assertRaises(ValueError):
                    ErrorBudget("svc", 0.5, value)
        with self.assertRaises(TypeError):
            ErrorBudget("svc", 0.5, "10")  # type: ignore[arg-type]

    def test_invalid_min_requests(self) -> None:
        with self.assertRaises(ValueError):
            ErrorBudget("svc", 0.5, 1.0, 0)
        with self.assertRaises(TypeError):
            ErrorBudget("svc", 0.5, 1.0, True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ErrorBudget("svc", 0.5, 1.0, 1.5)  # type: ignore[arg-type]


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_tracker(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.services(), ())
        self.assertEqual(tracker.transitions, ())
        self.assertEqual(tracker.snapshot(0.0), ())

    def test_services_sorted(self) -> None:
        tracker = RetryBudgetTracker([_budget("b"), _budget("a")])
        self.assertEqual(tracker.services(), ("a", "b"))

    def test_duplicate_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([_budget("a"), _budget("a")])

    def test_non_budget_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([("a", 0.5, 1.0)])  # type: ignore[list-item]


class TestObserve(unittest.TestCase):
    def test_stays_closed_within_budget(self) -> None:
        tracker = RetryBudgetTracker([_budget(ratio=0.5)])
        self.assertEqual(tracker.observe("api", 1.0, False), CircuitState.CLOSED)
        self.assertEqual(tracker.observe("api", 2.0, True), CircuitState.CLOSED)
        self.assertEqual(tracker.transitions, ())

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        tracker = RetryBudgetTracker([_budget(ratio=0.5)])
        tracker.observe("api", 1.0, False)
        self.assertEqual(tracker.observe("api", 2.0, True), CircuitState.CLOSED)

    def test_opens_when_ratio_exceeded(self) -> None:
        tracker = RetryBudgetTracker([_budget(ratio=0.5)])
        tracker.observe("api", 1.0, False)
        self.assertEqual(tracker.observe("api", 2.0, True), CircuitState.CLOSED)
        self.assertEqual(tracker.observe("api", 3.0, True), CircuitState.OPEN)
        self.assertEqual(
            tracker.transitions,
            (CircuitTransition("api", 3.0, CircuitState.CLOSED, CircuitState.OPEN),),
        )

    def test_min_requests_gates_opening(self) -> None:
        tracker = RetryBudgetTracker([_budget(ratio=0.0, min_requests=3)])
        self.assertEqual(tracker.observe("api", 1.0, True), CircuitState.CLOSED)
        self.assertEqual(tracker.observe("api", 2.0, True), CircuitState.CLOSED)
        self.assertEqual(tracker.observe("api", 3.0, True), CircuitState.OPEN)

    def test_closes_when_window_recovers(self) -> None:
        tracker = RetryBudgetTracker([_budget(ratio=0.5, window=10.0)])
        tracker.observe("api", 0.0, True)
        self.assertEqual(tracker.state("api"), CircuitState.OPEN)
        # The retry at t=0 leaves the window (-inf, 10] at t=10 boundary: cutoff 0 excluded.
        self.assertEqual(tracker.observe("api", 10.0, False), CircuitState.CLOSED)
        self.assertEqual(
            tracker.transitions[-1],
            CircuitTransition("api", 10.0, CircuitState.OPEN, CircuitState.CLOSED),
        )

    def test_window_is_half_open_on_old_edge(self) -> None:
        tracker = RetryBudgetTracker([_budget(ratio=0.5, window=10.0)])
        tracker.observe("api", 0.0, True)
        # At t=9.5 the t=0 retry is still inside the window: 1 of 2 => ratio 0.5, closed.
        self.assertEqual(tracker.observe("api", 9.5, False), CircuitState.CLOSED)
        # At t=10.0 the retry at t=0 falls out: 0 of 2 retries.
        self.assertEqual(tracker.observe("api", 10.0, False), CircuitState.CLOSED)
        self.assertEqual(tracker.snapshot(10.0)[0].retries, 0)

    def test_services_are_independent(self) -> None:
        tracker = RetryBudgetTracker([_budget("a", 0.0), _budget("b", 1.0)])
        self.assertEqual(tracker.observe("a", 1.0, True), CircuitState.OPEN)
        self.assertEqual(tracker.observe("b", 1.0, True), CircuitState.CLOSED)
        self.assertEqual(tracker.state("a"), CircuitState.OPEN)
        self.assertEqual(tracker.state("b"), CircuitState.CLOSED)

    def test_transitions_are_deterministic(self) -> None:
        events = [(1.0, True), (2.0, True), (3.0, False), (12.0, False), (13.5, True), (13.6, True)]

        def run() -> tuple[CircuitTransition, ...]:
            tracker = RetryBudgetTracker([_budget(ratio=0.5, window=10.0)])
            for ts, flag in events:
                tracker.observe("api", ts, flag)
            return tracker.transitions

        self.assertEqual(run(), run())
        self.assertEqual(
            [(t.timestamp, t.to_state) for t in run()],
            [(1.0, CircuitState.OPEN), (12.0, CircuitState.CLOSED), (13.6, CircuitState.OPEN)],
        )

    def test_unknown_service(self) -> None:
        tracker = RetryBudgetTracker([_budget("api")])
        with self.assertRaises(ValueError):
            tracker.observe("other", 1.0, False)
        with self.assertRaises(ValueError):
            tracker.state("other")

    def test_non_string_service(self) -> None:
        tracker = RetryBudgetTracker([_budget("api")])
        with self.assertRaises(TypeError):
            tracker.observe(None, 1.0, False)  # type: ignore[arg-type]

    def test_invalid_timestamp(self) -> None:
        tracker = RetryBudgetTracker([_budget("api")])
        with self.assertRaises(TypeError):
            tracker.observe("api", "1", False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            tracker.observe("api", True, False)  # type: ignore[arg-type]
        for value in (float("nan"), float("inf")):
            with self.subTest(timestamp=value):
                with self.assertRaises(ValueError):
                    tracker.observe("api", value, False)

    def test_invalid_is_retry(self) -> None:
        tracker = RetryBudgetTracker([_budget("api")])
        for value in (1, 0, None, "yes"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    tracker.observe("api", 1.0, value)  # type: ignore[arg-type]

    def test_out_of_order_rejected(self) -> None:
        tracker = RetryBudgetTracker([_budget("api"), _budget("other")])
        tracker.observe("api", 5.0, False)
        with self.assertRaises(ValueError):
            tracker.observe("api", 4.0, False)
        # Other services are unaffected by the ordering of this one.
        tracker.observe("other", 1.0, False)

    def test_equal_timestamps_allowed(self) -> None:
        tracker = RetryBudgetTracker([_budget("api", ratio=0.5)])
        tracker.observe("api", 1.0, False)
        self.assertEqual(tracker.observe("api", 1.0, True), CircuitState.CLOSED)

    def test_failed_observe_does_not_mutate(self) -> None:
        tracker = RetryBudgetTracker([_budget("api", ratio=0.0)])
        with self.assertRaises(TypeError):
            tracker.observe("api", 1.0, "no")  # type: ignore[arg-type]
        self.assertEqual(tracker.snapshot(1.0)[0].total, 0)
        self.assertEqual(tracker.state("api"), CircuitState.CLOSED)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_fields_and_order(self) -> None:
        tracker = RetryBudgetTracker([_budget("b", 0.25), _budget("a", 0.5)])
        tracker.observe("a", 1.0, True)
        tracker.observe("a", 2.0, False)
        tracker.observe("b", 1.5, False)
        statuses = tracker.snapshot(2.0)
        self.assertEqual([s.service for s in statuses], ["a", "b"])
        self.assertEqual(
            statuses[0],
            RetryBudgetStatus("a", 2, 1, 0.5, 0.5, CircuitState.CLOSED),
        )
        self.assertEqual(statuses[1].total, 1)
        self.assertEqual(statuses[1].retry_ratio, 0.0)

    def test_snapshot_ages_out_events(self) -> None:
        tracker = RetryBudgetTracker([_budget("api", ratio=0.5, window=5.0)])
        tracker.observe("api", 1.0, True)
        status = tracker.snapshot(100.0)[0]
        self.assertEqual((status.total, status.retries, status.retry_ratio), (0, 0, 0.0))

    def test_snapshot_does_not_change_state(self) -> None:
        tracker = RetryBudgetTracker([_budget("api", ratio=0.5, window=5.0)])
        tracker.observe("api", 1.0, True)
        self.assertEqual(tracker.state("api"), CircuitState.OPEN)
        tracker.snapshot(100.0)
        self.assertEqual(tracker.state("api"), CircuitState.OPEN)
        self.assertEqual(len(tracker.transitions), 1)

    def test_snapshot_invalid_now(self) -> None:
        tracker = RetryBudgetTracker([_budget("api")])
        with self.assertRaises(TypeError):
            tracker.snapshot("1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            tracker.snapshot(False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshot(float("nan"))


if __name__ == "__main__":
    unittest.main()
