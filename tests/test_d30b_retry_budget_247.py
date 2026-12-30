import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_retry_budget_247 import (
    CLOSED,
    OPEN,
    STATES,
    CircuitTransition,
    RetryBudget,
    RetryBudgetStatus,
    RetryBudgetTracker,
    RetryObservation,
    parse_observation,
)


def budget(service="api", ratio=0.5, window=10.0, min_requests=1):
    return RetryBudget(service, ratio, window, min_requests)


class TestRetryObservation(unittest.TestCase):
    def test_valid_and_frozen(self) -> None:
        obs = RetryObservation("api", 3, True)
        self.assertEqual(obs.timestamp, 3.0)
        self.assertIsInstance(obs.timestamp, float)
        with self.assertRaises(FrozenInstanceError):
            obs.service = "other"  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        with self.assertRaises(ValueError):
            RetryObservation("  ", 0, False)
        with self.assertRaises(ValueError):
            RetryObservation(None, 0, False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryObservation("api", "1", False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryObservation("api", True, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryObservation("api", -0.1, False)
        with self.assertRaises(ValueError):
            RetryObservation("api", float("nan"), False)
        with self.assertRaises(ValueError):
            RetryObservation("api", float("inf"), False)
        with self.assertRaises(TypeError):
            RetryObservation("api", 1, 1)  # type: ignore[arg-type]


class TestRetryBudget(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        b = RetryBudget("api", 1, 0.5, 1)
        self.assertEqual(b.max_retry_ratio, 1.0)
        self.assertEqual(b.window_seconds, 0.5)
        self.assertEqual(budget(ratio=0.25).max_retry_ratio, 0.25)

    def test_invalid_values(self) -> None:
        for ratio in (0, -0.1, 1.01, float("nan")):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                budget(ratio=ratio)
        for window in (0, -1, float("inf")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                budget(window=window)
        for min_requests in (0, -3):
            with self.subTest(min_requests=min_requests), self.assertRaises(ValueError):
                budget(min_requests=min_requests)
        with self.assertRaises(TypeError):
            budget(min_requests=True)
        with self.assertRaises(TypeError):
            budget(min_requests=1.0)
        with self.assertRaises(TypeError):
            budget(ratio=True)
        with self.assertRaises(ValueError):
            budget(service="")


class TestParseObservation(unittest.TestCase):
    def test_parses_mapping(self) -> None:
        obs = parse_observation({"service": "api", "timestamp": 2, "is_retry": False})
        self.assertEqual(obs, RetryObservation("api", 2, False))

    def test_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            parse_observation(["api", 1, True])  # type: ignore[arg-type]
        with self.assertRaises(ValueError) as ctx:
            parse_observation({"service": "api"})
        self.assertIn("timestamp", str(ctx.exception))
        self.assertIn("is_retry", str(ctx.exception))
        with self.assertRaises(TypeError):
            parse_observation({"service": "api", "timestamp": 1, "is_retry": "yes"})


class TestTrackerConstruction(unittest.TestCase):
    def test_rejects_bad_budgets(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("a"), budget("a")])
        with self.assertRaises(TypeError):
            RetryBudgetTracker([{"service": "a"}])  # type: ignore[list-item]

    def test_empty_tracker(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.statuses(5), [])
        self.assertEqual(tracker.transitions(), ())

    def test_unknown_service_raises(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(KeyError):
            tracker.record(RetryObservation("db", 1, False))
        with self.assertRaises(KeyError):
            tracker.status("db", 1)
        with self.assertRaises(KeyError):
            tracker.transitions("db")


class TestRetryBudgetTracker(unittest.TestCase):
    def test_no_requests_is_closed_with_zero_ratio(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        status = tracker.status("api", 0)
        self.assertEqual(status, RetryBudgetStatus("api", 0.0, 0, 0, 0.0, CLOSED))

    def test_ratio_and_open_transition(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, window=10)])
        tracker.record({"service": "api", "timestamp": 1, "is_retry": False})
        tracker.record({"service": "api", "timestamp": 2, "is_retry": True})
        status = tracker.status("api", 2)
        self.assertEqual((status.requests, status.retries), (2, 1))
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertEqual(status.state, CLOSED)  # equal to budget stays closed
        tracker.record(RetryObservation("api", 3, True))
        status = tracker.status("api", 3)
        self.assertEqual(status.state, OPEN)
        self.assertEqual(
            tracker.transitions(),
            (CircuitTransition("api", 3.0, CLOSED, OPEN),),
        )

    def test_min_requests_gates_opening(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, min_requests=3)])
        tracker.record(RetryObservation("api", 1, True))
        tracker.record(RetryObservation("api", 2, True))
        self.assertEqual(tracker.status("api", 2).state, CLOSED)
        tracker.record(RetryObservation("api", 3, True))
        self.assertEqual(tracker.status("api", 3).state, OPEN)

    def test_window_boundary_is_half_open(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, window=10)])
        tracker.record(RetryObservation("api", 0, True))
        tracker.record(RetryObservation("api", 5, False))
        # Window (0, 10]: the retry at t=0 is excluded at now=10.
        status = tracker.status("api", 10)
        self.assertEqual((status.requests, status.retries), (1, 0))
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(tracker.status("api", 9.5).requests, 2)

    def test_recovers_and_logs_close_transition(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, window=10)])
        tracker.record(RetryObservation("api", 1, True))
        self.assertEqual(tracker.status("api", 1).state, OPEN)
        tracker.record(RetryObservation("api", 20, False))
        status = tracker.status("api", 20)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(
            tracker.transitions("api"),
            (
                CircuitTransition("api", 1.0, CLOSED, OPEN),
                CircuitTransition("api", 20.0, OPEN, CLOSED),
            ),
        )

    def test_status_without_change_logs_nothing(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.status("api", 1)
        tracker.status("api", 2)
        self.assertEqual(tracker.transitions(), ())

    def test_statuses_sorted_by_service(self) -> None:
        tracker = RetryBudgetTracker([budget("zeta"), budget("alpha")])
        tracker.record(RetryObservation("zeta", 1, True))
        result = tracker.statuses(1)
        self.assertEqual([s.service for s in result], ["alpha", "zeta"])
        self.assertEqual(result[1].state, OPEN)
        self.assertEqual(result[0].state, CLOSED)

    def test_transitions_filtered_by_service(self) -> None:
        tracker = RetryBudgetTracker([budget("a"), budget("b")])
        tracker.record(RetryObservation("b", 1, True))
        tracker.status("a", 1)
        tracker.status("b", 1)
        self.assertEqual(len(tracker.transitions()), 1)
        self.assertEqual(tracker.transitions("a"), ())
        self.assertEqual(tracker.transitions("b")[0].to_state, OPEN)

    def test_out_of_order_observation_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(RetryObservation("api", 5, False))
        tracker.record(RetryObservation("api", 5, False))  # equal is fine
        with self.assertRaises(ValueError):
            tracker.record(RetryObservation("api", 4, False))

    def test_status_rejects_bad_now(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(RetryObservation("api", 5, False))
        with self.assertRaises(ValueError):
            tracker.status("api", 4)
        with self.assertRaises(ValueError):
            tracker.status("api", -1)
        with self.assertRaises(TypeError):
            tracker.status("api", "5")  # type: ignore[arg-type]

    def test_old_events_are_pruned_without_changing_results(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=1.0, window=5)])
        for t in range(100):
            tracker.record(RetryObservation("api", float(t), t % 2 == 0))
        status = tracker.status("api", 99)
        self.assertEqual(status.requests, 5)
        self.assertEqual(status.retries, 2)
        self.assertEqual(len(tracker._events["api"]), 5)

    def test_states_constant(self) -> None:
        self.assertEqual(STATES, (CLOSED, OPEN))


if __name__ == "__main__":
    unittest.main()
