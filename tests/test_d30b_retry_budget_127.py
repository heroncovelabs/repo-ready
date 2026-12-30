import dataclasses
import unittest

from repo_ready.d30b_retry_budget_127 import (
    MAX_TIMESTAMP,
    BudgetSnapshot,
    CircuitState,
    RetryBudgetPolicy,
    RetryBudgetTracker,
)


def policy(**overrides: object) -> RetryBudgetPolicy:
    values: dict[str, object] = {
        "window_seconds": 60,
        "max_retry_ratio": 0.5,
        "error_budget": 0.2,
        "min_requests": 4,
        "cooldown_seconds": 30,
    }
    values.update(overrides)
    return RetryBudgetPolicy(**values)  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_valid_policy_normalises_numbers_to_float(self) -> None:
        p = policy()
        self.assertIsInstance(p.window_seconds, float)
        self.assertIsInstance(p.cooldown_seconds, float)
        self.assertEqual(p.min_requests, 4)

    def test_defaults(self) -> None:
        p = RetryBudgetPolicy(window_seconds=10, max_retry_ratio=0, error_budget=1)
        self.assertEqual(p.min_requests, 1)
        self.assertEqual(p.cooldown_seconds, 0.0)

    def test_boundary_values_accepted(self) -> None:
        RetryBudgetPolicy(window_seconds=MAX_TIMESTAMP, max_retry_ratio=0, error_budget=0, cooldown_seconds=0)
        RetryBudgetPolicy(window_seconds=1e-9, max_retry_ratio=1, error_budget=1, cooldown_seconds=MAX_TIMESTAMP)

    def test_window_must_be_positive(self) -> None:
        for bad in (0, -1, 0.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy(window_seconds=bad)

    def test_window_upper_bound(self) -> None:
        with self.assertRaises(ValueError):
            policy(window_seconds=MAX_TIMESTAMP * 2)

    def test_ratio_bounds(self) -> None:
        for field_name in ("max_retry_ratio", "error_budget"):
            for bad in (-0.1, 1.1):
                with self.subTest(field=field_name, bad=bad), self.assertRaises(ValueError):
                    policy(**{field_name: bad})

    def test_cooldown_must_not_be_negative(self) -> None:
        with self.assertRaises(ValueError):
            policy(cooldown_seconds=-1)

    def test_min_requests_must_be_positive_int(self) -> None:
        for bad in (0, -3, 2.0, "4", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy(min_requests=bad)

    def test_rejects_bool_numbers(self) -> None:
        for field_name in ("window_seconds", "max_retry_ratio", "error_budget", "cooldown_seconds", "min_requests"):
            with self.subTest(field=field_name), self.assertRaises(ValueError):
                policy(**{field_name: True})

    def test_rejects_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy(window_seconds=bad)

    def test_rejects_huge_int_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            policy(window_seconds=10**400)
        with self.assertRaises(ValueError):
            policy(cooldown_seconds=10**400)

    def test_rejects_non_numeric_types(self) -> None:
        for bad in ("60", None, [1], {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy(max_retry_ratio=bad)

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy().error_budget = 0.9  # type: ignore[misc]


class TestTrackerConstruction(unittest.TestCase):
    def test_requires_policy_instance(self) -> None:
        for bad in (None, {"window_seconds": 1}, "policy"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryBudgetTracker(bad)  # type: ignore[arg-type]

    def test_empty_tracker(self) -> None:
        tracker = RetryBudgetTracker(policy())
        self.assertEqual(tracker.services(), [])
        self.assertEqual(tracker.snapshots(10), [])
        self.assertEqual(tracker.policy, policy())


class TestRecordValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker(policy())

    def test_rejects_bad_service(self) -> None:
        for bad in ("", "   ", None, 3, ["api"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.tracker.record(bad, 1)  # type: ignore[arg-type]
        self.assertEqual(self.tracker.services(), [])

    def test_service_is_stripped(self) -> None:
        self.tracker.record("  api  ", 1)
        self.assertEqual(self.tracker.services(), ["api"])

    def test_rejects_bad_timestamp(self) -> None:
        for bad in (-1, float("nan"), float("inf"), True, "1", None, 10**400, MAX_TIMESTAMP * 2):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.tracker.record("api", bad)

    def test_rejects_non_bool_flags(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record("api", 1, retry=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.tracker.record("api", 1, failure="yes")  # type: ignore[arg-type]

    def test_failed_record_leaves_no_trace(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record("api", 1, retry=None)  # type: ignore[arg-type]
        self.assertEqual(self.tracker.services(), [])


class TestEvaluateValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker(policy())

    def test_rejects_bad_now(self) -> None:
        for bad in (-1, float("nan"), False, "10", None, 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.tracker.evaluate("api", bad)

    def test_rejects_bad_service(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.evaluate("", 1)

    def test_now_must_not_decrease(self) -> None:
        self.tracker.evaluate("api", 100)
        with self.assertRaises(ValueError):
            self.tracker.evaluate("api", 99.5)
        with self.assertRaises(ValueError):
            self.tracker.snapshots(50)

    def test_equal_now_is_allowed(self) -> None:
        self.tracker.evaluate("api", 100)
        self.assertEqual(self.tracker.evaluate("api", 100).now, 100.0)

    def test_failed_evaluate_does_not_move_clock(self) -> None:
        self.tracker.evaluate("api", 100)
        with self.assertRaises(ValueError):
            self.tracker.evaluate("", 200)
        self.assertEqual(self.tracker.evaluate("api", 100).now, 100.0)


class TestWindowCounting(unittest.TestCase):
    def test_empty_window_has_zero_ratios(self) -> None:
        snap = RetryBudgetTracker(policy()).evaluate("api", 10)
        self.assertIsInstance(snap, BudgetSnapshot)
        self.assertEqual((snap.requests, snap.retries, snap.failures), (0, 0, 0))
        self.assertEqual((snap.retry_ratio, snap.error_ratio), (0.0, 0.0))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertIsNone(snap.opened_at)

    def test_counts_and_ratios(self) -> None:
        tracker = RetryBudgetTracker(policy(min_requests=10))
        tracker.record("api", 1)
        tracker.record("api", 2, retry=True)
        tracker.record("api", 3, failure=True)
        tracker.record("api", 4, retry=True, failure=True)
        snap = tracker.evaluate("api", 5)
        self.assertEqual((snap.requests, snap.retries, snap.failures), (4, 2, 2))
        self.assertEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.error_ratio, 0.5)

    def test_window_lower_edge_is_exclusive(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, min_requests=10))
        tracker.record("api", 0)
        tracker.record("api", 5)
        self.assertEqual(tracker.evaluate("api", 10).requests, 1)

    def test_window_upper_edge_is_inclusive(self) -> None:
        tracker = RetryBudgetTracker(policy(min_requests=10))
        tracker.record("api", 10)
        self.assertEqual(tracker.evaluate("api", 10).requests, 1)

    def test_events_after_now_are_not_counted(self) -> None:
        tracker = RetryBudgetTracker(policy(min_requests=10))
        tracker.record("api", 20, failure=True)
        snap = tracker.evaluate("api", 10)
        self.assertEqual(snap.requests, 0)
        self.assertEqual(tracker.evaluate("api", 25).failures, 1)

    def test_old_events_slide_out(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, min_requests=10))
        tracker.record("api", 1, failure=True)
        tracker.record("api", 8)
        self.assertEqual(tracker.evaluate("api", 9).failures, 1)
        snap = tracker.evaluate("api", 12)
        self.assertEqual((snap.requests, snap.failures), (1, 0))

    def test_out_of_order_records_are_counted_the_same(self) -> None:
        events = [(1, {}), (3, {"retry": True}), (2, {"failure": True})]
        forward = RetryBudgetTracker(policy(min_requests=10))
        backward = RetryBudgetTracker(policy(min_requests=10))
        for ts, flags in events:
            forward.record("api", ts, **flags)
        for ts, flags in reversed(events):
            backward.record("api", ts, **flags)
        self.assertEqual(forward.evaluate("api", 5), backward.evaluate("api", 5))

    def test_services_are_isolated(self) -> None:
        tracker = RetryBudgetTracker(policy(min_requests=10))
        tracker.record("api", 1, failure=True)
        tracker.record("db", 1)
        self.assertEqual(tracker.evaluate("db", 2).failures, 0)
        self.assertEqual(tracker.evaluate("api", 2).failures, 1)


class TestCircuitTransitions(unittest.TestCase):
    def test_breach_on_error_budget_opens_circuit(self) -> None:
        tracker = RetryBudgetTracker(policy(error_budget=0.25, min_requests=4))
        for ts in (1, 2, 3):
            tracker.record("api", ts)
        tracker.record("api", 4, failure=True)
        snap = tracker.evaluate("api", 5)
        self.assertEqual(snap.error_ratio, 0.25)
        self.assertEqual(snap.state, CircuitState.CLOSED)  # exactly at budget is not a breach
        tracker.record("api", 6, failure=True)
        snap = tracker.evaluate("api", 7)
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 7.0)

    def test_breach_on_retry_ratio_opens_circuit(self) -> None:
        tracker = RetryBudgetTracker(policy(max_retry_ratio=0.5, min_requests=4))
        tracker.record("api", 1, retry=True)
        tracker.record("api", 2, retry=True)
        tracker.record("api", 3)
        self.assertEqual(tracker.evaluate("api", 4).state, CircuitState.CLOSED)  # 2/3 retries, 2/4 == limit
        tracker.record("api", 5, retry=True)
        snap = tracker.evaluate("api", 6)
        self.assertEqual(snap.retry_ratio, 0.75)
        self.assertEqual(snap.state, CircuitState.OPEN)

    def test_min_requests_gates_breach(self) -> None:
        tracker = RetryBudgetTracker(policy(error_budget=0, min_requests=3))
        tracker.record("api", 1, failure=True)
        tracker.record("api", 2, failure=True)
        self.assertEqual(tracker.evaluate("api", 3).state, CircuitState.CLOSED)
        tracker.record("api", 4, failure=True)
        self.assertEqual(tracker.evaluate("api", 5).state, CircuitState.OPEN)

    def test_open_circuit_stays_open_until_cooldown_passes(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, error_budget=0, min_requests=1, cooldown_seconds=20))
        tracker.record("api", 1, failure=True)
        self.assertEqual(tracker.evaluate("api", 2).state, CircuitState.OPEN)
        # The failure has left the window, so the window no longer breaches.
        self.assertEqual(tracker.evaluate("api", 12).state, CircuitState.OPEN)
        self.assertEqual(tracker.evaluate("api", 21).state, CircuitState.OPEN)
        snap = tracker.evaluate("api", 22)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertIsNone(snap.opened_at)

    def test_open_circuit_does_not_close_while_breaching(self) -> None:
        tracker = RetryBudgetTracker(policy(error_budget=0, min_requests=1, cooldown_seconds=5))
        tracker.record("api", 1, failure=True)
        tracker.evaluate("api", 2)
        tracker.record("api", 100, failure=True)
        snap = tracker.evaluate("api", 100)
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 2.0)

    def test_zero_cooldown_closes_as_soon_as_window_recovers(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=3, error_budget=0, min_requests=1, cooldown_seconds=0))
        tracker.record("api", 1, failure=True)
        self.assertEqual(tracker.evaluate("api", 1).state, CircuitState.OPEN)
        tracker.record("api", 5)
        self.assertEqual(tracker.evaluate("api", 5).state, CircuitState.CLOSED)

    def test_reopens_after_recovery_when_breach_returns(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, error_budget=0, min_requests=1, cooldown_seconds=0))
        tracker.record("api", 1, failure=True)
        tracker.evaluate("api", 1)
        self.assertEqual(tracker.evaluate("api", 20).state, CircuitState.CLOSED)
        tracker.record("api", 21, failure=True)
        snap = tracker.evaluate("api", 21)
        self.assertEqual((snap.state, snap.opened_at), (CircuitState.OPEN, 21.0))

    def test_transitions_are_deterministic(self) -> None:
        def run() -> list[BudgetSnapshot]:
            tracker = RetryBudgetTracker(policy(window_seconds=10, error_budget=0.4, min_requests=2, cooldown_seconds=4))
            tracker.record("api", 1, failure=True)
            tracker.record("api", 2)
            tracker.record("db", 2, retry=True)
            tracker.record("api", 3, failure=True)
            return [tracker.evaluate("api", t) for t in (2, 3, 6, 9, 12, 20)]

        self.assertEqual(run(), run())

    def test_services_transition_independently(self) -> None:
        tracker = RetryBudgetTracker(policy(error_budget=0, min_requests=1))
        tracker.record("api", 1, failure=True)
        tracker.record("db", 1)
        by_name = {s.service: s.state for s in tracker.snapshots(2)}
        self.assertEqual(by_name, {"api": CircuitState.OPEN, "db": CircuitState.CLOSED})


class TestSnapshots(unittest.TestCase):
    def test_sorted_by_service_name(self) -> None:
        tracker = RetryBudgetTracker(policy())
        for name in ("zeta", "alpha", "mid"):
            tracker.record(name, 1)
        self.assertEqual([s.service for s in tracker.snapshots(2)], ["alpha", "mid", "zeta"])
        self.assertEqual(tracker.services(), ["alpha", "mid", "zeta"])

    def test_snapshot_is_frozen(self) -> None:
        snap = RetryBudgetTracker(policy()).evaluate("api", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.requests = 9  # type: ignore[misc]

    def test_boundary_timestamps(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=MAX_TIMESTAMP, min_requests=10))
        tracker.record("api", 0)  # outside the exclusive lower edge
        tracker.record("api", 1)
        tracker.record("api", MAX_TIMESTAMP)
        self.assertEqual(tracker.evaluate("api", MAX_TIMESTAMP).requests, 2)


if __name__ == "__main__":
    unittest.main()
