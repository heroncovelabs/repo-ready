import dataclasses
import unittest

from repo_ready.d29a_retry_budget_137 import (
    BudgetSnapshot,
    CircuitState,
    RetryBudgetPolicy,
    RetryBudgetTracker,
    RetryRecord,
)


def make_policy(**overrides: object) -> RetryBudgetPolicy:
    values: dict[str, object] = {
        "window_seconds": 10.0,
        "max_retry_ratio": 0.5,
        "error_budget": 0.2,
        "min_attempts": 1,
        "open_duration_seconds": 5.0,
    }
    values.update(overrides)
    return RetryBudgetPolicy(**values)  # type: ignore[arg-type]


class TestRetryBudgetPolicy(unittest.TestCase):
    def test_valid_policy_is_frozen(self) -> None:
        policy = make_policy()
        self.assertEqual(policy.window_seconds, 10.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.window_seconds = 1.0  # type: ignore[misc]

    def test_integers_are_normalised_to_float(self) -> None:
        policy = make_policy(window_seconds=10, open_duration_seconds=0)
        self.assertIsInstance(policy.window_seconds, float)
        self.assertIsInstance(policy.open_duration_seconds, float)

    def test_boundary_values_accepted(self) -> None:
        make_policy(max_retry_ratio=0, error_budget=1, min_attempts=1, open_duration_seconds=0)

    def test_rejects_out_of_range(self) -> None:
        cases = [
            {"window_seconds": 0},
            {"window_seconds": -1.0},
            {"max_retry_ratio": -0.1},
            {"error_budget": 0},
            {"error_budget": 1.5},
            {"min_attempts": 0},
            {"open_duration_seconds": -1},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    make_policy(**overrides)

    def test_rejects_wrong_types(self) -> None:
        cases = [
            {"window_seconds": "10"},
            {"window_seconds": None},
            {"window_seconds": True},
            {"max_retry_ratio": [0.5]},
            {"error_budget": "0.2"},
            {"min_attempts": 1.0},
            {"min_attempts": True},
            {"open_duration_seconds": False},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(TypeError):
                    make_policy(**overrides)

    def test_rejects_non_finite_and_overflowing_values(self) -> None:
        cases = [
            {"window_seconds": float("nan")},
            {"window_seconds": float("inf")},
            {"max_retry_ratio": float("-inf")},
            {"window_seconds": 10**400},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    make_policy(**overrides)


class TestRetryRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = RetryRecord("api", 3, requests=10, retries=2, errors=1)
        self.assertEqual((record.service, record.timestamp), ("api", 3.0))
        self.assertIsInstance(record.timestamp, float)

    def test_defaults_for_retries_and_errors(self) -> None:
        record = RetryRecord("api", 0, requests=4)
        self.assertEqual((record.retries, record.errors), (0, 0))

    def test_rejects_wrong_service(self) -> None:
        for service in (None, 7, ["api"], b"api"):
            with self.subTest(service=service):
                with self.assertRaises(TypeError):
                    RetryRecord(service, 0, 1)  # type: ignore[arg-type]

    def test_rejects_empty_service(self) -> None:
        for service in ("", "   "):
            with self.subTest(service=service):
                with self.assertRaises(ValueError):
                    RetryRecord(service, 0, 1)

    def test_rejects_bad_timestamp(self) -> None:
        for ts in (None, "1", True, [1]):
            with self.subTest(ts=ts):
                with self.assertRaises(TypeError):
                    RetryRecord("api", ts, 1)  # type: ignore[arg-type]
        for ts in (float("nan"), float("inf"), 10**400):
            with self.subTest(ts=ts):
                with self.assertRaises(ValueError):
                    RetryRecord("api", ts, 1)

    def test_rejects_bad_counts(self) -> None:
        for field_name in ("requests", "retries", "errors"):
            kwargs = {"requests": 5, "retries": 0, "errors": 0}
            for bad in (-1, 1.0, True, "2", None, [1]):
                with self.subTest(field=field_name, value=bad):
                    kwargs[field_name] = bad
                    expected = ValueError if type(bad) is int else TypeError
                    with self.assertRaises(expected):
                        RetryRecord("api", 0, **kwargs)  # type: ignore[arg-type]
                    kwargs[field_name] = 0

    def test_rejects_retries_without_requests(self) -> None:
        with self.assertRaises(ValueError):
            RetryRecord("api", 0, requests=0, retries=1)

    def test_rejects_errors_above_attempts(self) -> None:
        with self.assertRaises(ValueError):
            RetryRecord("api", 0, requests=2, retries=1, errors=4)
        RetryRecord("api", 0, requests=2, retries=1, errors=3)

    def test_zero_requests_is_valid(self) -> None:
        RetryRecord("api", 0, requests=0, retries=0, errors=0)


class TestTrackerConstruction(unittest.TestCase):
    def test_requires_policy(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker({"window_seconds": 10})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]

    def test_empty_tracker(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        self.assertEqual(tracker.services(), ())
        self.assertEqual(tracker.snapshots(0), ())
        self.assertIs(tracker.policy.window_seconds, 10.0)


class TestTrackerBehaviour(unittest.TestCase):
    def test_healthy_traffic_stays_closed(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        snap = tracker.record(RetryRecord("api", 1, requests=10, retries=1, errors=0))
        self.assertIsInstance(snap, BudgetSnapshot)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertAlmostEqual(snap.retry_ratio, 0.1)
        self.assertEqual(snap.error_ratio, 0.0)
        self.assertIsNone(snap.opened_at)
        self.assertEqual(snap.window_attempts, 11)

    def test_retry_ratio_breach_opens_circuit(self) -> None:
        tracker = RetryBudgetTracker(make_policy(max_retry_ratio=0.5))
        snap = tracker.record(RetryRecord("api", 1, requests=10, retries=6, errors=0))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 1.0)

    def test_retry_ratio_equal_to_limit_does_not_open(self) -> None:
        tracker = RetryBudgetTracker(make_policy(max_retry_ratio=0.5))
        snap = tracker.record(RetryRecord("api", 1, requests=10, retries=5, errors=0))
        self.assertEqual(snap.state, CircuitState.CLOSED)

    def test_error_budget_breach_opens_circuit(self) -> None:
        tracker = RetryBudgetTracker(make_policy(error_budget=0.2))
        snap = tracker.record(RetryRecord("api", 1, requests=4, retries=0, errors=2))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.error_ratio, 0.5)

    def test_error_budget_equal_to_limit_does_not_open(self) -> None:
        tracker = RetryBudgetTracker(make_policy(error_budget=0.5))
        snap = tracker.record(RetryRecord("api", 1, requests=4, retries=0, errors=2))
        self.assertEqual(snap.state, CircuitState.CLOSED)

    def test_min_attempts_gates_breach(self) -> None:
        tracker = RetryBudgetTracker(make_policy(error_budget=0.2, min_attempts=5))
        snap = tracker.record(RetryRecord("api", 1, requests=1, errors=1))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        snap = tracker.record(RetryRecord("api", 2, requests=2, errors=0))
        self.assertEqual(snap.window_attempts, 3)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        snap = tracker.record(RetryRecord("api", 3, requests=1, errors=0))
        self.assertEqual(snap.window_attempts, 4)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        snap = tracker.record(RetryRecord("api", 4, requests=1, errors=1))
        self.assertEqual(snap.window_attempts, 5)
        self.assertEqual(snap.state, CircuitState.OPEN)

    def test_window_slides_old_records_out(self) -> None:
        tracker = RetryBudgetTracker(make_policy(window_seconds=10, error_budget=0.5))
        tracker.record(RetryRecord("api", 0, requests=10, errors=0))
        snap = tracker.record(RetryRecord("api", 5, requests=2, errors=2))
        self.assertEqual(snap.window_requests, 12)
        self.assertEqual(snap.window_errors, 2)
        snap = tracker.record(RetryRecord("api", 10, requests=2, errors=0))
        self.assertEqual(snap.window_requests, 4)
        self.assertEqual(snap.window_errors, 2)

    def test_window_lower_bound_is_exclusive(self) -> None:
        tracker = RetryBudgetTracker(make_policy(window_seconds=10))
        tracker.record(RetryRecord("api", 0, requests=1))
        self.assertEqual(tracker.snapshot("api", 9.999).window_requests, 1)
        self.assertEqual(tracker.snapshot("api", 10).window_requests, 0)

        other = RetryBudgetTracker(make_policy(window_seconds=10))
        other.record(RetryRecord("api", 0, requests=1))
        self.assertEqual(other.snapshot("api", 9.999).window_requests, 1)

    def test_zero_requests_snapshot_has_zero_ratios(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        snap = tracker.record(RetryRecord("api", 0, requests=0))
        self.assertEqual((snap.retry_ratio, snap.error_ratio), (0.0, 0.0))
        self.assertEqual(snap.state, CircuitState.CLOSED)

    def test_open_circuit_stays_open_until_duration_elapses(self) -> None:
        tracker = RetryBudgetTracker(make_policy(open_duration_seconds=5))
        tracker.record(RetryRecord("api", 0, requests=2, errors=2))
        self.assertEqual(tracker.snapshot("api", 4.999).state, CircuitState.OPEN)
        self.assertEqual(tracker.snapshot("api", 5).state, CircuitState.CLOSED)

    def test_close_clears_history_so_old_failures_do_not_reopen(self) -> None:
        tracker = RetryBudgetTracker(make_policy(open_duration_seconds=5, error_budget=0.5))
        tracker.record(RetryRecord("api", 0, requests=2, errors=2))
        snap = tracker.record(RetryRecord("api", 6, requests=2, errors=0))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual(snap.window_errors, 0)
        self.assertEqual(snap.window_requests, 2)

    def test_records_during_open_do_not_extend_open_period(self) -> None:
        tracker = RetryBudgetTracker(make_policy(open_duration_seconds=5))
        tracker.record(RetryRecord("api", 0, requests=2, errors=2))
        snap = tracker.record(RetryRecord("api", 3, requests=1, errors=0))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 0.0)
        self.assertEqual(tracker.snapshot("api", 5).state, CircuitState.CLOSED)

    def test_reopens_when_new_failures_breach_after_close(self) -> None:
        tracker = RetryBudgetTracker(make_policy(open_duration_seconds=5, error_budget=0.5))
        tracker.record(RetryRecord("api", 0, requests=2, errors=2))
        snap = tracker.record(RetryRecord("api", 7, requests=2, errors=2))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 7.0)

    def test_time_passing_can_open_circuit_via_snapshot(self) -> None:
        # Old zero-retry traffic leaves the window, so the retry ratio rises.
        tracker = RetryBudgetTracker(make_policy(window_seconds=10, max_retry_ratio=1.0))
        tracker.record(RetryRecord("api", 0, requests=10, retries=0))
        tracker.record(RetryRecord("api", 9, requests=1, retries=1))
        self.assertEqual(tracker.snapshot("api", 9).state, CircuitState.CLOSED)
        snap = tracker.snapshot("api", 10)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual(snap.retry_ratio, 1.0)
        snap = tracker.snapshot("api", 10.5)
        self.assertEqual(snap.window_requests, 1)
        self.assertEqual(snap.retry_ratio, 1.0)

    def test_services_are_isolated(self) -> None:
        tracker = RetryBudgetTracker(make_policy(error_budget=0.2))
        tracker.record(RetryRecord("b", 0, requests=2, errors=2))
        snap = tracker.record(RetryRecord("a", 0, requests=10, errors=0))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual(tracker.snapshot("b", 0).state, CircuitState.OPEN)

    def test_services_listed_sorted(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        for name in ("zeta", "alpha", "mid"):
            tracker.record(RetryRecord(name, 0, requests=1))
        self.assertEqual(tracker.services(), ("alpha", "mid", "zeta"))
        self.assertEqual([s.service for s in tracker.snapshots(0)], ["alpha", "mid", "zeta"])

    def test_snapshot_unknown_service_is_empty_and_not_stored(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        snap = tracker.snapshot("ghost", 3)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual(snap.window_attempts, 0)
        self.assertEqual(snap.now, 3.0)
        self.assertEqual(tracker.services(), ())

    def test_same_timestamp_observations_accepted(self) -> None:
        tracker = RetryBudgetTracker(make_policy(error_budget=0.5))
        tracker.record(RetryRecord("api", 1, requests=2, errors=0))
        snap = tracker.record(RetryRecord("api", 1, requests=2, errors=2))
        self.assertEqual(snap.window_requests, 4)

    def test_deterministic_for_identical_input(self) -> None:
        records = [
            RetryRecord("api", t, requests=5, retries=t % 3, errors=t % 2)
            for t in range(20)
        ]

        def run() -> list[BudgetSnapshot]:
            tracker = RetryBudgetTracker(make_policy())
            return [tracker.record(r) for r in records]

        self.assertEqual(run(), run())

    def test_snapshot_is_read_only_for_counts(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        tracker.record(RetryRecord("api", 0, requests=3, errors=1))
        first = tracker.snapshot("api", 1)
        second = tracker.snapshot("api", 1)
        self.assertEqual(first, second)
        self.assertEqual(first.window_requests, 3)


class TestTrackerValidation(unittest.TestCase):
    def test_record_rejects_non_record(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        for bad in (None, {"service": "api"}, ("api", 0, 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    tracker.record(bad)  # type: ignore[arg-type]
        self.assertEqual(tracker.services(), ())

    def test_out_of_order_observation_rejected(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        tracker.record(RetryRecord("api", 5, requests=1))
        with self.assertRaises(ValueError):
            tracker.record(RetryRecord("api", 4, requests=1))
        self.assertEqual(tracker.snapshot("api", 5).window_requests, 1)

    def test_out_of_order_is_per_service(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        tracker.record(RetryRecord("api", 5, requests=1))
        tracker.record(RetryRecord("db", 1, requests=1))
        self.assertEqual(tracker.services(), ("api", "db"))

    def test_snapshot_rejects_time_before_clock(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        tracker.record(RetryRecord("api", 5, requests=1))
        with self.assertRaises(ValueError):
            tracker.snapshot("api", 4)

    def test_snapshot_rejects_bad_arguments(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        with self.assertRaises(TypeError):
            tracker.snapshot(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshot("", 0)
        with self.assertRaises(TypeError):
            tracker.snapshot("api", "0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshot("api", float("nan"))
        with self.assertRaises(ValueError):
            tracker.snapshot("api", 10**400)

    def test_snapshots_rejects_bad_now(self) -> None:
        tracker = RetryBudgetTracker(make_policy())
        tracker.record(RetryRecord("api", 0, requests=1))
        with self.assertRaises(TypeError):
            tracker.snapshots(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshots(float("inf"))


if __name__ == "__main__":
    unittest.main()
