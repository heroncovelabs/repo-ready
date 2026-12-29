import unittest

from repo_ready.d29a_retry_budget_077 import (
    AttemptRecord,
    CircuitState,
    ErrorBudget,
    RetryBudgetTracker,
    WindowSnapshot,
)


def budget(
    service: str = "api",
    ratio: float = 0.5,
    window: float = 10.0,
    min_requests: int = 1,
    cooldown: float = 5.0,
) -> ErrorBudget:
    return ErrorBudget(
        service=service,
        max_retry_ratio=ratio,
        window_seconds=window,
        min_requests=min_requests,
        cooldown_seconds=cooldown,
    )


def attempt(ts: float, is_retry: bool = False, service: str = "api") -> AttemptRecord:
    return AttemptRecord(service=service, timestamp=ts, is_retry=is_retry)


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_normalises_numbers_to_float(self) -> None:
        b = ErrorBudget(service="api", max_retry_ratio=1, window_seconds=3, cooldown_seconds=0)
        self.assertIsInstance(b.max_retry_ratio, float)
        self.assertIsInstance(b.window_seconds, float)
        self.assertIsInstance(b.cooldown_seconds, float)
        self.assertEqual(b.min_requests, 1)

    def test_rejects_non_string_service(self) -> None:
        with self.assertRaises(TypeError):
            ErrorBudget(service=None, max_retry_ratio=0.5, window_seconds=1.0)  # type: ignore[arg-type]

    def test_rejects_empty_service(self) -> None:
        for service in ("", "   "):
            with self.subTest(service=service):
                with self.assertRaises(ValueError):
                    ErrorBudget(service=service, max_retry_ratio=0.5, window_seconds=1.0)

    def test_rejects_ratio_outside_unit_interval(self) -> None:
        for ratio in (0, 0.0, -0.1, 1.5):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    ErrorBudget(service="api", max_retry_ratio=ratio, window_seconds=1.0)

    def test_rejects_non_numeric_ratio(self) -> None:
        for ratio in (True, "0.5", None, [0.5]):
            with self.subTest(ratio=ratio):
                with self.assertRaises(TypeError):
                    ErrorBudget(service="api", max_retry_ratio=ratio, window_seconds=1.0)  # type: ignore[arg-type]

    def test_rejects_non_positive_window(self) -> None:
        for window in (0, 0.0, -1):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    ErrorBudget(service="api", max_retry_ratio=0.5, window_seconds=window)

    def test_rejects_non_finite_window(self) -> None:
        for window in (float("inf"), float("nan")):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    ErrorBudget(service="api", max_retry_ratio=0.5, window_seconds=window)

    def test_rejects_huge_int_window_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ErrorBudget(service="api", max_retry_ratio=0.5, window_seconds=10**400)

    def test_rejects_bool_and_float_min_requests(self) -> None:
        for min_requests in (True, 1.0, "1", None):
            with self.subTest(min_requests=min_requests):
                with self.assertRaises(TypeError):
                    ErrorBudget(
                        service="api",
                        max_retry_ratio=0.5,
                        window_seconds=1.0,
                        min_requests=min_requests,  # type: ignore[arg-type]
                    )

    def test_rejects_min_requests_below_one(self) -> None:
        for min_requests in (0, -3):
            with self.subTest(min_requests=min_requests):
                with self.assertRaises(ValueError):
                    budget(min_requests=min_requests)

    def test_rejects_negative_or_non_finite_cooldown(self) -> None:
        for cooldown in (-1, float("nan"), float("-inf")):
            with self.subTest(cooldown=cooldown):
                with self.assertRaises(ValueError):
                    budget(cooldown=cooldown)

    def test_zero_cooldown_is_allowed(self) -> None:
        self.assertEqual(budget(cooldown=0).cooldown_seconds, 0.0)


class TestAttemptRecordValidation(unittest.TestCase):
    def test_valid_record_normalises_timestamp(self) -> None:
        rec = AttemptRecord(service="api", timestamp=3, is_retry=True)
        self.assertEqual(rec.timestamp, 3.0)
        self.assertIsInstance(rec.timestamp, float)

    def test_rejects_non_string_service(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service=["api"], timestamp=1.0, is_retry=False)  # type: ignore[arg-type]

    def test_rejects_empty_service(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord(service="", timestamp=1.0, is_retry=False)

    def test_rejects_non_numeric_timestamp(self) -> None:
        for ts in (True, "1.0", None, (1.0,)):
            with self.subTest(ts=ts):
                with self.assertRaises(TypeError):
                    AttemptRecord(service="api", timestamp=ts, is_retry=False)  # type: ignore[arg-type]

    def test_rejects_negative_or_non_finite_timestamp(self) -> None:
        for ts in (-0.5, float("inf"), float("nan")):
            with self.subTest(ts=ts):
                with self.assertRaises(ValueError):
                    AttemptRecord(service="api", timestamp=ts, is_retry=False)

    def test_rejects_huge_int_timestamp_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord(service="api", timestamp=10**400, is_retry=False)

    def test_rejects_non_bool_is_retry(self) -> None:
        for flag in (0, 1, "yes", None):
            with self.subTest(flag=flag):
                with self.assertRaises(TypeError):
                    AttemptRecord(service="api", timestamp=1.0, is_retry=flag)  # type: ignore[arg-type]


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_budget_set_is_allowed(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.snapshots(0.0), ())

    def test_rejects_non_iterable_budgets(self) -> None:
        for value in (None, 5, "api"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RetryBudgetTracker(value)  # type: ignore[arg-type]

    def test_rejects_non_budget_entries(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([budget(), ["api"]])  # type: ignore[list-item]

    def test_rejects_duplicate_service(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("api"), budget("api", ratio=0.1)])


class TestTrackerRecording(unittest.TestCase):
    def test_record_rejects_wrong_type(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        for value in (None, ("api", 1.0, False), {"service": "api"}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    tracker.record(value)  # type: ignore[arg-type]

    def test_record_unknown_service_raises_value_error(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.record(attempt(1.0, service="other"))

    def test_snapshot_unknown_service_raises_value_error(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.snapshot("other", 1.0)

    def test_snapshot_rejects_bad_service_and_now(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(TypeError):
            tracker.snapshot(None, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            tracker.snapshot("api", "1.0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshot("api", float("nan"))

    def test_snapshots_rejects_bad_now(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(TypeError):
            tracker.snapshots(None)  # type: ignore[arg-type]

    def test_timestamps_must_not_go_backwards_per_service(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        tracker.record(attempt(5.0))
        with self.assertRaises(ValueError):
            tracker.record(attempt(4.0))
        with self.assertRaises(ValueError):
            tracker.snapshot("api", 4.0)

    def test_equal_timestamps_are_allowed(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=1.0)])
        tracker.record(attempt(5.0))
        snap = tracker.record(attempt(5.0))
        self.assertEqual(snap.attempts, 2)

    def test_ordering_is_independent_across_services(self) -> None:
        tracker = RetryBudgetTracker([budget("api"), budget("db")])
        tracker.record(attempt(10.0, service="api"))
        snap = tracker.record(attempt(1.0, service="db"))
        self.assertEqual(snap.service, "db")
        self.assertEqual(snap.attempts, 1)


class TestRetryRatio(unittest.TestCase):
    def test_empty_window_has_no_ratio(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        snap = tracker.snapshot("api", 0.0)
        self.assertEqual(snap.attempts, 0)
        self.assertEqual(snap.retries, 0)
        self.assertIsNone(snap.retry_ratio)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertIsNone(snap.opened_at)

    def test_ratio_counts_retries_over_attempts(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=1.0)])
        tracker.record(attempt(1.0))
        tracker.record(attempt(2.0, is_retry=True))
        snap = tracker.record(attempt(3.0, is_retry=True))
        self.assertEqual(snap.attempts, 3)
        self.assertEqual(snap.retries, 2)
        self.assertAlmostEqual(snap.retry_ratio, 2 / 3)

    def test_window_slides_and_drops_old_entries(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=1.0, window=10.0)])
        tracker.record(attempt(0.0, is_retry=True))
        tracker.record(attempt(5.0))
        snap = tracker.snapshot("api", 10.0)
        # Window is (0, 10]: the retry at t=0 falls outside it.
        self.assertEqual(snap.attempts, 1)
        self.assertEqual(snap.retries, 0)
        self.assertEqual(snap.retry_ratio, 0.0)

    def test_entry_exactly_on_window_edge_is_expired(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=1.0, window=10.0)])
        tracker.record(attempt(1.0))
        self.assertEqual(tracker.snapshot("api", 10.999).attempts, 1)
        self.assertEqual(tracker.snapshot("api", 11.0).attempts, 0)

    def test_retry_count_stays_consistent_after_expiry(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=1.0, window=5.0)])
        tracker.record(attempt(0.0, is_retry=True))
        tracker.record(attempt(1.0, is_retry=True))
        snap = tracker.record(attempt(5.5))
        self.assertEqual(snap.retries, 1)
        self.assertEqual(snap.attempts, 2)
        snap = tracker.snapshot("api", 6.5)
        self.assertEqual(snap.retries, 0)
        self.assertEqual(snap.attempts, 1)


class TestCircuitTransitions(unittest.TestCase):
    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5)])
        tracker.record(attempt(1.0))
        snap = tracker.record(attempt(2.0, is_retry=True))
        self.assertEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.state, CircuitState.CLOSED)

    def test_ratio_above_budget_opens_circuit(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5)])
        tracker.record(attempt(1.0))
        tracker.record(attempt(2.0, is_retry=True))
        snap = tracker.record(attempt(3.0, is_retry=True))
        self.assertEqual(snap.retry_ratio, 2 / 3)
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 3.0)

    def test_min_requests_gates_tripping(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, min_requests=3)])
        self.assertEqual(tracker.record(attempt(1.0, is_retry=True)).state, CircuitState.CLOSED)
        self.assertEqual(tracker.record(attempt(2.0, is_retry=True)).state, CircuitState.CLOSED)
        self.assertEqual(tracker.record(attempt(3.0, is_retry=True)).state, CircuitState.OPEN)

    def test_open_circuit_half_opens_after_cooldown(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, window=100.0, cooldown=5.0)])
        tracker.record(attempt(0.0, is_retry=True))
        self.assertEqual(tracker.snapshot("api", 4.9).state, CircuitState.OPEN)
        self.assertEqual(tracker.snapshot("api", 5.0).state, CircuitState.HALF_OPEN)

    def test_zero_cooldown_half_opens_immediately(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, window=100.0, cooldown=0.0)])
        tracker.record(attempt(0.0, is_retry=True))
        self.assertEqual(tracker.snapshot("api", 0.0).state, CircuitState.HALF_OPEN)

    def test_non_retry_probe_closes_and_clears_window(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, window=100.0, cooldown=1.0)])
        tracker.record(attempt(0.0, is_retry=True))
        snap = tracker.record(attempt(2.0))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertIsNone(snap.opened_at)
        self.assertEqual(snap.attempts, 0)
        self.assertEqual(snap.retries, 0)

    def test_retry_probe_reopens_circuit(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, window=100.0, cooldown=1.0)])
        tracker.record(attempt(0.0, is_retry=True))
        snap = tracker.record(attempt(2.0, is_retry=True))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 2.0)
        self.assertEqual(tracker.snapshot("api", 2.5).state, CircuitState.OPEN)
        self.assertEqual(tracker.snapshot("api", 3.0).state, CircuitState.HALF_OPEN)

    def test_closed_circuit_can_reopen_after_recovery(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, window=100.0, cooldown=0.0)])
        tracker.record(attempt(0.0, is_retry=True))
        tracker.record(attempt(1.0))  # probe closes the circuit
        self.assertEqual(tracker.snapshot("api", 1.0).state, CircuitState.CLOSED)
        snap = tracker.record(attempt(2.0, is_retry=True))
        self.assertEqual(snap.state, CircuitState.OPEN)

    def test_opened_circuit_ignores_ratio_until_probe(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, window=100.0, cooldown=50.0)])
        tracker.record(attempt(0.0, is_retry=True))
        snap = tracker.record(attempt(1.0))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 0.0)

    def test_expiry_lowers_ratio_but_open_state_persists_until_cooldown(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, window=10.0, cooldown=20.0)])
        tracker.record(attempt(0.0, is_retry=True))
        snap = tracker.snapshot("api", 15.0)
        self.assertEqual(snap.attempts, 0)
        self.assertEqual(snap.state, CircuitState.OPEN)

    def test_services_transition_independently(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5), budget("db", ratio=0.5)])
        tracker.record(attempt(1.0, is_retry=True, service="api"))
        tracker.record(attempt(1.0, service="db"))
        snaps = {s.service: s for s in tracker.snapshots(1.0)}
        self.assertEqual(snaps["api"].state, CircuitState.OPEN)
        self.assertEqual(snaps["db"].state, CircuitState.CLOSED)


class TestSnapshots(unittest.TestCase):
    def test_snapshot_is_frozen_dataclass(self) -> None:
        snap = RetryBudgetTracker([budget("api")]).snapshot("api", 0.0)
        self.assertIsInstance(snap, WindowSnapshot)
        with self.assertRaises(AttributeError):
            snap.attempts = 9  # type: ignore[misc]

    def test_snapshots_sorted_by_service_name(self) -> None:
        tracker = RetryBudgetTracker([budget("zeta"), budget("alpha"), budget("mid")])
        names = [s.service for s in tracker.snapshots(0.0)]
        self.assertEqual(names, ["alpha", "mid", "zeta"])

    def test_snapshots_is_deterministic_across_insertion_orders(self) -> None:
        events = [attempt(1.0, True, "b"), attempt(2.0, False, "a"), attempt(3.0, True, "a")]
        first = RetryBudgetTracker([budget("a"), budget("b")])
        second = RetryBudgetTracker([budget("b"), budget("a")])
        for ev in events:
            first.record(ev)
            second.record(ev)
        self.assertEqual(first.snapshots(4.0), second.snapshots(4.0))

    def test_snapshot_reports_opened_at_while_open(self) -> None:
        tracker = RetryBudgetTracker([budget("api", ratio=0.5, window=100.0, cooldown=50.0)])
        tracker.record(attempt(7.0, is_retry=True))
        snap = tracker.snapshot("api", 8.0)
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 7.0)
        self.assertEqual(snap.service, "api")

    def test_identical_input_gives_identical_state(self) -> None:
        def run() -> tuple[WindowSnapshot, ...]:
            tracker = RetryBudgetTracker([budget("api", ratio=0.4, window=8.0, cooldown=2.0)])
            for ts, flag in [(0.0, False), (1.0, True), (2.0, True), (3.0, False), (6.0, True)]:
                tracker.record(attempt(ts, flag))
            return tracker.snapshots(7.0)

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
