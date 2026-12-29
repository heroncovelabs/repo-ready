import dataclasses
import unittest

from repo_ready.d29a_retry_budget_247 import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    STATES,
    ErrorBudget,
    RetryBudgetTracker,
    RetryEvent,
    Snapshot,
)


def budget(**overrides) -> ErrorBudget:
    values = dict(
        service="api",
        max_retry_ratio=0.5,
        window_seconds=10.0,
        min_requests=4,
        cooldown_seconds=5.0,
    )
    values.update(overrides)
    return ErrorBudget(**values)


def event(ts, is_retry=False, service="api") -> RetryEvent:
    return RetryEvent(service=service, timestamp=ts, is_retry=is_retry)


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_stores_floats(self) -> None:
        b = budget(max_retry_ratio=1, window_seconds=3, cooldown_seconds=0)
        self.assertEqual(b.max_retry_ratio, 1.0)
        self.assertIsInstance(b.window_seconds, float)
        self.assertIsInstance(b.cooldown_seconds, float)

    def test_service_must_be_nonempty_str(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=None)
        with self.assertRaises(TypeError):
            budget(service=["api"])
        with self.assertRaises(ValueError):
            budget(service="")
        with self.assertRaises(ValueError):
            budget(service="   ")

    def test_ratio_bounds(self) -> None:
        budget(max_retry_ratio=0)
        budget(max_retry_ratio=1.0)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=-0.01)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=1.01)

    def test_ratio_rejects_bool_nan_inf_and_huge_int(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=True)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("nan"))
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("inf"))
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=10**400)
        with self.assertRaises(TypeError):
            budget(max_retry_ratio="0.5")

    def test_window_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)
        with self.assertRaises(ValueError):
            budget(window_seconds=-1.0)
        with self.assertRaises(TypeError):
            budget(window_seconds=False)
        with self.assertRaises(ValueError):
            budget(window_seconds=float("inf"))

    def test_min_requests_must_be_int_at_least_one(self) -> None:
        budget(min_requests=1)
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        with self.assertRaises(TypeError):
            budget(min_requests=2.0)
        with self.assertRaises(TypeError):
            budget(min_requests=True)

    def test_cooldown_must_be_nonnegative(self) -> None:
        budget(cooldown_seconds=0)
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-0.5)
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=[1])

    def test_budget_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            budget().min_requests = 9  # type: ignore[misc]


class TestRetryEventValidation(unittest.TestCase):
    def test_valid_event(self) -> None:
        e = RetryEvent(service="api", timestamp=3, is_retry=True)
        self.assertEqual(e.timestamp, 3.0)
        self.assertIsInstance(e.timestamp, float)

    def test_rejects_bad_service(self) -> None:
        with self.assertRaises(TypeError):
            RetryEvent(service=b"api", timestamp=1, is_retry=False)
        with self.assertRaises(ValueError):
            RetryEvent(service="", timestamp=1, is_retry=False)

    def test_rejects_bad_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            RetryEvent(service="api", timestamp=-1, is_retry=False)
        with self.assertRaises(ValueError):
            RetryEvent(service="api", timestamp=float("nan"), is_retry=False)
        with self.assertRaises(ValueError):
            RetryEvent(service="api", timestamp=10**400, is_retry=False)
        with self.assertRaises(TypeError):
            RetryEvent(service="api", timestamp="1", is_retry=False)
        with self.assertRaises(TypeError):
            RetryEvent(service="api", timestamp=True, is_retry=False)

    def test_is_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryEvent(service="api", timestamp=1, is_retry=1)
        with self.assertRaises(TypeError):
            RetryEvent(service="api", timestamp=1, is_retry=None)


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_tracker_has_no_snapshots(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.snapshots(0), ())

    def test_accepts_generator(self) -> None:
        tracker = RetryBudgetTracker(budget(service=s) for s in ("b", "a"))
        self.assertEqual([s.service for s in tracker.snapshots(0)], ["a", "b"])

    def test_rejects_str_and_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker("api")
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)

    def test_rejects_non_budget_items(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([budget(), {"service": "x"}])

    def test_rejects_duplicate_services(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget(), budget(min_requests=2)])


class TestTrackerRecording(unittest.TestCase):
    def test_no_retries_stays_closed(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        for ts in range(10):
            snap = tracker.record(event(ts))
        self.assertEqual(snap.state, CLOSED)
        self.assertEqual(snap.retry_ratio, 0.0)
        self.assertEqual(snap.requests, 10)  # window of 10s, ts 0..9 => all kept
        self.assertEqual(snap.retries, 0)

    def test_ratio_below_limit_stays_closed(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        for ts, retry in [(0, False), (1, True), (2, False), (3, False)]:
            snap = tracker.record(event(ts, retry))
        self.assertEqual(snap.state, CLOSED)
        self.assertEqual(snap.retry_ratio, 0.25)

    def test_ratio_exactly_at_limit_does_not_open(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        for ts, retry in [(0, False), (1, True), (2, False), (3, True)]:
            snap = tracker.record(event(ts, retry))
        self.assertEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.state, CLOSED)

    def test_opens_when_ratio_exceeds_limit(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(event(0, False))
        tracker.record(event(1, True))
        tracker.record(event(2, False))
        snap = tracker.record(event(3, True))
        self.assertEqual(snap.retry_ratio, 0.5)
        snap = tracker.record(event(4, True))
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.opened_at, 4.0)

    def test_min_requests_gates_opening(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=5)])
        for ts in range(4):
            snap = tracker.record(event(ts, True))
        self.assertEqual(snap.state, CLOSED)
        self.assertEqual(snap.retry_ratio, 1.0)
        snap = tracker.record(event(4, True))
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.opened_at, 4.0)

    def test_zero_ratio_budget_opens_on_first_retry_past_min(self) -> None:
        tracker = RetryBudgetTracker([budget(max_retry_ratio=0.0, min_requests=1)])
        self.assertEqual(tracker.record(event(0)).state, CLOSED)
        self.assertEqual(tracker.record(event(1, True)).state, OPEN)

    def test_window_slides_old_retries_out(self) -> None:
        tracker = RetryBudgetTracker([budget(window_seconds=10.0, min_requests=1)])
        tracker.record(event(0, True))  # ratio 1.0 -> would open
        self.assertEqual(tracker.snapshot("api", 0).state, OPEN)
        # Entry at ts=0 falls out at now=10 (cutoff is now - window, inclusive).
        snap = tracker.record(event(10, False))
        self.assertEqual(snap.requests, 1)
        self.assertEqual(snap.retries, 0)
        self.assertEqual(snap.retry_ratio, 0.0)

    def test_window_retry_count_tracks_eviction(self) -> None:
        tracker = RetryBudgetTracker([budget(window_seconds=5.0, min_requests=100)])
        tracker.record(event(0, True))
        tracker.record(event(1, True))
        tracker.record(event(4, False))
        snap = tracker.record(event(6, False))  # cutoff 1 drops ts 0 and 1
        self.assertEqual((snap.requests, snap.retries), (2, 0))

    def test_remaining_budget(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=100)])
        tracker.record(event(0, False))
        tracker.record(event(1, False))
        snap = tracker.record(event(2, True))
        # 0.5 * 3 requests - 1 retry = 0.5
        self.assertAlmostEqual(snap.remaining_budget, 0.5)

    def test_empty_window_has_no_ratio(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        snap = tracker.snapshot("api", 0)
        self.assertIsNone(snap.retry_ratio)
        self.assertEqual(snap.requests, 0)
        self.assertEqual(snap.remaining_budget, 0.0)

    def test_services_are_independent(self) -> None:
        tracker = RetryBudgetTracker([budget(service="a", min_requests=1),
                                      budget(service="b", min_requests=1)])
        tracker.record(event(0, True, service="a"))
        snap_b = tracker.record(event(0, False, service="b"))
        self.assertEqual(snap_b.state, CLOSED)
        self.assertEqual(tracker.snapshot("a", 0).state, OPEN)

    def test_unknown_service_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(ValueError):
            tracker.record(event(0, service="nope"))
        with self.assertRaises(ValueError):
            tracker.snapshot("nope", 0)

    def test_record_rejects_non_event(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(TypeError):
            tracker.record(("api", 0, False))  # type: ignore[arg-type]

    def test_out_of_order_timestamp_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(event(5))
        with self.assertRaises(ValueError):
            tracker.record(event(4))

    def test_same_timestamp_is_allowed(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(event(5))
        self.assertEqual(tracker.record(event(5, True)).requests, 2)

    def test_snapshot_time_cannot_go_backwards(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(event(5))
        with self.assertRaises(ValueError):
            tracker.snapshot("api", 4)
        with self.assertRaises(TypeError):
            tracker.snapshot("api", "5")
        with self.assertRaises(ValueError):
            tracker.snapshot("api", -1)

    def test_int_timestamps_are_accepted(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        self.assertEqual(tracker.record(event(0)).opened_at, None)


class TestCircuitTransitions(unittest.TestCase):
    def _open_tracker(self, cooldown_seconds: float = 5.0) -> RetryBudgetTracker:
        tracker = RetryBudgetTracker(
            [budget(min_requests=1, cooldown_seconds=cooldown_seconds)]
        )
        tracker.record(event(0, True))  # opens at t=0
        return tracker

    def test_open_then_half_open_after_cooldown(self) -> None:
        tracker = self._open_tracker()
        self.assertEqual(tracker.snapshot("api", 4.9).state, OPEN)
        self.assertEqual(tracker.snapshot("api", 5.0).state, HALF_OPEN)

    def test_probe_success_closes_and_clears_window(self) -> None:
        tracker = self._open_tracker()
        snap = tracker.record(event(6, False))
        self.assertEqual(snap.state, CLOSED)
        self.assertIsNone(snap.opened_at)
        self.assertEqual(snap.requests, 1)
        self.assertEqual(snap.retries, 0)

    def test_probe_retry_reopens_at_probe_time(self) -> None:
        tracker = self._open_tracker()
        snap = tracker.record(event(7, True))
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.opened_at, 7.0)
        self.assertEqual(tracker.snapshot("api", 11.9).state, OPEN)
        self.assertEqual(tracker.snapshot("api", 12.0).state, HALF_OPEN)

    def test_events_during_open_do_not_change_state(self) -> None:
        tracker = self._open_tracker()
        snap = tracker.record(event(1, False))
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.opened_at, 0.0)

    def test_zero_cooldown_is_immediately_half_open(self) -> None:
        tracker = self._open_tracker(cooldown_seconds=0.0)
        self.assertEqual(tracker.snapshot("api", 0).state, HALF_OPEN)
        self.assertEqual(tracker.record(event(0, False)).state, CLOSED)

    def test_snapshot_is_pure_view_for_half_open(self) -> None:
        tracker = self._open_tracker()
        self.assertEqual(tracker.snapshot("api", 6).state, HALF_OPEN)
        # Stored state is still open until a probe is recorded.
        self.assertEqual(tracker.snapshot("api", 6).opened_at, 0.0)
        self.assertEqual(tracker.record(event(6, True)).opened_at, 6.0)

    def test_closed_circuit_can_reopen_after_recovery(self) -> None:
        tracker = self._open_tracker()
        tracker.record(event(6, False))  # close
        tracker.record(event(7, True))
        snap = tracker.record(event(8, True))  # window: 0-probe, 7, 8
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.opened_at, 8.0)


class TestSnapshotsOrdering(unittest.TestCase):
    def test_sorted_by_service_name(self) -> None:
        tracker = RetryBudgetTracker([budget(service=s) for s in ("zeta", "alpha", "mid")])
        self.assertEqual(
            [s.service for s in tracker.snapshots(0)], ["alpha", "mid", "zeta"]
        )

    def test_snapshots_are_deterministic(self) -> None:
        def run():
            tracker = RetryBudgetTracker([budget(service="b", min_requests=1),
                                          budget(service="a", min_requests=1)])
            tracker.record(event(0, True, service="b"))
            tracker.record(event(1, False, service="a"))
            return tracker.snapshots(2)

        self.assertEqual(run(), run())

    def test_snapshot_type_and_states_constant(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        self.assertIsInstance(tracker.snapshot("api", 0), Snapshot)
        self.assertEqual(STATES, (CLOSED, OPEN, HALF_OPEN))


if __name__ == "__main__":
    unittest.main()
