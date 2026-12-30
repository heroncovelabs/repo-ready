import unittest

from repo_ready.d30a_retry_budget_157 import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    CircuitSnapshot,
    ErrorBudget,
    RequestRecord,
    RetryBudgetTracker,
)


def budget(**overrides: object) -> ErrorBudget:
    params: dict[str, object] = {
        "service": "api",
        "max_retry_ratio": 0.5,
        "window_seconds": 10.0,
        "min_requests": 4,
        "cooldown_seconds": 5.0,
    }
    params.update(overrides)
    return ErrorBudget(**params)  # type: ignore[arg-type]


def rec(ts: float, is_retry: bool, service: str = "api") -> RequestRecord:
    return RequestRecord(timestamp=ts, service=service, is_retry=is_retry)


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_normalises_numbers_to_float(self) -> None:
        b = ErrorBudget("svc", 1, 2, 3, 0)
        self.assertIsInstance(b.max_retry_ratio, float)
        self.assertIsInstance(b.window_seconds, float)
        self.assertIsInstance(b.cooldown_seconds, float)
        self.assertEqual(b.max_retry_ratio, 1.0)

    def test_default_cooldown_is_zero(self) -> None:
        self.assertEqual(ErrorBudget("svc", 0.5, 1.0, 1).cooldown_seconds, 0.0)

    def test_ratio_boundaries(self) -> None:
        self.assertEqual(budget(max_retry_ratio=1.0).max_retry_ratio, 1.0)
        tiny = 1e-9
        self.assertEqual(budget(max_retry_ratio=tiny).max_retry_ratio, tiny)

    def test_ratio_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=0)

    def test_ratio_above_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=1.01)

    def test_ratio_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=-0.1)

    def test_ratio_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("nan"))

    def test_ratio_inf_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("inf"))

    def test_ratio_huge_int_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=10**400)

    def test_ratio_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=True)

    def test_ratio_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio="0.5")

    def test_ratio_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=None)

    def test_window_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)

    def test_window_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=-1.0)

    def test_window_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=float("nan"))

    def test_window_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(window_seconds=False)

    def test_min_requests_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)

    def test_min_requests_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_requests=2.0)

    def test_min_requests_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_requests=True)

    def test_cooldown_zero_allowed(self) -> None:
        self.assertEqual(budget(cooldown_seconds=0).cooldown_seconds, 0.0)

    def test_cooldown_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-0.5)

    def test_cooldown_inf_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=float("inf"))

    def test_cooldown_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=[1])

    def test_service_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="   ")

    def test_service_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=["api"])


class TestRequestRecordValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = RequestRecord(timestamp=3, service="api", is_retry=True)
        self.assertEqual(r.timestamp, 3.0)
        self.assertIsInstance(r.timestamp, float)

    def test_timestamp_zero_allowed(self) -> None:
        self.assertEqual(rec(0.0, False).timestamp, 0.0)

    def test_timestamp_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rec(-0.001, False)

    def test_timestamp_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rec(float("nan"), False)

    def test_timestamp_huge_int_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rec(10**400, False)

    def test_timestamp_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rec(True, False)  # type: ignore[arg-type]

    def test_timestamp_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RequestRecord(timestamp=[1], service="api", is_retry=False)  # type: ignore[arg-type]

    def test_is_retry_must_be_bool(self) -> None:
        for bad in (1, 0, "yes", None, []):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    RequestRecord(
                        timestamp=1.0, service="api", is_retry=bad  # type: ignore[arg-type]
                    )

    def test_service_must_be_non_empty_str(self) -> None:
        with self.assertRaises(ValueError):
            RequestRecord(timestamp=1.0, service="", is_retry=False)
        with self.assertRaises(TypeError):
            RequestRecord(timestamp=1.0, service=None, is_retry=False)  # type: ignore[arg-type]


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_budgets_allowed(self) -> None:
        tracker = RetryBudgetTracker()
        self.assertEqual(tracker.services(), ())
        self.assertEqual(tracker.snapshots(0.0), ())

    def test_services_sorted(self) -> None:
        tracker = RetryBudgetTracker([budget(service="zeta"), budget(service="alpha")])
        self.assertEqual(tracker.services(), ("alpha", "zeta"))

    def test_duplicate_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget(service="api"), budget(service="api")])

    def test_non_budget_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([{"service": "api"}])  # type: ignore[list-item]

    def test_budgets_not_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(5)  # type: ignore[arg-type]

    def test_string_budgets_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker("api")  # type: ignore[arg-type]


class TestTrackerRecording(unittest.TestCase):
    def test_record_rejects_wrong_type(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(TypeError):
            tracker.record(("api", 1.0, False))  # type: ignore[arg-type]

    def test_record_unknown_service_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(ValueError):
            tracker.record(rec(1.0, False, service="other"))

    def test_out_of_order_timestamp_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(rec(5.0, False))
        with self.assertRaises(ValueError):
            tracker.record(rec(4.9, False))

    def test_equal_timestamp_allowed(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(rec(5.0, False))
        snap = tracker.record(rec(5.0, False))
        self.assertEqual(snap.sample_size, 2)

    def test_out_of_order_is_per_service(self) -> None:
        tracker = RetryBudgetTracker([budget(service="a"), budget(service="b")])
        tracker.record(rec(10.0, False, service="a"))
        snap = tracker.record(rec(1.0, False, service="b"))
        self.assertEqual(snap.service, "b")

    def test_record_returns_snapshot(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        snap = tracker.record(rec(1.0, True))
        self.assertIsInstance(snap, CircuitSnapshot)
        self.assertEqual(snap.state, CLOSED)
        self.assertEqual(snap.sample_size, 1)
        self.assertEqual(snap.retry_count, 1)
        self.assertEqual(snap.retry_ratio, 1.0)
        self.assertIsNone(snap.opened_at)


class TestTrackerSnapshotValidation(unittest.TestCase):
    def test_snapshot_unknown_service_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(ValueError):
            tracker.snapshot("nope", 1.0)

    def test_snapshot_service_wrong_type_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(TypeError):
            tracker.snapshot(["api"], 1.0)  # type: ignore[arg-type]

    def test_snapshot_now_validation(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(ValueError):
            tracker.snapshot("api", -1.0)
        with self.assertRaises(ValueError):
            tracker.snapshot("api", float("nan"))
        with self.assertRaises(TypeError):
            tracker.snapshot("api", "1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshot("api", 10**400)

    def test_snapshot_backwards_time_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.snapshot("api", 10.0)
        with self.assertRaises(ValueError):
            tracker.snapshot("api", 9.0)

    def test_snapshot_before_record_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(rec(10.0, False))
        with self.assertRaises(ValueError):
            tracker.snapshot("api", 9.0)

    def test_empty_tracker_snapshots_all_empty(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        snap = tracker.snapshot("api", 0.0)
        self.assertEqual(
            snap,
            CircuitSnapshot("api", CLOSED, 0, 0, 0.0, None),
        )


class TestSlidingWindow(unittest.TestCase):
    def test_window_drops_old_samples(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=1, window_seconds=10.0)])
        tracker.record(rec(0.0, True))
        snap = tracker.snapshot("api", 10.0)
        # Window is (now - 10, now], so the sample at exactly 0.0 is excluded.
        self.assertEqual(snap.sample_size, 0)
        self.assertEqual(snap.retry_ratio, 0.0)

    def test_sample_inside_window_kept(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=5, max_retry_ratio=1.0, window_seconds=10.0)]
        )
        tracker.record(rec(1.0, True))
        snap = tracker.snapshot("api", 10.5)
        self.assertEqual(snap.sample_size, 1)
        self.assertEqual(snap.retry_count, 1)

    def test_ratio_counts_only_window(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=10, max_retry_ratio=1.0)])
        tracker.record(rec(0.0, True))
        tracker.record(rec(5.0, False))
        tracker.record(rec(6.0, False))
        snap = tracker.snapshot("api", 11.0)
        self.assertEqual(snap.sample_size, 2)
        self.assertEqual(snap.retry_count, 0)
        self.assertEqual(snap.retry_ratio, 0.0)


class TestCircuitTransitions(unittest.TestCase):
    def test_stays_closed_below_min_requests(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=4, max_retry_ratio=0.1)])
        for t in (1.0, 2.0, 3.0):
            snap = tracker.record(rec(t, True))
        self.assertEqual(snap.state, CLOSED)
        self.assertEqual(snap.sample_size, 3)

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=4, max_retry_ratio=0.5)])
        tracker.record(rec(1.0, True))
        tracker.record(rec(2.0, False))
        tracker.record(rec(3.0, True))
        snap = tracker.record(rec(4.0, False))
        self.assertEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.state, CLOSED)

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=4, max_retry_ratio=0.5)])
        tracker.record(rec(1.0, True))
        tracker.record(rec(2.0, True))
        snap = tracker.record(rec(3.0, False))
        self.assertEqual(snap.state, CLOSED)  # below min_requests
        snap = tracker.record(rec(4.0, True))  # 3 of 4 retried = 0.75 > 0.5
        self.assertEqual(snap.state, OPEN)

    def test_opens_on_exceeding_ratio(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=4, max_retry_ratio=0.5)])
        tracker.record(rec(1.0, True))
        tracker.record(rec(2.0, True))
        snap = tracker.record(rec(3.0, False))
        self.assertEqual(snap.state, CLOSED)
        snap = tracker.record(rec(4.0, True))
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.opened_at, 4.0)
        self.assertEqual(snap.sample_size, 4)
        self.assertEqual(snap.retry_count, 3)
        self.assertEqual(snap.retry_ratio, 0.75)

    def test_open_holds_until_cooldown_elapsed(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=1, max_retry_ratio=0.5, cooldown_seconds=5.0)]
        )
        tracker.record(rec(0.0, True))  # opens at 0.0
        self.assertEqual(tracker.snapshot("api", 4.999).state, OPEN)

    def test_open_moves_to_half_open_at_cooldown_boundary(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=1, max_retry_ratio=0.5, cooldown_seconds=5.0)]
        )
        tracker.record(rec(0.0, True))
        self.assertEqual(tracker.snapshot("api", 5.0).state, HALF_OPEN)

    def test_half_open_waits_for_min_probes(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=2, max_retry_ratio=0.5, cooldown_seconds=5.0)]
        )
        tracker.record(rec(0.0, True))
        tracker.record(rec(0.5, True))  # opens at 0.5
        snap = tracker.snapshot("api", 10.0)
        self.assertEqual(snap.state, HALF_OPEN)
        self.assertEqual(snap.sample_size, 0)

    def test_half_open_closes_when_probes_within_budget(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=2, max_retry_ratio=0.5, cooldown_seconds=5.0)]
        )
        tracker.record(rec(0.0, True))
        tracker.record(rec(0.5, True))  # opens at 0.5
        tracker.record(rec(6.0, False))
        snap = tracker.record(rec(7.0, True))  # probes: 1 of 2 retries = 0.5
        self.assertEqual(snap.state, CLOSED)
        self.assertIsNone(snap.opened_at)
        self.assertEqual(snap.sample_size, 0)  # window restarts after recovery

    def test_half_open_reopens_when_probes_exceed_budget(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=2, max_retry_ratio=0.5, cooldown_seconds=5.0)]
        )
        tracker.record(rec(0.0, True))
        tracker.record(rec(0.5, True))  # opens at 0.5
        tracker.record(rec(6.0, True))
        snap = tracker.record(rec(7.0, True))  # 2 of 2 retries
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.opened_at, 7.0)
        self.assertEqual(snap.retry_ratio, 1.0)
        self.assertEqual(snap.sample_size, 2)

    def test_reopened_circuit_cools_down_again(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=2, max_retry_ratio=0.5, cooldown_seconds=5.0)]
        )
        tracker.record(rec(0.0, True))
        tracker.record(rec(0.5, True))
        tracker.record(rec(6.0, True))
        tracker.record(rec(7.0, True))  # reopened at 7.0
        self.assertEqual(tracker.snapshot("api", 11.9).state, OPEN)
        self.assertEqual(tracker.snapshot("api", 12.0).state, HALF_OPEN)

    def test_probes_before_cooldown_do_not_count(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=1, max_retry_ratio=0.5, cooldown_seconds=5.0)]
        )
        tracker.record(rec(0.0, True))  # opens at 0.0
        tracker.record(rec(1.0, False))  # during cooldown: ignored for decision
        tracker.record(rec(2.0, False))
        snap = tracker.snapshot("api", 4.0)
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.sample_size, 1)  # trip snapshot is still the trip window
        self.assertEqual(snap.retry_count, 1)
        snap = tracker.snapshot("api", 5.0)
        self.assertEqual(snap.state, HALF_OPEN)
        self.assertEqual(snap.sample_size, 0)

    def test_zero_cooldown_half_opens_immediately(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=1, max_retry_ratio=0.5, cooldown_seconds=0.0)]
        )
        snap = tracker.record(rec(0.0, True))
        self.assertEqual(snap.state, HALF_OPEN)
        snap = tracker.record(rec(0.0, False))
        self.assertEqual(snap.state, CLOSED)

    def test_min_requests_one_opens_on_first_retry(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=1, max_retry_ratio=0.5)])
        snap = tracker.record(rec(1.0, True))
        self.assertEqual(snap.state, OPEN)

    def test_no_retries_never_opens(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=1, max_retry_ratio=0.01)])
        for t in range(50):
            snap = tracker.record(rec(float(t), False))
        self.assertEqual(snap.state, CLOSED)
        self.assertEqual(snap.retry_ratio, 0.0)

    def test_full_budget_one_never_opens(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=1, max_retry_ratio=1.0)])
        for t in range(10):
            snap = tracker.record(rec(float(t), True))
        self.assertEqual(snap.state, CLOSED)

    def test_old_retries_leave_window_before_next_trip(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(min_requests=2, max_retry_ratio=0.5, window_seconds=10.0)]
        )
        tracker.record(rec(0.0, True))
        snap = tracker.record(rec(1.0, False))
        self.assertEqual(snap.sample_size, 2)
        snap = tracker.snapshot("api", 10.5)  # the retry at 0.0 has expired
        self.assertEqual(snap.sample_size, 1)
        self.assertEqual(snap.retry_count, 0)
        self.assertEqual(snap.state, CLOSED)

    def test_services_are_independent(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(service="a", min_requests=1), budget(service="b", min_requests=1)]
        )
        tracker.record(rec(1.0, True, service="a"))
        snaps = tracker.snapshots(1.0)
        states = {s.service: s.state for s in snaps}
        self.assertEqual(states, {"a": OPEN, "b": CLOSED})


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_transitions(self) -> None:
        events = [rec(float(t), t % 3 == 0) for t in range(40)]

        def run() -> list[CircuitSnapshot]:
            tracker = RetryBudgetTracker(
                [
                    budget(
                        min_requests=3,
                        max_retry_ratio=0.4,
                        window_seconds=6.0,
                        cooldown_seconds=3.0,
                    )
                ]
            )
            return [tracker.record(e) for e in events]

        self.assertEqual(run(), run())

    def test_snapshots_sorted_by_service(self) -> None:
        tracker = RetryBudgetTracker(
            [budget(service="c"), budget(service="a"), budget(service="b")]
        )
        names = [s.service for s in tracker.snapshots(0.0)]
        self.assertEqual(names, ["a", "b", "c"])

    def test_snapshots_now_validated(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(TypeError):
            tracker.snapshots("0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshots(float("inf"))


if __name__ == "__main__":
    unittest.main()
