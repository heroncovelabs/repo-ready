import unittest

from repo_ready.d29a_retry_budget_097 import (
    MAX_TIMESTAMP,
    Attempt,
    CircuitState,
    RetryBudgetTracker,
    ServiceBudget,
    WindowStats,
    window_stats,
)


def budget(service: str = "api", **overrides: object) -> ServiceBudget:
    params: dict = {
        "service": service,
        "max_retry_ratio": 0.5,
        "window_seconds": 10,
        "min_requests": 2,
        "cooldown_seconds": 5,
    }
    params.update(overrides)
    return ServiceBudget(**params)


def att(service: str, ts: object, retry: bool = False) -> Attempt:
    return Attempt(service=service, timestamp=ts, is_retry=retry)


class TestServiceBudgetValidation(unittest.TestCase):
    def test_happy_path_normalises_numbers_to_float(self) -> None:
        b = ServiceBudget("svc", 1, 10, 3, 0)
        self.assertEqual(b.max_retry_ratio, 1.0)
        self.assertIsInstance(b.max_retry_ratio, float)
        self.assertIsInstance(b.window_seconds, float)
        self.assertIsInstance(b.cooldown_seconds, float)
        self.assertEqual(b.min_requests, 3)

    def test_default_min_requests_and_cooldown(self) -> None:
        b = ServiceBudget("svc", 0.2, 1.5)
        self.assertEqual(b.min_requests, 1)
        self.assertEqual(b.cooldown_seconds, 0.0)

    def test_rejects_empty_or_blank_service(self) -> None:
        for name in ("", "   "):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    budget(name)

    def test_rejects_non_string_service(self) -> None:
        for name in (None, 3, b"api", ["api"]):
            with self.subTest(name=name):
                with self.assertRaises(TypeError):
                    budget(name)

    def test_rejects_ratio_outside_zero_one(self) -> None:
        for ratio in (0, -0.1, 1.01, 2):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    budget(max_retry_ratio=ratio)

    def test_rejects_bool_and_string_ratio(self) -> None:
        for ratio in (True, False, "0.5", None):
            with self.subTest(ratio=ratio):
                with self.assertRaises(TypeError):
                    budget(max_retry_ratio=ratio)

    def test_rejects_non_finite_numbers(self) -> None:
        for field in ("max_retry_ratio", "window_seconds", "cooldown_seconds"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        budget(**{field: value})

    def test_huge_integers_are_value_errors_not_overflow(self) -> None:
        huge = 10**400
        for field in ("max_retry_ratio", "window_seconds", "cooldown_seconds"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    budget(**{field: huge})

    def test_rejects_non_positive_window(self) -> None:
        for window in (0, -1, 0.0):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    budget(window_seconds=window)

    def test_rejects_negative_cooldown(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-0.001)

    def test_rejects_bad_min_requests(self) -> None:
        for value in (0, -3):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget(min_requests=value)
        for value in (True, 1.0, "2", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    budget(min_requests=value)

    def test_rejects_non_number_window(self) -> None:
        with self.assertRaises(TypeError):
            budget(window_seconds="10")
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=[1])


class TestAttemptValidation(unittest.TestCase):
    def test_happy_path(self) -> None:
        a = att("api", 3, True)
        self.assertEqual((a.service, a.timestamp, a.is_retry), ("api", 3, True))

    def test_rejects_bad_service(self) -> None:
        with self.assertRaises(ValueError):
            att("", 1)
        with self.assertRaises(TypeError):
            att(["api"], 1)

    def test_rejects_bad_timestamp(self) -> None:
        for ts in (-1, float("nan"), float("inf"), True, "1", None, MAX_TIMESTAMP * 2):
            with self.subTest(ts=ts):
                with self.assertRaises((TypeError, ValueError)):
                    att("api", ts)

    def test_huge_integer_timestamp_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            att("api", 10**400)

    def test_is_retry_must_be_bool(self) -> None:
        for value in (1, 0, None, "yes"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    att("api", 1, value)

    def test_zero_timestamp_is_valid(self) -> None:
        self.assertEqual(att("api", 0).timestamp, 0)


class TestWindowStats(unittest.TestCase):
    def test_ratio_of_empty_window_is_zero(self) -> None:
        self.assertEqual(WindowStats(total=0, retries=0).ratio, 0.0)

    def test_empty_iterable(self) -> None:
        self.assertEqual(window_stats([], now=10, window_seconds=5), WindowStats(0, 0))

    def test_counts_only_half_open_window(self) -> None:
        attempts = [
            att("api", 0, True),   # exactly now - window: excluded
            att("api", 1, False),  # inside
            att("api", 5, True),
            att("api", 10, False),  # == now: included
        ]
        stats = window_stats(attempts, now=10, window_seconds=10)
        self.assertEqual(stats, WindowStats(total=3, retries=1))
        self.assertAlmostEqual(stats.ratio, 1 / 3)

    def test_order_does_not_matter(self) -> None:
        a = [att("api", 1, True), att("api", 2, False), att("api", 3, True)]
        self.assertEqual(
            window_stats(a, now=3, window_seconds=10),
            window_stats(list(reversed(a)), now=3, window_seconds=10),
        )

    def test_rejects_non_attempt_record(self) -> None:
        with self.assertRaises(TypeError):
            window_stats([att("api", 1), ("api", 2, False)], now=3, window_seconds=5)

    def test_rejects_non_attempt_even_outside_window(self) -> None:
        with self.assertRaises(TypeError):
            window_stats([att("api", 0), None], now=100, window_seconds=5)

    def test_rejects_mixed_services(self) -> None:
        with self.assertRaises(ValueError):
            window_stats([att("a", 1), att("b", 2)], now=3, window_seconds=5)

    def test_rejects_future_attempt(self) -> None:
        with self.assertRaises(ValueError):
            window_stats([att("api", 9)], now=5, window_seconds=5)

    def test_rejects_bad_now_and_window(self) -> None:
        with self.assertRaises(TypeError):
            window_stats([], now="5", window_seconds=5)
        with self.assertRaises(ValueError):
            window_stats([], now=5, window_seconds=0)
        with self.assertRaises(ValueError):
            window_stats([], now=-1, window_seconds=5)
        with self.assertRaises(TypeError):
            window_stats([], now=5, window_seconds=True)

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            window_stats(None, now=5, window_seconds=5)  # type: ignore[arg-type]

    def test_string_is_not_a_valid_attempt_sequence(self) -> None:
        with self.assertRaises(TypeError):
            window_stats("abc", now=5, window_seconds=5)


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_budgets_gives_empty_snapshots(self) -> None:
        self.assertEqual(RetryBudgetTracker([]).snapshots(0), [])

    def test_rejects_non_iterable_budgets(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]

    def test_rejects_non_budget_entries(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([budget(), {"service": "x"}])  # type: ignore[list-item]

    def test_rejects_duplicate_service(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("a"), budget("a")])


class TestTrackerTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker([budget("api")])

    def test_stays_closed_below_min_requests(self) -> None:
        snap = self.tracker.record(att("api", 1, True))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual((snap.total, snap.retries), (1, 1))
        self.assertEqual(snap.ratio, 1.0)

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        self.tracker.record(att("api", 1, True))
        snap = self.tracker.record(att("api", 2, False))
        self.assertEqual(snap.ratio, 0.5)
        self.assertEqual(snap.state, CircuitState.CLOSED)

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        self.tracker.record(att("api", 1, False))
        snap = self.tracker.record(att("api", 2, True))
        self.assertEqual(snap.ratio, 0.5)
        snap = self.tracker.record(att("api", 3, True))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 3)
        self.assertFalse(self.tracker.allow_retry("api", 3))

    def test_open_to_half_open_after_cooldown(self) -> None:
        self.tracker.record(att("api", 1, True))
        self.tracker.record(att("api", 2, True))
        self.assertEqual(self.tracker.snapshot("api", 6).state, CircuitState.OPEN)
        self.assertEqual(self.tracker.snapshot("api", 7).state, CircuitState.HALF_OPEN)
        self.assertTrue(self.tracker.allow_retry("api", 7))

    def test_half_open_probe_first_try_closes_and_resets_window(self) -> None:
        for ts in (1, 2):
            self.tracker.record(att("api", ts, True))
        snap = self.tracker.record(att("api", 7, False))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertIsNone(snap.opened_at)
        self.assertEqual((snap.total, snap.retries), (1, 0))

    def test_half_open_probe_retry_reopens_at_probe_time(self) -> None:
        for ts in (1, 2):
            self.tracker.record(att("api", ts, True))
        snap = self.tracker.record(att("api", 7, True))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 7)
        self.assertEqual(self.tracker.snapshot("api", 11).state, CircuitState.OPEN)
        self.assertEqual(self.tracker.snapshot("api", 12).state, CircuitState.HALF_OPEN)

    def test_old_attempts_slide_out_of_window(self) -> None:
        self.tracker.record(att("api", 0, True))
        self.tracker.record(att("api", 1, False))
        snap = self.tracker.snapshot("api", 10)
        self.assertEqual((snap.total, snap.retries), (1, 0))
        self.assertEqual(snap.ratio, 0.0)

    def test_window_slide_keeps_retries_from_tripping_late(self) -> None:
        self.tracker.record(att("api", 0, True))
        snap = self.tracker.record(att("api", 20, False))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual((snap.total, snap.retries), (1, 0))

    def test_retries_during_open_keep_circuit_open(self) -> None:
        self.tracker.record(att("api", 1, True))
        self.tracker.record(att("api", 2, True))
        snap = self.tracker.record(att("api", 3, True))
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 2)

    def test_zero_cooldown_goes_half_open_immediately(self) -> None:
        tracker = RetryBudgetTracker([budget("api", cooldown_seconds=0)])
        tracker.record(att("api", 1, True))
        tracker.record(att("api", 2, True))
        self.assertEqual(tracker.snapshot("api", 2).state, CircuitState.HALF_OPEN)

    def test_min_requests_gate_blocks_trip(self) -> None:
        tracker = RetryBudgetTracker([budget("api", min_requests=3)])
        tracker.record(att("api", 1, True))
        snap = tracker.record(att("api", 2, True))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        snap = tracker.record(att("api", 3, True))
        self.assertEqual(snap.state, CircuitState.OPEN)

    def test_services_are_independent(self) -> None:
        tracker = RetryBudgetTracker([budget("a"), budget("b")])
        tracker.record(att("a", 1, True))
        tracker.record(att("a", 2, True))
        self.assertEqual(tracker.snapshot("b", 2).state, CircuitState.CLOSED)
        self.assertEqual(tracker.snapshot("a", 2).state, CircuitState.OPEN)

    def test_snapshot_does_not_record(self) -> None:
        self.tracker.record(att("api", 1, True))
        before = self.tracker.snapshot("api", 2)
        after = self.tracker.snapshot("api", 2)
        self.assertEqual(before, after)
        self.assertEqual(before.total, 1)


class TestTrackerOrderingAndValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker([budget("api")])

    def test_rejects_out_of_order_timestamp(self) -> None:
        self.tracker.record(att("api", 5))
        with self.assertRaises(ValueError):
            self.tracker.record(att("api", 4))

    def test_equal_timestamps_are_allowed(self) -> None:
        self.tracker.record(att("api", 5))
        self.assertEqual(self.tracker.record(att("api", 5, True)).total, 2)

    def test_snapshot_before_last_seen_is_rejected(self) -> None:
        self.tracker.record(att("api", 5))
        with self.assertRaises(ValueError):
            self.tracker.snapshot("api", 4)

    def test_unknown_service_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record(att("other", 1))
        with self.assertRaises(ValueError):
            self.tracker.snapshot("other", 1)
        with self.assertRaises(ValueError):
            self.tracker.allow_retry("other", 1)

    def test_bad_service_name_types(self) -> None:
        with self.assertRaises(TypeError):
            self.tracker.snapshot(None, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.tracker.snapshot("", 1)

    def test_record_requires_attempt(self) -> None:
        with self.assertRaises(TypeError):
            self.tracker.record(("api", 1, True))  # type: ignore[arg-type]

    def test_bad_now_rejected(self) -> None:
        for now in (-1, float("nan"), True, "1", 10**400):
            with self.subTest(now=now):
                with self.assertRaises((TypeError, ValueError)):
                    self.tracker.snapshot("api", now)
                with self.assertRaises((TypeError, ValueError)):
                    self.tracker.snapshots(now)

    def test_snapshots_sorted_by_service_name(self) -> None:
        tracker = RetryBudgetTracker([budget("zeta"), budget("alpha"), budget("mid")])
        names = [s.service for s in tracker.snapshots(0)]
        self.assertEqual(names, ["alpha", "mid", "zeta"])
        self.assertTrue(all(s.state is CircuitState.CLOSED for s in tracker.snapshots(0)))

    def test_deterministic_across_runs(self) -> None:
        def run() -> list:
            t = RetryBudgetTracker([budget("a"), budget("b")])
            events = [att("a", 1, True), att("b", 1, False), att("a", 2, True), att("b", 3, True)]
            return [t.record(e) for e in events] + t.snapshots(20)

        self.assertEqual(run(), run())

    def test_budget_ratio_normalised_in_snapshot_comparison(self) -> None:
        tracker = RetryBudgetTracker([ServiceBudget("svc", 1, 10, 1, 0)])
        snap = tracker.record(att("svc", 1, True))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual(snap.ratio, 1.0)


class TestEmptyAndBoundary(unittest.TestCase):
    def test_record_at_timestamp_zero(self) -> None:
        tracker = RetryBudgetTracker([budget("api", min_requests=1, max_retry_ratio=1)])
        snap = tracker.record(att("api", 0, True))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual(snap.ratio, 1.0)

    def test_max_ratio_one_never_trips(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=1, min_requests=1)])
        for ts in range(5):
            snap = tracker.record(att("api", ts, True))
        self.assertEqual(snap.state, CircuitState.CLOSED)

    def test_snapshot_of_untouched_service_is_empty(self) -> None:
        snap = RetryBudgetTracker([budget("api")]).snapshot("api", 100)
        self.assertEqual((snap.total, snap.retries, snap.ratio), (0, 0, 0.0))
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertIsNone(snap.opened_at)

    def test_huge_valid_timestamp_at_limit(self) -> None:
        limit = int(MAX_TIMESTAMP)
        tracker = RetryBudgetTracker([budget("api")])
        snap = tracker.record(att("api", limit, False))
        self.assertEqual(snap.total, 1)


if __name__ == "__main__":
    unittest.main()
