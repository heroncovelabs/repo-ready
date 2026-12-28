import dataclasses
import unittest

from repo_ready.d28b_sla_window_056 import (
    BreachWindow,
    RollingPoint,
    StatusEvent,
    breach_windows,
    compute_uptime,
    downtime_budget_s,
    downtime_seconds,
    rolling_uptime,
)

# up [0, 60), down [60, 90), up [90, ...)
EVENTS = [
    {"timestamp": 0, "status": "up"},
    {"timestamp": 60, "status": "down"},
    {"timestamp": 90, "status": "up"},
]


class TestStatusEvent(unittest.TestCase):
    def test_valid_event(self):
        event = StatusEvent(5, "down")
        self.assertEqual(event.timestamp, 5)
        self.assertEqual(event.status, "down")

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            StatusEvent(5, "up").status = "down"

    def test_bad_status(self):
        with self.assertRaises(ValueError):
            StatusEvent(0, "maybe")

    def test_bad_timestamp_type(self):
        with self.assertRaises(TypeError):
            StatusEvent("0", "up")
        with self.assertRaises(TypeError):
            StatusEvent(True, "up")

    def test_non_finite_timestamp(self):
        with self.assertRaises(ValueError):
            StatusEvent(float("inf"), "up")
        with self.assertRaises(ValueError):
            StatusEvent(float("nan"), "up")


class TestComputeUptime(unittest.TestCase):
    def test_full_window(self):
        self.assertAlmostEqual(compute_uptime(EVENTS, 0, 120), 75.0)

    def test_clipped_window(self):
        self.assertAlmostEqual(compute_uptime(EVENTS, 50, 100), 40.0)

    def test_all_up(self):
        self.assertAlmostEqual(compute_uptime(EVENTS, 0, 60), 100.0)

    def test_all_down(self):
        self.assertAlmostEqual(compute_uptime(EVENTS, 60, 90), 0.0)

    def test_time_before_first_event_is_excluded(self):
        self.assertAlmostEqual(compute_uptime(EVENTS, -60, 60), 100.0)

    def test_status_event_objects_accepted(self):
        events = [StatusEvent(0, "up"), StatusEvent(50, "down")]
        self.assertAlmostEqual(compute_uptime(events, 0, 100), 50.0)

    def test_order_independent(self):
        self.assertAlmostEqual(
            compute_uptime(list(reversed(EVENTS)), 0, 120),
            compute_uptime(EVENTS, 0, 120),
        )

    def test_same_status_duplicates_are_harmless(self):
        events = EVENTS + [{"timestamp": 90, "status": "up"}]
        self.assertAlmostEqual(compute_uptime(events, 0, 120), 75.0)

    def test_no_coverage_raises(self):
        with self.assertRaises(ValueError):
            compute_uptime([], 0, 10)
        with self.assertRaises(ValueError):
            compute_uptime([{"timestamp": 100, "status": "up"}], 0, 50)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            compute_uptime(EVENTS, 10, 10)
        with self.assertRaises(ValueError):
            compute_uptime(EVENTS, 10, 5)
        with self.assertRaises(ValueError):
            compute_uptime(EVENTS, 0, float("nan"))
        with self.assertRaises(TypeError):
            compute_uptime(EVENTS, None, 10)


class TestMalformedEvents(unittest.TestCase):
    def test_events_must_be_sequence(self):
        with self.assertRaises(TypeError):
            compute_uptime("up", 0, 10)
        with self.assertRaises(TypeError):
            compute_uptime(None, 0, 10)

    def test_element_must_be_event_or_mapping(self):
        with self.assertRaises(TypeError):
            compute_uptime([("0", "up")], 0, 10)

    def test_missing_key(self):
        with self.assertRaises(ValueError):
            compute_uptime([{"timestamp": 0}], 0, 10)
        with self.assertRaises(ValueError):
            compute_uptime([{"status": "up"}], 0, 10)

    def test_bad_status_in_mapping(self):
        with self.assertRaises(ValueError):
            compute_uptime([{"timestamp": 0, "status": "unknown"}], 0, 10)

    def test_bad_timestamp_in_mapping(self):
        with self.assertRaises(TypeError):
            compute_uptime([{"timestamp": "0", "status": "up"}], 0, 10)
        with self.assertRaises(ValueError):
            compute_uptime([{"timestamp": float("inf"), "status": "up"}], 0, 10)

    def test_conflicting_statuses_at_same_timestamp(self):
        events = [
            {"timestamp": 0, "status": "up"},
            {"timestamp": 0, "status": "down"},
        ]
        with self.assertRaises(ValueError):
            compute_uptime(events, 0, 10)


class TestDowntime(unittest.TestCase):
    def test_budget_for_99_9_over_1000_seconds(self):
        self.assertAlmostEqual(downtime_budget_s(99.9, 1000), 1.0)

    def test_budget_boundaries(self):
        self.assertAlmostEqual(downtime_budget_s(100, 1000), 0.0)
        self.assertAlmostEqual(downtime_budget_s(0, 1000), 1000.0)

    def test_budget_invalid_slo(self):
        with self.assertRaises(ValueError):
            downtime_budget_s(100.1, 1000)
        with self.assertRaises(ValueError):
            downtime_budget_s(-1, 1000)
        with self.assertRaises(ValueError):
            downtime_budget_s(float("nan"), 1000)
        with self.assertRaises(TypeError):
            downtime_budget_s(True, 1000)

    def test_budget_invalid_period(self):
        with self.assertRaises(ValueError):
            downtime_budget_s(99, 0)
        with self.assertRaises(ValueError):
            downtime_budget_s(99, -5)
        with self.assertRaises(TypeError):
            downtime_budget_s(99, "1000")

    def test_downtime_seconds(self):
        self.assertAlmostEqual(downtime_seconds(EVENTS, 0, 120), 30.0)
        self.assertAlmostEqual(downtime_seconds(EVENTS, 0, 50), 0.0)
        self.assertAlmostEqual(downtime_seconds(EVENTS, 70, 80), 10.0)

    def test_downtime_seconds_no_coverage(self):
        self.assertAlmostEqual(downtime_seconds([], 0, 10), 0.0)


class TestRollingUptime(unittest.TestCase):
    def test_sliding_windows(self):
        points = rolling_uptime(EVENTS, 0, 120, 60, 30)
        self.assertEqual(len(points), 3)
        expected = [(0, 60, 100.0), (30, 90, 50.0), (60, 120, 50.0)]
        for point, (start, end, pct) in zip(points, expected):
            self.assertIsInstance(point, RollingPoint)
            self.assertEqual(point.window_start, start)
            self.assertEqual(point.window_end, end)
            self.assertAlmostEqual(point.uptime_pct, pct)

    def test_window_equal_to_period(self):
        points = rolling_uptime(EVENTS, 0, 120, 120, 10)
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0].uptime_pct, 75.0)

    def test_windows_without_coverage_are_skipped(self):
        events = [{"timestamp": 100, "status": "up"}]
        points = rolling_uptime(events, 0, 200, 50, 50)
        self.assertEqual([(p.window_start, p.window_end) for p in points],
                         [(100, 150), (150, 200)])

    def test_empty_events(self):
        self.assertEqual(rolling_uptime([], 0, 100, 10, 10), ())

    def test_float_step_reaches_end(self):
        points = rolling_uptime([{"timestamp": 0, "status": "up"}], 0, 1, 0.1, 0.1)
        self.assertEqual(len(points), 10)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            rolling_uptime(EVENTS, 0, 120, 0, 10)
        with self.assertRaises(ValueError):
            rolling_uptime(EVENTS, 0, 120, 10, 0)
        with self.assertRaises(ValueError):
            rolling_uptime(EVENTS, 0, 120, 121, 10)
        with self.assertRaises(ValueError):
            rolling_uptime(EVENTS, 10, 5, 1, 1)
        with self.assertRaises(TypeError):
            rolling_uptime(EVENTS, 0, 120, True, 10)
        with self.assertRaises(ValueError):
            rolling_uptime(EVENTS, 0, 120, 10, float("inf"))


class TestBreachWindows(unittest.TestCase):
    def test_outage_longer_than_budget_is_breach(self):
        events = [
            {"timestamp": 0, "status": "up"},
            {"timestamp": 10, "status": "down"},
            {"timestamp": 20, "status": "up"},
            {"timestamp": 30, "status": "down"},
            {"timestamp": 30.5, "status": "up"},
        ]
        # budget for 99% over 100s is 1.0s
        result = breach_windows(events, 0, 100, 99)
        self.assertEqual(result, (BreachWindow(10, 20, 10),))

    def test_consecutive_down_events_merge(self):
        events = [
            {"timestamp": 0, "status": "up"},
            {"timestamp": 10, "status": "down"},
            {"timestamp": 15, "status": "down"},
            {"timestamp": 20, "status": "up"},
        ]
        self.assertEqual(breach_windows(events, 0, 100, 99), (BreachWindow(10, 20, 10),))

    def test_exactly_budget_is_not_breach(self):
        events = [
            {"timestamp": 0, "status": "up"},
            {"timestamp": 10, "status": "down"},
            {"timestamp": 20, "status": "up"},
        ]
        # 90% over 100s -> budget 10s; run is exactly 10s
        self.assertEqual(breach_windows(events, 0, 100, 90), ())

    def test_slo_100_flags_any_downtime(self):
        events = [
            {"timestamp": 0, "status": "up"},
            {"timestamp": 10, "status": "down"},
            {"timestamp": 10.5, "status": "up"},
        ]
        self.assertEqual(breach_windows(events, 0, 100, 100),
                         (BreachWindow(10, 10.5, 0.5),))

    def test_runs_clipped_to_window(self):
        events = [
            {"timestamp": 0, "status": "down"},
            {"timestamp": 50, "status": "up"},
        ]
        self.assertEqual(breach_windows(events, 20, 100, 99),
                         (BreachWindow(20, 50, 30),))

    def test_empty_events(self):
        self.assertEqual(breach_windows([], 0, 100, 99), ())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            breach_windows(EVENTS, 10, 10, 99)
        with self.assertRaises(ValueError):
            breach_windows(EVENTS, 0, 100, 101)
        with self.assertRaises(TypeError):
            breach_windows(None, 0, 100, 99)


if __name__ == "__main__":
    unittest.main()
