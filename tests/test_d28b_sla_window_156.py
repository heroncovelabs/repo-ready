import math
import unittest

from repo_ready.d28b_sla_window_156 import (
    Interval,
    RollingWindow,
    SlaWindowError,
    StatusEvent,
    breach_windows,
    compute_sla,
    downtime_budget,
    outages,
    rolling_uptime,
)

EVENTS = (
    StatusEvent(10, False),
    StatusEvent(20, True),
    StatusEvent(50, False),
    StatusEvent(55, True),
)


class DowntimeBudgetTests(unittest.TestCase):
    def test_budget_for_target(self):
        self.assertAlmostEqual(downtime_budget(86400, 99.9), 86.4)

    def test_boundary_targets(self):
        self.assertEqual(downtime_budget(100, 100), 0.0)
        self.assertEqual(downtime_budget(100, 0), 100.0)

    def test_invalid_inputs(self):
        for window_s in (0, -1, math.nan, math.inf, True, "10"):
            with self.subTest(window_s=window_s):
                with self.assertRaises(SlaWindowError):
                    downtime_budget(window_s, 99.0)
        for target in (-0.1, 100.1, math.nan, None, False):
            with self.subTest(target=target):
                with self.assertRaises(SlaWindowError):
                    downtime_budget(100, target)


class OutagesTests(unittest.TestCase):
    def test_merged_and_ordered_regardless_of_input_order(self):
        shuffled = (EVENTS[3], EVENTS[0], EVENTS[2], EVENTS[1])
        expected = (Interval(10, 20), Interval(50, 55))
        self.assertEqual(outages(EVENTS, 0, 100), expected)
        self.assertEqual(outages(shuffled, 0, 100), expected)

    def test_repeated_down_events_are_merged(self):
        events = [StatusEvent(10, False), StatusEvent(15, False), StatusEvent(30, True)]
        self.assertEqual(outages(events, 0, 100), (Interval(10, 30),))

    def test_clipped_to_window(self):
        self.assertEqual(outages(EVENTS, 15, 52), (Interval(15, 20), Interval(50, 52)))

    def test_open_ended_outage_runs_to_window_end(self):
        self.assertEqual(outages([StatusEvent(90, False)], 0, 100), (Interval(90, 100),))

    def test_initial_down_state(self):
        events = [StatusEvent(5, True)]
        self.assertEqual(outages(events, 0, 10, initial_up=False), (Interval(0, 5),))

    def test_empty_events(self):
        self.assertEqual(outages([], 0, 10), ())
        self.assertEqual(outages([], 0, 10, initial_up=False), (Interval(0, 10),))

    def test_identical_duplicate_events_accepted(self):
        events = [StatusEvent(10, False), StatusEvent(10, False), StatusEvent(20, True)]
        self.assertEqual(outages(events, 0, 100), (Interval(10, 20),))

    def test_interval_duration(self):
        self.assertEqual(Interval(2.5, 4.0).duration_s, 1.5)


class ComputeSlaTests(unittest.TestCase):
    def test_happy_path(self):
        report = compute_sla(EVENTS, 0, 100, 90.0)
        self.assertEqual(report.downtime_s, 15)
        self.assertEqual(report.uptime_s, 85)
        self.assertAlmostEqual(report.uptime_pct, 85.0)
        self.assertAlmostEqual(report.budget_s, 10.0)
        self.assertAlmostEqual(report.budget_remaining_s, -5.0)
        self.assertTrue(report.breached)
        self.assertEqual(report.outages, (Interval(10, 20), Interval(50, 55)))

    def test_within_budget(self):
        report = compute_sla(EVENTS, 0, 100, 80.0)
        self.assertFalse(report.breached)
        self.assertAlmostEqual(report.budget_remaining_s, 5.0)

    def test_exactly_at_target_is_not_breached(self):
        report = compute_sla(EVENTS, 0, 100, 85.0)
        self.assertFalse(report.breached)
        self.assertAlmostEqual(report.budget_remaining_s, 0.0)

    def test_event_before_window_sets_initial_state(self):
        events = [StatusEvent(-10, False), StatusEvent(5, True)]
        report = compute_sla(events, 0, 10, 99.0)
        self.assertEqual(report.downtime_s, 5)
        self.assertEqual(report.outages, (Interval(0, 5),))

    def test_events_after_window_ignored(self):
        events = [StatusEvent(10, False), StatusEvent(20, True)]
        report = compute_sla(events, 0, 10, 99.0)
        self.assertEqual(report.downtime_s, 0)
        self.assertEqual(report.uptime_pct, 100.0)

    def test_event_at_window_end_ignored(self):
        report = compute_sla([StatusEvent(10, False)], 0, 10, 100.0)
        self.assertEqual(report.outages, ())
        self.assertFalse(report.breached)

    def test_fully_down_window(self):
        report = compute_sla([], 0, 10, 0.0, initial_up=False)
        self.assertEqual(report.uptime_pct, 0.0)
        self.assertFalse(report.breached)

    def test_empty_events_full_uptime(self):
        report = compute_sla(iter(()), 0, 60, 99.99)
        self.assertEqual(report.uptime_pct, 100.0)
        self.assertEqual(report.outages, ())
        self.assertFalse(report.breached)

    def test_float_timestamps(self):
        events = [StatusEvent(0.5, False), StatusEvent(1.0, True)]
        report = compute_sla(events, 0.0, 2.0, 50.0)
        self.assertAlmostEqual(report.uptime_pct, 75.0)

    def test_invalid_span(self):
        for start, end in ((10, 10), (10, 5), (math.nan, 5), (0, math.inf), ("0", 5)):
            with self.subTest(start=start, end=end):
                with self.assertRaises(SlaWindowError):
                    compute_sla([], start, end, 99.0)

    def test_invalid_events(self):
        cases = (
            None,
            "events",
            [("10", False)],
            [StatusEvent(math.nan, False)],
            [StatusEvent(True, False)],
            [StatusEvent(1, "down")],
            [StatusEvent(1, 0)],
        )
        for events in cases:
            with self.subTest(events=events):
                with self.assertRaises(SlaWindowError):
                    compute_sla(events, 0, 10, 99.0)

    def test_conflicting_duplicate_timestamps_rejected(self):
        events = [StatusEvent(5, False), StatusEvent(5, True)]
        with self.assertRaises(SlaWindowError):
            compute_sla(events, 0, 10, 99.0)

    def test_invalid_initial_up(self):
        with self.assertRaises(SlaWindowError):
            compute_sla([], 0, 10, 99.0, initial_up=1)

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(SlaWindowError, ValueError))


class RollingUptimeTests(unittest.TestCase):
    def test_windows(self):
        windows = rolling_uptime(EVENTS, 0, 60, window_s=30, step_s=15, target_pct=80.0)
        self.assertEqual(
            windows,
            (
                RollingWindow(0, 30, 10, 100.0 * 20 / 30, True),
                RollingWindow(15, 45, 5, 100.0 * 25 / 30, False),
                RollingWindow(30, 60, 5, 100.0 * 25 / 30, False),
            ),
        )

    def test_partial_trailing_window_dropped(self):
        windows = rolling_uptime([], 0, 50, window_s=20, step_s=20, target_pct=99.0)
        self.assertEqual([(w.start, w.end) for w in windows], [(0, 20), (20, 40)])

    def test_single_window_covering_span(self):
        windows = rolling_uptime([], 0, 10, window_s=10, step_s=1, target_pct=99.0)
        self.assertEqual(windows, (RollingWindow(0, 10, 0, 100.0, False),))

    def test_deterministic_for_shuffled_input(self):
        kwargs = dict(window_s=20, step_s=10, target_pct=90.0)
        self.assertEqual(
            rolling_uptime(EVENTS, 0, 100, **kwargs),
            rolling_uptime(tuple(reversed(EVENTS)), 0, 100, **kwargs),
        )

    def test_invalid_parameters(self):
        cases = (
            dict(window_s=0, step_s=1, target_pct=99.0),
            dict(window_s=10, step_s=0, target_pct=99.0),
            dict(window_s=10, step_s=-1, target_pct=99.0),
            dict(window_s=11, step_s=1, target_pct=99.0),
            dict(window_s=5, step_s=math.inf, target_pct=99.0),
            dict(window_s=5, step_s=1, target_pct=101.0),
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(SlaWindowError):
                    rolling_uptime([], 0, 10, **kwargs)


class BreachWindowsTests(unittest.TestCase):
    def test_only_breached_windows(self):
        windows = breach_windows(EVENTS, 0, 60, window_s=30, step_s=15, target_pct=80.0)
        self.assertEqual([(w.start, w.end) for w in windows], [(0, 30)])
        self.assertTrue(all(w.breached for w in windows))

    def test_no_breaches(self):
        self.assertEqual(
            breach_windows([], 0, 60, window_s=30, step_s=15, target_pct=100.0), ()
        )

    def test_invalid_input_propagates(self):
        with self.assertRaises(SlaWindowError):
            breach_windows([], 0, 60, window_s=30, step_s=15, target_pct=-1)


if __name__ == "__main__":
    unittest.main()
