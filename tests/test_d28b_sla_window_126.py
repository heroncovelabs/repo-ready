import dataclasses
import unittest

from repo_ready.d28b_sla_window_126 import (
    Outage,
    SlaReport,
    SlaWindowError,
    StatusEvent,
    breach_windows,
    compute_sla,
    rolling_uptime,
)


def down(ts: int) -> StatusEvent:
    return StatusEvent(ts, False)


def up(ts: int) -> StatusEvent:
    return StatusEvent(ts, True)


class TestComputeSla(unittest.TestCase):
    def test_no_events_is_fully_up(self) -> None:
        report = compute_sla([], 0, 1000, 99.0)
        self.assertEqual(
            report,
            SlaReport(0, 1000, 99.0, 0, 100.0, 10.0, 10.0, False, ()),
        )
        self.assertEqual(report.duration_s, 1000)

    def test_no_events_initially_down(self) -> None:
        report = compute_sla([], 0, 100, 90, initial_up=False)
        self.assertEqual(report.downtime_s, 100)
        self.assertEqual(report.uptime_percent, 0.0)
        self.assertEqual(report.outages, (Outage(0, 100),))
        self.assertTrue(report.breached)

    def test_single_outage_inside_window(self) -> None:
        report = compute_sla([down(100), up(130)], 0, 1000, 99.0)
        self.assertEqual(report.outages, (Outage(100, 130),))
        self.assertEqual(report.outages[0].duration_s, 30)
        self.assertEqual(report.downtime_s, 30)
        self.assertAlmostEqual(report.uptime_percent, 97.0)
        self.assertAlmostEqual(report.budget_s, 10.0)
        self.assertAlmostEqual(report.budget_remaining_s, -20.0)
        self.assertTrue(report.breached)

    def test_outages_clipped_to_window(self) -> None:
        events = [down(-50), up(20), down(80), up(500)]
        report = compute_sla(events, 0, 100, 50)
        self.assertEqual(report.outages, (Outage(0, 20), Outage(80, 100)))
        self.assertEqual(report.downtime_s, 40)
        self.assertFalse(report.breached)

    def test_event_at_window_start_applies(self) -> None:
        report = compute_sla([down(0), up(10)], 0, 100, 0)
        self.assertEqual(report.outages, (Outage(0, 10),))

    def test_event_at_window_end_is_excluded(self) -> None:
        report = compute_sla([down(100)], 0, 100, 100)
        self.assertEqual(report.outages, ())
        self.assertFalse(report.breached)

    def test_events_after_window_ignored(self) -> None:
        report = compute_sla([down(200), up(300)], 0, 100, 99.9)
        self.assertEqual(report.downtime_s, 0)

    def test_repeated_states_do_not_split_outages(self) -> None:
        events = [down(10), down(20), up(30), up(40)]
        report = compute_sla(events, 0, 100, 0)
        self.assertEqual(report.outages, (Outage(10, 30),))

    def test_unsorted_events_are_ordered(self) -> None:
        ordered = compute_sla([down(10), up(20), down(50), up(60)], 0, 100, 95)
        shuffled = compute_sla([up(60), down(10), up(20), down(50)], 0, 100, 95)
        self.assertEqual(ordered, shuffled)
        self.assertEqual(shuffled.outages, (Outage(10, 20), Outage(50, 60)))

    def test_accepts_generator(self) -> None:
        report = compute_sla((e for e in [down(0), up(5)]), 0, 10, 50)
        self.assertEqual(report.downtime_s, 5)

    def test_downtime_equal_to_budget_is_not_breach(self) -> None:
        report = compute_sla([down(0), up(10)], 0, 1000, 99)
        self.assertEqual(report.budget_remaining_s, 0.0)
        self.assertFalse(report.breached)

    def test_target_boundaries(self) -> None:
        events = [down(0), up(1)]
        self.assertTrue(compute_sla(events, 0, 10, 100).breached)
        self.assertEqual(compute_sla(events, 0, 10, 100).budget_s, 0.0)
        self.assertFalse(compute_sla(events, 0, 10, 0).breached)
        self.assertEqual(compute_sla(events, 0, 10, 0).budget_s, 10.0)

    def test_report_is_frozen(self) -> None:
        report = compute_sla([], 0, 1, 99)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.breached = True  # type: ignore[misc]


class TestRollingUptime(unittest.TestCase):
    events = [down(30), up(50)]

    def test_windows_in_order(self) -> None:
        reports = rolling_uptime(self.events, 0, 100, 40, 20, 90)
        self.assertEqual(
            [(r.window_start, r.window_end, r.downtime_s) for r in reports],
            [(0, 40, 10), (20, 60, 20), (40, 80, 10), (60, 100, 0)],
        )
        self.assertEqual([r.uptime_percent for r in reports], [75.0, 50.0, 75.0, 100.0])

    def test_partial_trailing_window_skipped(self) -> None:
        reports = rolling_uptime(self.events, 0, 95, 40, 20, 90)
        self.assertEqual([r.window_start for r in reports], [0, 20, 40])

    def test_range_exactly_one_window(self) -> None:
        reports = rolling_uptime(self.events, 0, 40, 40, 7, 90)
        self.assertEqual(len(reports), 1)

    def test_range_shorter_than_window_is_empty(self) -> None:
        self.assertEqual(rolling_uptime(self.events, 0, 39, 40, 10, 90), ())
        self.assertEqual(rolling_uptime([], 5, 5, 1, 1, 90), ())

    def test_deterministic(self) -> None:
        first = rolling_uptime(self.events, 0, 100, 40, 20, 90)
        second = rolling_uptime(list(reversed(self.events)), 0, 100, 40, 20, 90)
        self.assertEqual(first, second)


class TestBreachWindows(unittest.TestCase):
    def test_only_breached_windows(self) -> None:
        reports = breach_windows([down(30), up(50)], 0, 100, 40, 20, 70)
        self.assertEqual([(r.window_start, r.window_end) for r in reports], [(20, 60)])
        self.assertTrue(all(r.breached for r in reports))

    def test_no_breaches(self) -> None:
        self.assertEqual(breach_windows([], 0, 100, 10, 10, 99.99), ())

    def test_initially_down_breaches_everything(self) -> None:
        reports = breach_windows([], 0, 30, 10, 10, 50, initial_up=False)
        self.assertEqual([r.window_start for r in reports], [0, 10, 20])


class TestErrors(unittest.TestCase):
    def assert_error(self, message: str, func, *args, **kwargs) -> None:
        with self.assertRaises(SlaWindowError) as ctx:
            func(*args, **kwargs)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_event_fields(self) -> None:
        self.assert_error("timestamp must be an integer", StatusEvent, 1.5, True)
        self.assert_error("timestamp must be an integer", StatusEvent, True, True)
        self.assert_error("timestamp must be an integer", StatusEvent, "1", True)
        self.assert_error("up must be a bool", StatusEvent, 1, 1)
        self.assert_error("up must be a bool", StatusEvent, 1, None)

    def test_invalid_events_container(self) -> None:
        self.assert_error("events must be an iterable of StatusEvent", compute_sla, None, 0, 1, 99)
        self.assert_error("events must be an iterable of StatusEvent", compute_sla, "up", 0, 1, 99)
        self.assert_error(
            "events must contain only StatusEvent instances", compute_sla, [(0, True)], 0, 1, 99
        )

    def test_duplicate_timestamps(self) -> None:
        self.assert_error(
            "duplicate event timestamp 5", compute_sla, [up(5), down(5)], 0, 10, 99
        )

    def test_invalid_window(self) -> None:
        self.assert_error(
            "window_end must be greater than window_start", compute_sla, [], 10, 10, 99
        )
        self.assert_error(
            "window_end must be greater than window_start", compute_sla, [], 10, 5, 99
        )
        self.assert_error("window_start must be an integer", compute_sla, [], 0.0, 5, 99)
        self.assert_error("window_end must be an integer", compute_sla, [], 0, None, 99)

    def test_invalid_target(self) -> None:
        for bad in (-0.1, 100.1, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                self.assert_error(
                    "target_percent must be between 0 and 100", compute_sla, [], 0, 1, bad
                )
        for bad in (True, "99", None):
            with self.subTest(bad=bad):
                self.assert_error("target_percent must be a number", compute_sla, [], 0, 1, bad)

    def test_invalid_initial_up(self) -> None:
        self.assert_error("initial_up must be a bool", compute_sla, [], 0, 1, 99, initial_up=1)
        self.assert_error(
            "initial_up must be a bool", rolling_uptime, [], 0, 1, 1, 1, 99, initial_up="no"
        )

    def test_invalid_rolling_parameters(self) -> None:
        self.assert_error(
            "range_end must not be before range_start", rolling_uptime, [], 10, 5, 1, 1, 99
        )
        self.assert_error("window_s must be positive", rolling_uptime, [], 0, 10, 0, 1, 99)
        self.assert_error("step_s must be positive", rolling_uptime, [], 0, 10, 5, -1, 99)
        self.assert_error("window_s must be an integer", rolling_uptime, [], 0, 10, 2.5, 1, 99)
        self.assert_error("step_s must be an integer", breach_windows, [], 0, 10, 5, None, 99)
        self.assert_error("range_start must be an integer", breach_windows, [], "0", 10, 5, 1, 99)


if __name__ == "__main__":
    unittest.main()
