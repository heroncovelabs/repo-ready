import unittest

from repo_ready.d28b_sla_window_116 import (
    RollingPoint,
    StatusEvent,
    Window,
    breach_windows,
    downtime_budget,
    downtime_windows,
    evaluate_sla,
    rolling_uptime,
    uptime_percentage,
)


def down(t: int) -> StatusEvent:
    return StatusEvent(t, False)


def up(t: int) -> StatusEvent:
    return StatusEvent(t, True)


class TestDataclasses(unittest.TestCase):
    def test_window_duration(self) -> None:
        self.assertEqual(Window(10, 25).duration, 15)
        self.assertEqual(Window(5, 5).duration, 0)

    def test_window_rejects_reversed_bounds(self) -> None:
        with self.assertRaises(ValueError):
            Window(10, 9)

    def test_window_rejects_non_int(self) -> None:
        with self.assertRaises(TypeError):
            Window(1.0, 2)  # type: ignore[arg-type]

    def test_event_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            StatusEvent("1", True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            StatusEvent(True, True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            StatusEvent(1, 1)  # type: ignore[arg-type]

    def test_event_is_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            up(1).up = False  # type: ignore[misc]


class TestDowntimeWindows(unittest.TestCase):
    def test_empty_events_initially_up(self) -> None:
        self.assertEqual(downtime_windows([], 0, 100), ())

    def test_empty_events_initially_down(self) -> None:
        self.assertEqual(downtime_windows([], 0, 100, initial_up=False), (Window(0, 100),))

    def test_single_outage(self) -> None:
        self.assertEqual(downtime_windows([down(10), up(30)], 0, 100), (Window(10, 30),))

    def test_outage_open_until_end(self) -> None:
        self.assertEqual(downtime_windows([down(90)], 0, 100), (Window(90, 100),))

    def test_order_independent(self) -> None:
        events = [up(30), down(60), down(10), up(70)]
        expected = (Window(10, 30), Window(60, 70))
        self.assertEqual(downtime_windows(events, 0, 100), expected)
        self.assertEqual(downtime_windows(list(reversed(events)), 0, 100), expected)

    def test_redundant_events_are_merged(self) -> None:
        events = [down(10), down(20), up(30), up(40)]
        self.assertEqual(downtime_windows(events, 0, 100), (Window(10, 30),))

    def test_identical_duplicates_allowed(self) -> None:
        self.assertEqual(downtime_windows([down(10), down(10), up(20)], 0, 50), (Window(10, 20),))

    def test_conflicting_duplicates_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_windows([down(10), up(10)], 0, 50)

    def test_events_before_start_set_state(self) -> None:
        self.assertEqual(downtime_windows([down(-50), up(20)], 0, 100), (Window(0, 20),))
        self.assertEqual(downtime_windows([down(-50), up(-10)], 0, 100), ())

    def test_events_at_and_after_end_ignored(self) -> None:
        self.assertEqual(downtime_windows([down(100), up(150)], 0, 100), ())
        self.assertEqual(downtime_windows([down(80), up(150)], 0, 100), (Window(80, 100),))

    def test_event_at_start_boundary(self) -> None:
        self.assertEqual(downtime_windows([down(0), up(5)], 0, 10), (Window(0, 5),))
        self.assertEqual(downtime_windows([up(0)], 0, 10, initial_up=False), ())

    def test_accepts_generator(self) -> None:
        events = (e for e in [down(1), up(2)])
        self.assertEqual(downtime_windows(events, 0, 10), (Window(1, 2),))

    def test_invalid_period(self) -> None:
        with self.assertRaises(ValueError):
            downtime_windows([], 10, 10)
        with self.assertRaises(ValueError):
            downtime_windows([], 10, 5)
        with self.assertRaises(TypeError):
            downtime_windows([], 0.0, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            downtime_windows([], 0, None)  # type: ignore[arg-type]

    def test_invalid_events(self) -> None:
        with self.assertRaises(TypeError):
            downtime_windows([(1, True)], 0, 10)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            downtime_windows(None, 0, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            downtime_windows("up", 0, 10)  # type: ignore[arg-type]

    def test_invalid_initial_up(self) -> None:
        with self.assertRaises(TypeError):
            downtime_windows([], 0, 10, initial_up=1)  # type: ignore[arg-type]


class TestUptimeAndBudget(unittest.TestCase):
    def test_uptime_percentage(self) -> None:
        self.assertEqual(uptime_percentage([], 0, 100), 100.0)
        self.assertEqual(uptime_percentage([down(0)], 0, 100), 0.0)
        self.assertEqual(uptime_percentage([down(10), up(35)], 0, 100), 75.0)

    def test_downtime_budget(self) -> None:
        self.assertAlmostEqual(downtime_budget(99.9, 86_400), 86.4)
        self.assertEqual(downtime_budget(100, 1000), 0.0)
        self.assertEqual(downtime_budget(0, 1000), 1000.0)
        self.assertEqual(downtime_budget(99, 0), 0.0)

    def test_downtime_budget_invalid(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget(100.1, 10)
        with self.assertRaises(ValueError):
            downtime_budget(-0.1, 10)
        with self.assertRaises(ValueError):
            downtime_budget(float("nan"), 10)
        with self.assertRaises(TypeError):
            downtime_budget("99", 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            downtime_budget(True, 10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            downtime_budget(99, -1)
        with self.assertRaises(TypeError):
            downtime_budget(99, 1.5)  # type: ignore[arg-type]


class TestEvaluateSla(unittest.TestCase):
    def test_compliant_report(self) -> None:
        report = evaluate_sla([down(100), up(150)], 0, 10_000, 99.0)
        self.assertEqual(report.period, Window(0, 10_000))
        self.assertEqual(report.target_pct, 99.0)
        self.assertEqual(report.downtime_s, 50)
        self.assertEqual(report.uptime_pct, 99.5)
        self.assertEqual(report.allowed_downtime_s, 100.0)
        self.assertEqual(report.remaining_budget_s, 50.0)
        self.assertFalse(report.breached)
        self.assertEqual(report.outages, (Window(100, 150),))

    def test_exactly_at_target_is_not_breach(self) -> None:
        report = evaluate_sla([down(0), up(1)], 0, 1000, 99.9)
        self.assertEqual(report.uptime_pct, 99.9)
        self.assertFalse(report.breached)

    def test_breached_report_has_negative_budget(self) -> None:
        report = evaluate_sla([down(0), up(20)], 0, 1000, 99.0)
        self.assertTrue(report.breached)
        self.assertEqual(report.remaining_budget_s, -10.0)

    def test_int_target_is_normalized(self) -> None:
        self.assertIsInstance(evaluate_sla([], 0, 10, 100).target_pct, float)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_sla([], 0, 10, 101)
        with self.assertRaises(TypeError):
            evaluate_sla([], 0, 10, None)  # type: ignore[arg-type]


class TestRollingUptime(unittest.TestCase):
    def test_rolling_points(self) -> None:
        points = rolling_uptime([down(10), up(20)], 0, 40, 20, 10)
        self.assertEqual(
            points,
            (
                RollingPoint(Window(0, 20), 10, 50.0),
                RollingPoint(Window(10, 30), 10, 50.0),
                RollingPoint(Window(20, 40), 0, 100.0),
            ),
        )

    def test_partial_trailing_window_dropped(self) -> None:
        points = rolling_uptime([], 0, 25, 10, 10)
        self.assertEqual([p.window for p in points], [Window(0, 10), Window(10, 20)])

    def test_window_equal_to_period(self) -> None:
        points = rolling_uptime([down(5)], 0, 10, 10, 3)
        self.assertEqual(points, (RollingPoint(Window(0, 10), 5, 50.0),))

    def test_invalid_window_and_step(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime([], 0, 10, 11, 1)
        with self.assertRaises(ValueError):
            rolling_uptime([], 0, 10, 0, 1)
        with self.assertRaises(ValueError):
            rolling_uptime([], 0, 10, 5, -1)
        with self.assertRaises(TypeError):
            rolling_uptime([], 0, 10, 5.0, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rolling_uptime([], 0, 10, 5, True)  # type: ignore[arg-type]


class TestBreachWindows(unittest.TestCase):
    def test_no_breach(self) -> None:
        self.assertEqual(breach_windows([], 0, 100, 10, 5, 99.0), ())

    def test_overlapping_breaches_merged(self) -> None:
        events = [down(10), up(20)]
        self.assertEqual(breach_windows(events, 0, 60, 20, 10, 90.0), (Window(0, 30),))

    def test_separate_breaches_kept_apart(self) -> None:
        events = [down(5), up(10), down(65), up(70)]
        self.assertEqual(
            breach_windows(events, 0, 100, 20, 20, 90.0),
            (Window(0, 20), Window(60, 80)),
        )

    def test_adjacent_breaches_merged(self) -> None:
        events = [down(15), up(25)]
        self.assertEqual(breach_windows(events, 0, 40, 10, 10, 90.0), (Window(10, 30),))

    def test_uptime_equal_to_target_not_breach(self) -> None:
        self.assertEqual(breach_windows([down(0), up(1)], 0, 10, 10, 10, 90.0), ())

    def test_zero_target_never_breaches(self) -> None:
        self.assertEqual(breach_windows([down(0)], 0, 10, 5, 5, 0), ())

    def test_deterministic(self) -> None:
        events = [up(40), down(30), up(12), down(3)]
        first = breach_windows(events, 0, 60, 10, 5, 95.0)
        second = breach_windows(list(reversed(events)), 0, 60, 10, 5, 95.0)
        self.assertEqual(first, second)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            breach_windows([], 0, 10, 5, 5, float("inf"))


if __name__ == "__main__":
    unittest.main()
