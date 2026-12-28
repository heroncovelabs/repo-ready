import dataclasses
import unittest

from repo_ready.d28b_sla_window_186 import (
    Interval,
    SlaReport,
    SlaWindowError,
    StatusEvent,
    breach_windows,
    downtime_budget,
    downtime_intervals,
    evaluate_window,
    rolling_uptime,
)

UP = True
DOWN = False


def events(*pairs: tuple[int, bool]) -> list[StatusEvent]:
    return [StatusEvent(ts, up) for ts, up in pairs]


class TestDowntimeIntervals(unittest.TestCase):
    def test_no_events_initially_up(self) -> None:
        self.assertEqual(downtime_intervals([], 0, 100), ())

    def test_no_events_initially_down(self) -> None:
        self.assertEqual(downtime_intervals([], 0, 100, initial_up=False), (Interval(0, 100),))

    def test_outage_inside_window(self) -> None:
        result = downtime_intervals(events((10, DOWN), (25, UP), (60, DOWN), (70, UP)), 0, 100)
        self.assertEqual(result, (Interval(10, 25), Interval(60, 70)))
        self.assertEqual([span.duration for span in result], [15, 10])

    def test_clipped_to_window(self) -> None:
        result = downtime_intervals(events((-50, DOWN), (20, UP), (90, DOWN)), 0, 100)
        self.assertEqual(result, (Interval(0, 20), Interval(90, 100)))

    def test_events_at_boundaries(self) -> None:
        result = downtime_intervals(events((0, DOWN), (100, UP)), 0, 100)
        self.assertEqual(result, (Interval(0, 100),))
        self.assertEqual(downtime_intervals(events((100, DOWN)), 0, 100), ())

    def test_unsorted_input_is_ordered(self) -> None:
        shuffled = events((60, DOWN), (25, UP), (70, UP), (10, DOWN))
        self.assertEqual(
            downtime_intervals(shuffled, 0, 100), (Interval(10, 25), Interval(60, 70))
        )

    def test_repeated_states_merge(self) -> None:
        result = downtime_intervals(events((10, DOWN), (20, DOWN), (30, UP), (40, UP)), 0, 100)
        self.assertEqual(result, (Interval(10, 30),))

    def test_duplicate_identical_events_allowed(self) -> None:
        result = downtime_intervals(events((10, DOWN), (10, DOWN), (20, UP)), 0, 100)
        self.assertEqual(result, (Interval(10, 20),))

    def test_accepts_generator(self) -> None:
        gen = (StatusEvent(ts, up) for ts, up in ((5, DOWN), (8, UP)))
        self.assertEqual(downtime_intervals(gen, 0, 10), (Interval(5, 8),))


class TestDowntimeBudget(unittest.TestCase):
    def test_common_targets(self) -> None:
        self.assertEqual(downtime_budget(86400, 99.9), 86.4)
        self.assertEqual(downtime_budget(1000, 99), 10.0)
        self.assertEqual(downtime_budget(30 * 86400, 99.99), 259.2)

    def test_boundary_targets(self) -> None:
        self.assertEqual(downtime_budget(1000, 100), 0.0)
        self.assertEqual(downtime_budget(1000, 0), 1000.0)
        self.assertEqual(downtime_budget(1, 50), 0.5)

    def test_invalid_arguments(self) -> None:
        for window in (0, -1, 1.5, True, "10", None):
            with self.subTest(window=window), self.assertRaises(SlaWindowError):
                downtime_budget(window, 99)  # type: ignore[arg-type]
        for target in (-0.1, 100.01, float("nan"), float("inf"), True, "99", None):
            with self.subTest(target=target), self.assertRaises(SlaWindowError):
                downtime_budget(1000, target)  # type: ignore[arg-type]


class TestEvaluateWindow(unittest.TestCase):
    def test_perfect_uptime(self) -> None:
        report = evaluate_window([], 0, 1000, 99.9)
        self.assertEqual(
            report,
            SlaReport(Interval(0, 1000), 1000, 0, 100.0, 1.0, 1.0, False),
        )

    def test_within_budget(self) -> None:
        report = evaluate_window(events((100, DOWN), (105, UP)), 0, 1000, 99)
        self.assertEqual(report.downtime_seconds, 5)
        self.assertEqual(report.uptime_seconds, 995)
        self.assertEqual(report.uptime_percent, 99.5)
        self.assertEqual(report.budget_seconds, 10.0)
        self.assertEqual(report.budget_remaining_seconds, 5.0)
        self.assertFalse(report.breached)

    def test_exactly_at_budget_is_not_breach(self) -> None:
        report = evaluate_window(events((0, DOWN), (1, UP)), 0, 1000, 99.9)
        self.assertEqual(report.downtime_seconds, 1)
        self.assertEqual(report.budget_remaining_seconds, 0.0)
        self.assertFalse(report.breached)

    def test_over_budget_is_breach(self) -> None:
        report = evaluate_window(events((0, DOWN), (2, UP)), 0, 1000, 99.9)
        self.assertEqual(report.budget_remaining_seconds, -1.0)
        self.assertTrue(report.breached)

    def test_fully_down(self) -> None:
        report = evaluate_window([], 0, 60, 0, initial_up=False)
        self.assertEqual(report.uptime_percent, 0.0)
        self.assertFalse(report.breached)
        self.assertTrue(evaluate_window([], 0, 60, 1, initial_up=False).breached)

    def test_result_is_frozen(self) -> None:
        report = evaluate_window([], 0, 10, 99)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.breached = True  # type: ignore[misc]

    def test_deterministic(self) -> None:
        data = events((30, DOWN), (10, DOWN), (20, UP), (40, UP))
        self.assertEqual(
            evaluate_window(data, 0, 100, 90), evaluate_window(list(reversed(data)), 0, 100, 90)
        )


class TestRollingUptime(unittest.TestCase):
    def test_windows_and_breaches(self) -> None:
        data = events((25, DOWN), (35, UP))
        reports = rolling_uptime(data, 0, 100, 20, 10, 90)
        self.assertEqual(
            [(r.window.start, r.window.end) for r in reports],
            [(0, 20), (10, 30), (20, 40), (30, 50), (40, 60), (50, 70), (60, 80), (70, 90), (80, 100)],
        )
        self.assertEqual([r.downtime_seconds for r in reports], [0, 5, 10, 5, 0, 0, 0, 0, 0])
        self.assertEqual([r.breached for r in reports], [False, True, True, True] + [False] * 5)

    def test_partial_trailing_window_is_dropped(self) -> None:
        reports = rolling_uptime([], 0, 25, 10, 10, 99)
        self.assertEqual([r.window for r in reports], [Interval(0, 10), Interval(10, 20)])

    def test_single_full_window(self) -> None:
        reports = rolling_uptime([], 0, 10, 10, 3, 99)
        self.assertEqual([r.window for r in reports], [Interval(0, 10)])

    def test_invalid_arguments(self) -> None:
        cases = [
            ((0, 100, 0, 10, 99), "window_seconds must be positive"),
            ((0, 100, 10, 0, 99), "step_seconds must be positive"),
            ((0, 100, 10.0, 10, 99), "window_seconds must be an integer"),
            ((0, 100, 200, 10, 99), "window_seconds must not exceed end - start"),
            ((100, 100, 10, 10, 99), "start must be before end"),
            ((0, 100, 10, 10, 101), "target_percent must be between 0 and 100"),
        ]
        for args, message in cases:
            with self.subTest(args=args), self.assertRaises(SlaWindowError) as ctx:
                rolling_uptime([], *args)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), message)


class TestBreachWindows(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(breach_windows(()), ())

    def test_merges_overlapping_and_adjacent(self) -> None:
        data = events((25, DOWN), (35, UP), (85, DOWN), (95, UP))
        reports = rolling_uptime(data, 0, 120, 20, 10, 90)
        self.assertEqual(breach_windows(reports), (Interval(10, 50), Interval(70, 110)))

    def test_order_independent(self) -> None:
        reports = rolling_uptime(events((25, DOWN), (35, UP)), 0, 100, 20, 10, 90)
        self.assertEqual(breach_windows(list(reversed(reports))), (Interval(10, 50),))

    def test_no_breaches(self) -> None:
        self.assertEqual(breach_windows(rolling_uptime([], 0, 100, 20, 10, 99.9)), ())

    def test_invalid_reports(self) -> None:
        with self.assertRaises(SlaWindowError):
            breach_windows(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(SlaWindowError, r"reports\[0\] is not an SlaReport"):
            breach_windows([Interval(0, 1)])  # type: ignore[list-item]


class TestValidation(unittest.TestCase):
    def assert_error(self, message: str, *args: object, **kwargs: object) -> None:
        with self.assertRaises(SlaWindowError) as ctx:
            evaluate_window(*args, **kwargs)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_events_container(self) -> None:
        self.assert_error("events must be an iterable of StatusEvent", None, 0, 10, 99)
        self.assert_error("events must be an iterable of StatusEvent", "up", 0, 10, 99)

    def test_event_members(self) -> None:
        self.assert_error("events[0] is not a StatusEvent", [(1, True)], 0, 10, 99)
        self.assert_error(
            "events[1].timestamp must be an integer",
            [StatusEvent(1, UP), StatusEvent(2.5, UP)],  # type: ignore[arg-type]
            0,
            10,
            99,
        )
        self.assert_error(
            "events[0].timestamp must be an integer", [StatusEvent(True, UP)], 0, 10, 99  # type: ignore[arg-type]
        )
        self.assert_error(
            "events[0].up must be a boolean", [StatusEvent(1, 1)], 0, 10, 99  # type: ignore[arg-type]
        )

    def test_conflicting_states(self) -> None:
        self.assert_error(
            "conflicting states at timestamp 5", events((5, DOWN), (5, UP)), 0, 10, 99
        )

    def test_range_and_flags(self) -> None:
        self.assert_error("start must be before end", [], 10, 5, 99)
        self.assert_error("start must be an integer", [], 0.0, 5, 99)
        self.assert_error("end must be an integer", [], 0, None, 99)
        self.assert_error("target_percent must be a number", [], 0, 5, "99")
        self.assert_error("initial_up must be a boolean", [], 0, 5, 99, initial_up=1)
        with self.assertRaisesRegex(SlaWindowError, "initial_up must be a boolean"):
            downtime_intervals([], 0, 5, initial_up=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
