import dataclasses
import unittest

from repo_ready.d28b_sla_window_146 import (
    Interval,
    SlaWindow,
    StatusEvent,
    breach_windows,
    downtime_budget,
    outages,
    rolling_uptime,
    summarize_window,
)

DOWN_10_TO_20 = [StatusEvent(10, False), StatusEvent(20, True)]


class TestDowntimeBudget(unittest.TestCase):
    def test_common_targets(self) -> None:
        self.assertEqual(downtime_budget(1000, 99.9), 1.0)
        self.assertEqual(downtime_budget(86400, 99), 864.0)
        self.assertEqual(downtime_budget(60, 100), 0.0)
        self.assertEqual(downtime_budget(60, 0), 60.0)

    def test_invalid_inputs(self) -> None:
        for duration in (0, -1):
            with self.assertRaises(ValueError):
                downtime_budget(duration, 99)
        for target in (-0.1, 100.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                downtime_budget(100, target)
        with self.assertRaises(TypeError):
            downtime_budget(1.5, 99)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            downtime_budget(True, 99)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            downtime_budget(100, "99")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            downtime_budget(100, True)  # type: ignore[arg-type]


class TestOutages(unittest.TestCase):
    def test_no_events_uses_initial_state(self) -> None:
        self.assertEqual(outages([], 0, 100), ())
        self.assertEqual(outages([], 0, 100, initial_up=False), (Interval(0, 100),))

    def test_single_outage(self) -> None:
        result = outages(DOWN_10_TO_20, 0, 100)
        self.assertEqual(result, (Interval(10, 20),))
        self.assertEqual(result[0].duration, 10)

    def test_clipped_to_range(self) -> None:
        events = [StatusEvent(-50, False), StatusEvent(5, True), StatusEvent(90, False)]
        self.assertEqual(outages(events, 0, 100), (Interval(0, 5), Interval(90, 100)))

    def test_events_outside_range(self) -> None:
        self.assertEqual(outages([StatusEvent(100, False)], 0, 100), ())
        self.assertEqual(outages([StatusEvent(-1, False), StatusEvent(0, True)], 0, 10), ())

    def test_unsorted_and_repeated_states(self) -> None:
        events = [
            StatusEvent(30, True),
            StatusEvent(10, False),
            StatusEvent(20, False),
            StatusEvent(40, True),
            StatusEvent(10, False),
        ]
        self.assertEqual(outages(events, 0, 50), (Interval(10, 30),))
        self.assertEqual(outages(list(reversed(events)), 0, 50), (Interval(10, 30),))

    def test_accepts_generator(self) -> None:
        self.assertEqual(outages((e for e in DOWN_10_TO_20), 0, 100), (Interval(10, 20),))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            outages([], 10, 10)
        with self.assertRaises(ValueError):
            outages([], 10, 0)
        with self.assertRaises(ValueError):
            outages([StatusEvent(5, True), StatusEvent(5, False)], 0, 10)
        with self.assertRaises(TypeError):
            outages([(5, True)], 0, 10)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            outages("abc", 0, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            outages(None, 0, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            outages([StatusEvent(1.0, True)], 0, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            outages([StatusEvent(1, 1)], 0, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            outages([], 0.0, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            outages([], 0, 10, initial_up=None)  # type: ignore[arg-type]


class TestSummarizeWindow(unittest.TestCase):
    def test_happy_path(self) -> None:
        result = summarize_window(DOWN_10_TO_20, 0, 1000, 99)
        self.assertEqual(
            result,
            SlaWindow(
                start=0,
                end=1000,
                downtime_seconds=10,
                uptime_percent=99.0,
                budget_seconds=10.0,
                budget_remaining_seconds=0.0,
            ),
        )
        self.assertFalse(result.breached)

    def test_breach_at_exact_decimal_target(self) -> None:
        events = [StatusEvent(0, False), StatusEvent(1, True)]
        self.assertFalse(summarize_window(events, 0, 1000, 99.9).breached)
        events = [StatusEvent(0, False), StatusEvent(2, True)]
        self.assertTrue(summarize_window(events, 0, 1000, 99.9).breached)

    def test_full_uptime_and_full_downtime(self) -> None:
        up = summarize_window([], 0, 60, 100)
        self.assertEqual((up.uptime_percent, up.breached), (100.0, False))
        down = summarize_window([], 0, 60, 0, initial_up=False)
        self.assertEqual((down.uptime_percent, down.downtime_seconds), (0.0, 60))
        self.assertFalse(down.breached)

    def test_any_downtime_breaches_perfect_target(self) -> None:
        self.assertTrue(summarize_window(DOWN_10_TO_20, 0, 100, 100).breached)

    def test_result_is_frozen(self) -> None:
        result = summarize_window([], 0, 10, 99)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.downtime_seconds = 1  # type: ignore[misc]

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            summarize_window([], 0, 10, 101)
        with self.assertRaises(TypeError):
            summarize_window([], 0, 10, None)  # type: ignore[arg-type]


class TestRollingUptime(unittest.TestCase):
    def test_windows_and_ordering(self) -> None:
        windows = rolling_uptime(DOWN_10_TO_20, 0, 40, 20, 10, 90)
        self.assertEqual([(w.start, w.end) for w in windows], [(0, 20), (10, 30), (20, 40)])
        self.assertEqual([w.downtime_seconds for w in windows], [10, 10, 0])
        self.assertEqual([w.uptime_percent for w in windows], [50.0, 50.0, 100.0])
        self.assertEqual([w.breached for w in windows], [True, True, False])

    def test_partial_trailing_window_is_skipped(self) -> None:
        windows = rolling_uptime([], 0, 25, 10, 10, 99)
        self.assertEqual([(w.start, w.end) for w in windows], [(0, 10), (10, 20)])

    def test_single_window_covering_range(self) -> None:
        windows = rolling_uptime(DOWN_10_TO_20, 0, 100, 100, 1, 99)
        self.assertEqual(windows, (summarize_window(DOWN_10_TO_20, 0, 100, 99),))

    def test_outage_before_range_counts_via_state(self) -> None:
        events = [StatusEvent(-10, False), StatusEvent(5, True)]
        windows = rolling_uptime(events, 0, 10, 5, 5, 50)
        self.assertEqual([w.downtime_seconds for w in windows], [5, 0])

    def test_deterministic(self) -> None:
        events = [StatusEvent(t, t % 3 == 0) for t in range(0, 100, 7)]
        first = rolling_uptime(events, 0, 100, 30, 5, 95)
        self.assertEqual(first, rolling_uptime(list(reversed(events)), 0, 100, 30, 5, 95))

    def test_invalid_window_and_step(self) -> None:
        for window, step in ((0, 1), (-5, 1), (10, 0), (10, -1), (101, 1)):
            with self.assertRaises(ValueError):
                rolling_uptime([], 0, 100, window, step, 99)
        with self.assertRaises(TypeError):
            rolling_uptime([], 0, 100, 10.0, 1, 99)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rolling_uptime([], 0, 100, 10, True, 99)  # type: ignore[arg-type]


class TestBreachWindows(unittest.TestCase):
    def test_only_breached_windows(self) -> None:
        breaches = breach_windows(DOWN_10_TO_20, 0, 40, 20, 10, 90)
        self.assertEqual([(w.start, w.end) for w in breaches], [(0, 20), (10, 30)])
        self.assertTrue(all(w.breached for w in breaches))

    def test_no_breaches(self) -> None:
        self.assertEqual(breach_windows([], 0, 40, 20, 10, 99.99), ())
        self.assertEqual(breach_windows(DOWN_10_TO_20, 0, 40, 20, 10, 50), ())

    def test_invalid_inputs_propagate(self) -> None:
        with self.assertRaises(ValueError):
            breach_windows([], 0, 10, 20, 1, 99)


if __name__ == "__main__":
    unittest.main()
