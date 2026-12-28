import dataclasses
import unittest

from repo_ready.d28b_sla_window_026 import (
    BreachWindow,
    DowntimeBudget,
    SlaWindowError,
    StatusEvent,
    UptimeSample,
    breach_windows,
    downtime_budget,
    downtime_seconds,
    rolling_uptime,
    uptime_percentage,
)


def outage(start: int, end: int) -> list[StatusEvent]:
    return [StatusEvent(start, False), StatusEvent(end, True)]


class TestStatusEvent(unittest.TestCase):
    def test_valid_event_is_frozen_and_ordered(self) -> None:
        event = StatusEvent(5, False)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.up = True  # type: ignore[misc]
        self.assertLess(StatusEvent(1, True), StatusEvent(2, False))

    def test_invalid_fields(self) -> None:
        for timestamp, up in [(-1, True), (1.5, True), (True, True), ("3", True), (3, 1), (3, None)]:
            with self.subTest(timestamp=timestamp, up=up):
                with self.assertRaises(SlaWindowError):
                    StatusEvent(timestamp, up)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SlaWindowError, ValueError))


class TestDowntimeAndUptime(unittest.TestCase):
    def test_no_events_is_fully_up(self) -> None:
        self.assertEqual(downtime_seconds([], 0, 100), 0)
        self.assertEqual(uptime_percentage([], 0, 100), 100.0)

    def test_no_events_initially_down(self) -> None:
        self.assertEqual(downtime_seconds([], 10, 110, initial_up=False), 100)
        self.assertEqual(uptime_percentage([], 10, 110, initial_up=False), 0.0)

    def test_single_outage(self) -> None:
        events = outage(10, 20)
        self.assertEqual(downtime_seconds(events, 0, 100), 10)
        self.assertEqual(uptime_percentage(events, 0, 100), 90.0)

    def test_outage_clipped_to_window(self) -> None:
        events = outage(10, 30)
        self.assertEqual(downtime_seconds(events, 20, 100), 10)
        self.assertEqual(downtime_seconds(events, 0, 15), 5)
        self.assertEqual(downtime_seconds(events, 30, 40), 0)
        self.assertEqual(downtime_seconds(events, 0, 10), 0)

    def test_open_outage_runs_to_window_end(self) -> None:
        self.assertEqual(downtime_seconds([StatusEvent(50, False)], 0, 100), 50)

    def test_initially_down_until_first_up(self) -> None:
        events = [StatusEvent(30, True)]
        self.assertEqual(downtime_seconds(events, 0, 100, initial_up=False), 30)

    def test_events_in_any_order_and_repeated_statuses(self) -> None:
        ordered = [
            StatusEvent(10, False),
            StatusEvent(15, False),
            StatusEvent(20, True),
            StatusEvent(25, True),
            StatusEvent(40, False),
            StatusEvent(50, True),
        ]
        shuffled = [ordered[i] for i in (5, 2, 0, 4, 1, 3)]
        self.assertEqual(downtime_seconds(ordered, 0, 100), 20)
        self.assertEqual(downtime_seconds(shuffled, 0, 100), 20)

    def test_identical_duplicate_events_are_tolerated(self) -> None:
        events = outage(10, 20) + outage(10, 20)
        self.assertEqual(downtime_seconds(events, 0, 100), 10)

    def test_accepts_generator(self) -> None:
        events = (event for event in outage(0, 25))
        self.assertEqual(uptime_percentage(events, 0, 100), 75.0)

    def test_zero_length_window(self) -> None:
        self.assertEqual(downtime_seconds(outage(0, 10), 5, 5), 0)
        with self.assertRaises(SlaWindowError):
            uptime_percentage([], 5, 5)

    def test_invalid_windows(self) -> None:
        for start, end in [(10, 5), (-1, 5), (0, 5.0), (True, 5), (0, "5")]:
            with self.subTest(start=start, end=end):
                with self.assertRaises(SlaWindowError):
                    downtime_seconds([], start, end)  # type: ignore[arg-type]

    def test_invalid_events(self) -> None:
        for events in ["up", b"down", None, 5, [(10, False)], [StatusEvent(1, True), None]]:
            with self.subTest(events=events):
                with self.assertRaises(SlaWindowError):
                    downtime_seconds(events, 0, 10)  # type: ignore[arg-type]

    def test_conflicting_statuses_at_same_timestamp(self) -> None:
        with self.assertRaisesRegex(SlaWindowError, "timestamp 5"):
            downtime_seconds([StatusEvent(5, True), StatusEvent(5, False)], 0, 10)

    def test_invalid_initial_up(self) -> None:
        with self.assertRaises(SlaWindowError):
            downtime_seconds([], 0, 10, initial_up=0)  # type: ignore[arg-type]


class TestDowntimeBudget(unittest.TestCase):
    def test_budget_within_allowance(self) -> None:
        budget = downtime_budget(99.0, 1000, 4)
        self.assertEqual(budget, DowntimeBudget(99.0, 1000, 10.0, 4, 6.0, False))

    def test_default_used_is_zero(self) -> None:
        budget = downtime_budget(90, 100)
        self.assertEqual((budget.allowed_s, budget.used_s, budget.remaining_s), (10.0, 0, 10.0))
        self.assertIsInstance(budget.target_pct, float)

    def test_exactly_at_allowance_is_not_breached(self) -> None:
        budget = downtime_budget(90.0, 100, 10)
        self.assertEqual(budget.remaining_s, 0.0)
        self.assertFalse(budget.breached)

    def test_over_allowance_is_breached_and_remaining_floors_at_zero(self) -> None:
        budget = downtime_budget(90.0, 100, 11)
        self.assertTrue(budget.breached)
        self.assertEqual(budget.remaining_s, 0.0)

    def test_boundary_targets(self) -> None:
        self.assertEqual(downtime_budget(100, 60).allowed_s, 0.0)
        self.assertTrue(downtime_budget(100, 60, 1).breached)
        self.assertEqual(downtime_budget(0, 60, 60).allowed_s, 60.0)
        self.assertFalse(downtime_budget(0, 60, 60).breached)

    def test_invalid_arguments(self) -> None:
        cases = [
            (-0.1, 100, 0),
            (100.1, 100, 0),
            (float("nan"), 100, 0),
            (float("inf"), 100, 0),
            (True, 100, 0),
            ("99", 100, 0),
            (99.0, 0, 0),
            (99.0, 1.5, 0),
            (99.0, 100, -1),
            (99.0, 100, 101),
            (99.0, 100, 1.0),
        ]
        for target, window, used in cases:
            with self.subTest(target=target, window=window, used=used):
                with self.assertRaises(SlaWindowError):
                    downtime_budget(target, window, used)  # type: ignore[arg-type]


class TestRollingUptime(unittest.TestCase):
    def test_tumbling_windows_by_default(self) -> None:
        samples = rolling_uptime(outage(10, 30), 0, 60, 20)
        self.assertEqual(
            samples,
            (
                UptimeSample(0, 20, 10, 50.0),
                UptimeSample(20, 40, 10, 50.0),
                UptimeSample(40, 60, 0, 100.0),
            ),
        )

    def test_sliding_windows(self) -> None:
        samples = rolling_uptime(outage(10, 20), 0, 40, 20, step_s=10)
        self.assertEqual(
            [(s.start, s.end, s.downtime_s) for s in samples],
            [(0, 20, 10), (10, 30, 10), (20, 40, 0)],
        )

    def test_only_full_windows_are_returned(self) -> None:
        self.assertEqual([s.start for s in rolling_uptime([], 0, 45, 20)], [0, 20])
        self.assertEqual(rolling_uptime([], 0, 19, 20), ())
        self.assertEqual(rolling_uptime([], 5, 5, 1), ())
        self.assertEqual(len(rolling_uptime([], 0, 20, 20)), 1)

    def test_deterministic_regardless_of_event_order(self) -> None:
        events = outage(5, 15) + outage(40, 45)
        first = rolling_uptime(events, 0, 60, 10, 5)
        self.assertEqual(first, rolling_uptime(list(reversed(events)), 0, 60, 10, 5))

    def test_invalid_arguments(self) -> None:
        for window, step in [(0, None), (-5, None), (10, 0), (10, -1), (10.0, None), (10, 2.5)]:
            with self.subTest(window=window, step=step):
                with self.assertRaises(SlaWindowError):
                    rolling_uptime([], 0, 100, window, step)  # type: ignore[arg-type]
        with self.assertRaises(SlaWindowError):
            rolling_uptime([], 100, 0, 10)


class TestBreachWindows(unittest.TestCase):
    def test_no_breach(self) -> None:
        self.assertEqual(breach_windows([], 0, 100, 10, 99.9), ())
        self.assertEqual(breach_windows(outage(0, 100), 0, 100, 10, 0), ())

    def test_overlapping_breaches_are_merged(self) -> None:
        breaches = breach_windows(outage(10, 20), 0, 60, 20, 90.0, step_s=10)
        self.assertEqual(breaches, (BreachWindow(0, 30, 50.0),))

    def test_separate_breaches_stay_apart_and_sorted(self) -> None:
        events = outage(45, 50) + outage(5, 10)
        breaches = breach_windows(events, 0, 60, 10, 99.0)
        self.assertEqual(breaches, (BreachWindow(0, 10, 50.0), BreachWindow(40, 50, 50.0)))

    def test_touching_breaches_merge_with_worst_uptime(self) -> None:
        events = outage(8, 10) + outage(11, 15)
        breaches = breach_windows(events, 0, 30, 10, 95.0)
        self.assertEqual(breaches, (BreachWindow(0, 20, 60.0),))

    def test_uptime_equal_to_target_is_not_a_breach(self) -> None:
        self.assertEqual(breach_windows(outage(0, 1), 0, 1000, 1000, 99.9), ())
        self.assertEqual(
            breach_windows(outage(0, 2), 0, 1000, 1000, 99.9),
            (BreachWindow(0, 1000, 99.8),),
        )

    def test_invalid_target(self) -> None:
        for target in [-1, 101, float("nan"), None, "90"]:
            with self.subTest(target=target):
                with self.assertRaises(SlaWindowError):
                    breach_windows([], 0, 100, 10, target)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
