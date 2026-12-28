import dataclasses
import math
import unittest

from repo_ready.d28b_sla_window_176 import (
    BreachWindow,
    RollingPoint,
    SlaWindowError,
    StatusEvent,
    compute_sla,
    downtime_budget,
    rolling_uptime,
)


def down(t: float) -> StatusEvent:
    return StatusEvent(t, False)


def up(t: float) -> StatusEvent:
    return StatusEvent(t, True)


class TestStatusEvent(unittest.TestCase):
    def test_is_frozen(self) -> None:
        event = up(5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.up = False  # type: ignore[misc]

    def test_rejects_malformed_fields(self) -> None:
        cases = [("1", True), (True, True), (None, False), (math.nan, True), (math.inf, True), (1, 1), (1, "up")]
        for timestamp, state in cases:
            with self.subTest(timestamp=timestamp, state=state), self.assertRaises(SlaWindowError):
                StatusEvent(timestamp, state)  # type: ignore[arg-type]

    def test_breach_window_duration(self) -> None:
        self.assertEqual(BreachWindow(10, 25).duration, 15)


class TestDowntimeBudget(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(downtime_budget(1000, 99), 10)
        self.assertEqual(downtime_budget(1000, 100), 0)
        self.assertEqual(downtime_budget(0, 50), 0)
        self.assertAlmostEqual(downtime_budget(30 * 86400, 99.9), 2592.0)

    def test_rejects_bad_input(self) -> None:
        for window, target in [(-1, 99), (100, 0), (100, 100.5), (100, -5), (100, math.nan), ("100", 99), (100, True)]:
            with self.subTest(window=window, target=target), self.assertRaises(SlaWindowError):
                downtime_budget(window, target)  # type: ignore[arg-type]


class TestComputeSla(unittest.TestCase):
    def test_no_events_is_fully_up(self) -> None:
        report = compute_sla([], 0, 1000, 99)
        self.assertEqual(report.uptime_percent, 100)
        self.assertEqual(report.downtime_seconds, 0)
        self.assertEqual(report.budget_seconds, 10)
        self.assertEqual(report.budget_remaining_seconds, 10)
        self.assertEqual(report.outages, ())
        self.assertFalse(report.breached)

    def test_no_events_initially_down(self) -> None:
        report = compute_sla([], 0, 1000, 99, initial_up=False)
        self.assertEqual(report.uptime_percent, 0)
        self.assertEqual(report.outages, (BreachWindow(0, 1000),))
        self.assertEqual(report.breach_windows, (BreachWindow(10, 1000),))

    def test_outage_within_budget(self) -> None:
        report = compute_sla([down(100), up(105)], 0, 1000, 99)
        self.assertEqual(report.downtime_seconds, 5)
        self.assertEqual(report.uptime_seconds, 995)
        self.assertEqual(report.uptime_percent, 99.5)
        self.assertEqual(report.budget_remaining_seconds, 5)
        self.assertFalse(report.breached)

    def test_exactly_exhausting_budget_is_not_a_breach(self) -> None:
        report = compute_sla([down(100), up(110)], 0, 1000, 99)
        self.assertEqual(report.uptime_percent, 99)
        self.assertEqual(report.budget_remaining_seconds, 0)
        self.assertFalse(report.breached)

    def test_breach_windows_start_when_budget_runs_out(self) -> None:
        events = [down(100), up(106), down(500), up(510), down(800), up(803)]
        report = compute_sla(events, 0, 1000, 99)
        self.assertEqual(report.downtime_seconds, 19)
        self.assertEqual(report.outages, (BreachWindow(100, 106), BreachWindow(500, 510), BreachWindow(800, 803)))
        self.assertEqual(report.breach_windows, (BreachWindow(504, 510), BreachWindow(800, 803)))
        self.assertEqual(report.budget_remaining_seconds, 0)
        self.assertTrue(report.breached)

    def test_unsorted_input_is_deterministic(self) -> None:
        events = [up(106), down(500), down(100), up(510)]
        expected = compute_sla(sorted(events, key=lambda e: e.timestamp), 0, 1000, 99)
        self.assertEqual(compute_sla(events, 0, 1000, 99), expected)
        self.assertEqual(compute_sla(reversed(events), 0, 1000, 99), expected)

    def test_events_before_start_set_initial_state(self) -> None:
        report = compute_sla([down(-50), up(20)], 0, 100, 90)
        self.assertEqual(report.outages, (BreachWindow(0, 20),))
        self.assertEqual(report.breach_windows, (BreachWindow(10, 20),))

    def test_window_boundaries(self) -> None:
        report = compute_sla([down(0), up(10), down(100)], 0, 100, 50)
        self.assertEqual(report.outages, (BreachWindow(0, 10),))
        report = compute_sla([up(0)], 0, 100, 50, initial_up=False)
        self.assertEqual(report.outages, ())

    def test_open_outage_clipped_to_end(self) -> None:
        report = compute_sla([down(90), up(200)], 0, 100, 50)
        self.assertEqual(report.outages, (BreachWindow(90, 100),))

    def test_repeated_states_are_noops(self) -> None:
        report = compute_sla([down(10), down(20), up(30), up(40)], 0, 100, 50)
        self.assertEqual(report.outages, (BreachWindow(10, 30),))

    def test_full_target_breaches_on_any_downtime(self) -> None:
        report = compute_sla([down(10), up(11)], 0, 100, 100)
        self.assertEqual(report.breach_windows, (BreachWindow(10, 11),))

    def test_float_timestamps(self) -> None:
        report = compute_sla([down(0.5), up(1.5)], 0.0, 4.0, 50)
        self.assertEqual(report.uptime_percent, 75.0)

    def test_rejects_invalid_arguments(self) -> None:
        cases = [
            ([], 10, 10, 99, True),
            ([], 10, 5, 99, True),
            ([], "0", 10, 99, True),
            ([], 0, math.inf, 99, True),
            ([], 0, 10, 0, True),
            ([], 0, 10, 101, True),
            ([], 0, 10, 99, 1),
            ([up(1), down(1)], 0, 10, 99, True),
            ([(1, True)], 0, 10, 99, True),
            ("events", 0, 10, 99, True),
            (None, 0, 10, 99, True),
        ]
        for events, start, end, target, initial_up in cases:
            with self.subTest(events=events, start=start, end=end, target=target), self.assertRaises(SlaWindowError):
                compute_sla(events, start, end, target, initial_up=initial_up)  # type: ignore[arg-type]


class TestRollingUptime(unittest.TestCase):
    def test_sliding_windows(self) -> None:
        points = rolling_uptime([down(10), up(20)], 0, 40, 20, 10)
        self.assertEqual(
            points,
            (
                RollingPoint(0, 20, 50.0),
                RollingPoint(10, 30, 50.0),
                RollingPoint(20, 40, 100.0),
            ),
        )

    def test_initial_down_and_overlap(self) -> None:
        points = rolling_uptime([up(5)], 0, 20, 10, 5, initial_up=False)
        self.assertEqual([p.uptime_percent for p in points], [50.0, 100.0, 100.0])

    def test_empty_when_range_shorter_than_window(self) -> None:
        self.assertEqual(rolling_uptime([], 0, 5, 10, 1), ())

    def test_no_events(self) -> None:
        points = rolling_uptime([], 0, 30, 10, 10)
        self.assertEqual([p.uptime_percent for p in points], [100.0, 100.0, 100.0])

    def test_rejects_invalid_arguments(self) -> None:
        for window, step in [(0, 1), (10, 0), (-1, 1), (10, -2), ("10", 1), (10, math.nan)]:
            with self.subTest(window=window, step=step), self.assertRaises(SlaWindowError):
                rolling_uptime([], 0, 100, window, step)  # type: ignore[arg-type]
        with self.assertRaises(SlaWindowError):
            rolling_uptime([up(1), up(1)], 0, 100, 10, 10)
        with self.assertRaises(SlaWindowError):
            rolling_uptime([], 100, 0, 10, 10)


if __name__ == "__main__":
    unittest.main()
