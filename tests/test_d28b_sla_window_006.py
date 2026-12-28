import dataclasses
import itertools
import unittest

from repo_ready.d28b_sla_window_006 import (
    Outage,
    SlaReport,
    SlaWindowError,
    StatusEvent,
    breach_windows,
    compute_sla,
    downtime_budget,
    downtime_intervals,
    rolling_uptime,
)


def down(timestamp: int) -> StatusEvent:
    return StatusEvent(timestamp, False)


def up(timestamp: int) -> StatusEvent:
    return StatusEvent(timestamp, True)


class TestStatusEvent(unittest.TestCase):
    def test_valid_event_is_frozen_and_ordered(self) -> None:
        event = down(5)
        self.assertEqual((event.timestamp, event.up), (5, False))
        self.assertLess(down(1), up(2))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.up = True  # type: ignore[misc]

    def test_rejects_malformed_fields(self) -> None:
        for timestamp, state in [
            (-1, True),
            (1.5, True),
            (True, True),
            ("3", True),
            (3, 1),
            (3, None),
        ]:
            with self.subTest(timestamp=timestamp, state=state):
                with self.assertRaises(SlaWindowError):
                    StatusEvent(timestamp, state)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SlaWindowError, ValueError))


class TestDowntimeBudget(unittest.TestCase):
    def test_budget_values(self) -> None:
        self.assertAlmostEqual(downtime_budget(86400, 99.9), 86.4)
        self.assertEqual(downtime_budget(1000, 100), 0.0)
        self.assertEqual(downtime_budget(1000, 0), 1000.0)
        self.assertEqual(downtime_budget(1, 50), 0.5)

    def test_rejects_invalid_arguments(self) -> None:
        for window_s, target in [
            (0, 99.0),
            (-5, 99.0),
            (10.0, 99.0),
            (10, -0.1),
            (10, 100.1),
            (10, float("nan")),
            (10, float("inf")),
            (10, True),
            (10, "99"),
        ]:
            with self.subTest(window_s=window_s, target=target):
                with self.assertRaises(SlaWindowError):
                    downtime_budget(window_s, target)  # type: ignore[arg-type]


class TestDowntimeIntervals(unittest.TestCase):
    def test_no_events_uses_initial_state(self) -> None:
        self.assertEqual(downtime_intervals([], 0, 100), ())
        self.assertEqual(
            downtime_intervals([], 0, 100, initial_up=False), (Outage(0, 100),)
        )

    def test_outages_are_clipped_to_window(self) -> None:
        events = [down(5), up(15), down(40), up(60), down(90)]
        self.assertEqual(
            downtime_intervals(events, 10, 50),
            (Outage(10, 15), Outage(40, 50)),
        )
        self.assertEqual(
            downtime_intervals(events, 0, 100),
            (Outage(5, 15), Outage(40, 60), Outage(90, 100)),
        )

    def test_event_at_window_boundaries(self) -> None:
        # An event at ``start`` applies from start; one at ``end`` is outside.
        self.assertEqual(downtime_intervals([down(10)], 10, 20), (Outage(10, 20),))
        self.assertEqual(downtime_intervals([down(20)], 10, 20), ())
        self.assertEqual(downtime_intervals([down(0), up(10)], 10, 20), ())

    def test_redundant_events_do_not_split_outages(self) -> None:
        events = [down(10), down(20), up(30), up(35)]
        self.assertEqual(downtime_intervals(events, 0, 50), (Outage(10, 30),))

    def test_input_order_and_duplicates_do_not_matter(self) -> None:
        events = [down(5), up(15), down(40), up(60)]
        expected = downtime_intervals(events, 0, 100)
        for permutation in itertools.permutations(events + [down(5)]):
            with self.subTest(permutation=permutation):
                self.assertEqual(downtime_intervals(permutation, 0, 100), expected)

    def test_accepts_generators(self) -> None:
        events = (event for event in [down(1), up(3)])
        self.assertEqual(downtime_intervals(events, 0, 10), (Outage(1, 3),))

    def test_outage_duration(self) -> None:
        self.assertEqual(Outage(4, 9).duration_s, 5)

    def test_rejects_conflicting_events(self) -> None:
        with self.assertRaisesRegex(SlaWindowError, "conflicting .* timestamp 7"):
            downtime_intervals([down(7), up(7)], 0, 10)

    def test_rejects_malformed_events(self) -> None:
        for events in ["abc", b"abc", 5, None, [(1, False)], [down(1), "x"]]:
            with self.subTest(events=events):
                with self.assertRaises(SlaWindowError):
                    downtime_intervals(events, 0, 10)  # type: ignore[arg-type]

    def test_rejects_invalid_ranges(self) -> None:
        for start, end in [(10, 10), (10, 5), (-1, 5), (0, 5.0), (None, 5), (False, 5)]:
            with self.subTest(start=start, end=end):
                with self.assertRaises(SlaWindowError):
                    downtime_intervals([], start, end)  # type: ignore[arg-type]

    def test_rejects_non_bool_initial_up(self) -> None:
        with self.assertRaises(SlaWindowError):
            downtime_intervals([], 0, 10, initial_up=1)  # type: ignore[arg-type]


class TestComputeSla(unittest.TestCase):
    def test_full_uptime(self) -> None:
        report = compute_sla([], 0, 1000, 99.9)
        self.assertEqual(
            report,
            SlaReport(
                window_start=0,
                window_end=1000,
                target_pct=99.9,
                downtime_s=0,
                uptime_pct=100.0,
                budget_s=report.budget_s,
                budget_remaining_s=report.budget_s,
                breached=False,
                outages=(),
            ),
        )
        self.assertAlmostEqual(report.budget_s, 1.0)
        self.assertEqual(report.duration_s, 1000)

    def test_partial_downtime_within_budget(self) -> None:
        report = compute_sla([down(100), up(105)], 0, 1000, 99)
        self.assertEqual(report.downtime_s, 5)
        self.assertAlmostEqual(report.uptime_pct, 99.5)
        self.assertAlmostEqual(report.budget_s, 10.0)
        self.assertAlmostEqual(report.budget_remaining_s, 5.0)
        self.assertFalse(report.breached)
        self.assertIsInstance(report.target_pct, float)

    def test_downtime_exactly_at_budget_is_not_a_breach(self) -> None:
        report = compute_sla([down(0), up(10)], 0, 100, 90)
        self.assertEqual(report.downtime_s, 10)
        self.assertEqual(report.budget_remaining_s, 0.0)
        self.assertFalse(report.breached)

    def test_downtime_over_budget_breaches(self) -> None:
        report = compute_sla([down(0), up(11)], 0, 100, 90)
        self.assertTrue(report.breached)
        self.assertEqual(report.budget_remaining_s, -1.0)
        self.assertAlmostEqual(report.uptime_pct, 89.0)

    def test_target_boundaries(self) -> None:
        self.assertTrue(compute_sla([down(5), up(6)], 0, 10, 100).breached)
        self.assertFalse(compute_sla([], 0, 10, 100).breached)
        report = compute_sla([], 0, 10, 0, initial_up=False)
        self.assertEqual(report.uptime_pct, 0.0)
        self.assertFalse(report.breached)

    def test_single_second_window(self) -> None:
        report = compute_sla([down(3)], 3, 4, 50)
        self.assertEqual((report.downtime_s, report.uptime_pct), (1, 0.0))
        self.assertTrue(report.breached)

    def test_rejects_invalid_target(self) -> None:
        for target in [-1, 101, float("nan"), None, "99.9", False]:
            with self.subTest(target=target):
                with self.assertRaises(SlaWindowError):
                    compute_sla([], 0, 10, target)  # type: ignore[arg-type]


class TestRollingUptime(unittest.TestCase):
    EVENTS = [down(10), up(20), down(55), up(60)]

    def test_window_layout(self) -> None:
        reports = rolling_uptime(self.EVENTS, 0, 100, 30, 25, 80)
        self.assertEqual(
            [(r.window_start, r.window_end) for r in reports],
            [(0, 30), (25, 55), (50, 80)],
        )
        self.assertEqual([r.downtime_s for r in reports], [10, 0, 5])
        self.assertEqual([r.breached for r in reports], [True, False, False])

    def test_window_equal_to_range(self) -> None:
        reports = rolling_uptime(self.EVENTS, 0, 100, 100, 1, 90)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0], compute_sla(self.EVENTS, 0, 100, 90))

    def test_last_window_ends_exactly_at_end(self) -> None:
        reports = rolling_uptime([], 0, 10, 5, 5, 99)
        self.assertEqual([(r.window_start, r.window_end) for r in reports], [(0, 5), (5, 10)])

    def test_state_carries_into_later_windows(self) -> None:
        reports = rolling_uptime([down(5)], 0, 30, 10, 10, 50)
        self.assertEqual([r.downtime_s for r in reports], [5, 10, 10])

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = rolling_uptime(self.EVENTS, 0, 100, 20, 7, 95)
        self.assertEqual(first, rolling_uptime(list(reversed(self.EVENTS)), 0, 100, 20, 7, 95))

    def test_rejects_invalid_window_arguments(self) -> None:
        for window_s, step_s in [(0, 1), (10, 0), (101, 1), (10.0, 1), (10, True)]:
            with self.subTest(window_s=window_s, step_s=step_s):
                with self.assertRaises(SlaWindowError):
                    rolling_uptime([], 0, 100, window_s, step_s, 99)  # type: ignore[arg-type]

    def test_rejects_invalid_target(self) -> None:
        with self.assertRaises(SlaWindowError):
            rolling_uptime([], 0, 100, 10, 10, 150)


class TestBreachWindows(unittest.TestCase):
    def test_only_breached_windows_are_returned(self) -> None:
        events = [down(10), up(20), down(55), up(60)]
        breaches = breach_windows(events, 0, 100, 30, 25, 80)
        self.assertEqual([(r.window_start, r.window_end) for r in breaches], [(0, 30)])
        self.assertEqual(breaches[0].outages, (Outage(10, 20),))

    def test_no_breaches(self) -> None:
        self.assertEqual(breach_windows([], 0, 100, 10, 10, 99.99), ())

    def test_every_window_breaches_when_always_down(self) -> None:
        breaches = breach_windows([], 0, 40, 20, 10, 50, initial_up=False)
        self.assertEqual([r.window_start for r in breaches], [0, 10, 20])

    def test_rejects_malformed_events(self) -> None:
        with self.assertRaises(SlaWindowError):
            breach_windows([None], 0, 10, 5, 5, 99)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
