import dataclasses
import unittest

from repo_ready.d28b_sla_window_096 import (
    Outage,
    SlaReport,
    SlaWindowError,
    StatusEvent,
    breach_windows,
    compute_sla,
    downtime_budget,
    rolling_sla,
)

# Down for [100, 130) and [500, 520): 50 seconds of downtime in [0, 1000).
EVENTS = [
    StatusEvent(0, True),
    StatusEvent(100, False),
    StatusEvent(130, True),
    StatusEvent(500, False),
    StatusEvent(520, True),
]


class TestDowntimeBudget(unittest.TestCase):
    def test_budget_scales_with_target(self) -> None:
        self.assertEqual(downtime_budget(1000, 99), 10.0)
        self.assertEqual(downtime_budget(86400, 99.5), 432.0)

    def test_boundary_targets(self) -> None:
        self.assertEqual(downtime_budget(1000, 100), 0.0)
        self.assertEqual(downtime_budget(1000, 0), 1000.0)

    def test_rejects_invalid_inputs(self) -> None:
        for total, target in ((0, 99), (-1, 99), (1.5, 99), (True, 99), (10, -0.1), (10, 100.1), (10, "99")):
            with self.subTest(total=total, target=target), self.assertRaises(SlaWindowError):
                downtime_budget(total, target)


class TestComputeSla(unittest.TestCase):
    def test_happy_path(self) -> None:
        report = compute_sla(EVENTS, 0, 1000, 99)
        self.assertIsInstance(report, SlaReport)
        self.assertEqual(report.total_s, 1000)
        self.assertEqual(report.downtime_s, 50)
        self.assertEqual(report.uptime_pct, 95.0)
        self.assertEqual(report.budget_s, 10.0)
        self.assertEqual(report.budget_remaining_s, -40.0)
        self.assertTrue(report.breached)
        self.assertEqual(report.outages, (Outage(100, 130), Outage(500, 520)))
        self.assertEqual([outage.duration_s for outage in report.outages], [30, 20])

    def test_within_budget(self) -> None:
        report = compute_sla(EVENTS, 0, 1000, 90)
        self.assertEqual(report.budget_s, 100.0)
        self.assertEqual(report.budget_remaining_s, 50.0)
        self.assertFalse(report.breached)

    def test_downtime_equal_to_budget_is_not_a_breach(self) -> None:
        report = compute_sla(EVENTS, 0, 1000, 95)
        self.assertEqual(report.budget_remaining_s, 0.0)
        self.assertFalse(report.breached)

    def test_empty_events_use_initial_state(self) -> None:
        up = compute_sla([], 0, 60, 99.9)
        self.assertEqual((up.downtime_s, up.uptime_pct, up.outages), (0, 100.0, ()))
        down = compute_sla([], 0, 60, 99.9, initial_up=False)
        self.assertEqual((down.downtime_s, down.uptime_pct), (60, 0.0))
        self.assertEqual(down.outages, (Outage(0, 60),))
        self.assertTrue(down.breached)

    def test_outages_are_clipped_to_window(self) -> None:
        report = compute_sla(EVENTS, 110, 510, 99)
        self.assertEqual(report.outages, (Outage(110, 130), Outage(500, 510)))
        self.assertEqual(report.downtime_s, 30)

    def test_window_boundaries_are_half_open(self) -> None:
        starts_down = compute_sla(EVENTS, 100, 130, 99)
        self.assertEqual(starts_down.outages, (Outage(100, 130),))
        ends_on_down = compute_sla(EVENTS, 0, 100, 99)
        self.assertEqual(ends_on_down.outages, ())
        self.assertEqual(ends_on_down.uptime_pct, 100.0)

    def test_events_before_window_set_initial_state(self) -> None:
        report = compute_sla([StatusEvent(-50, False)], 0, 10, 99, initial_up=True)
        self.assertEqual(report.outages, (Outage(0, 10),))

    def test_repeated_states_merge_into_one_outage(self) -> None:
        events = [StatusEvent(10, False), StatusEvent(20, False), StatusEvent(30, True), StatusEvent(40, True)]
        self.assertEqual(compute_sla(events, 0, 100, 99).outages, (Outage(10, 30),))

    def test_input_order_does_not_matter(self) -> None:
        shuffled = [EVENTS[3], EVENTS[0], EVENTS[4], EVENTS[2], EVENTS[1]]
        self.assertEqual(compute_sla(shuffled, 0, 1000, 99), compute_sla(EVENTS, 0, 1000, 99))
        self.assertEqual(compute_sla(tuple(EVENTS), 0, 1000, 99), compute_sla(EVENTS, 0, 1000, 99))

    def test_identical_duplicate_events_are_allowed(self) -> None:
        report = compute_sla(EVENTS + [StatusEvent(100, False)], 0, 1000, 99)
        self.assertEqual(report.downtime_s, 50)

    def test_single_second_window(self) -> None:
        report = compute_sla([StatusEvent(5, False)], 5, 6, 100)
        self.assertEqual((report.downtime_s, report.uptime_pct, report.breached), (1, 0.0, True))

    def test_reports_are_frozen(self) -> None:
        report = compute_sla(EVENTS, 0, 1000, 99)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.downtime_s = 0  # type: ignore[misc]

    def test_rejects_malformed_events(self) -> None:
        cases = [
            None,
            "up",
            {StatusEvent(0, True)},
            [{"at": 0, "up": True}],
            [StatusEvent(0, True), StatusEvent(0, False)],
        ]
        for events in cases:
            with self.subTest(events=events), self.assertRaises(SlaWindowError):
                compute_sla(events, 0, 10, 99)  # type: ignore[arg-type]

    def test_rejects_invalid_window_and_target(self) -> None:
        cases = [
            {"window_start": 10, "window_end": 10},
            {"window_start": 10, "window_end": 5},
            {"window_start": 0.0},
            {"window_end": True},
            {"target_pct": float("nan")},
            {"target_pct": float("inf")},
            {"target_pct": 101},
            {"target_pct": False},
            {"initial_up": 1},
        ]
        for overrides in cases:
            kwargs = {"window_start": 0, "window_end": 10, "target_pct": 99, **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(SlaWindowError):
                compute_sla(EVENTS, **kwargs)

    def test_status_event_validation(self) -> None:
        for at, up in ((1.0, True), (True, True), ("1", True), (1, 1), (1, "up"), (1, None)):
            with self.subTest(at=at, up=up), self.assertRaises(SlaWindowError):
                StatusEvent(at, up)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SlaWindowError, ValueError))


class TestRollingSla(unittest.TestCase):
    def test_windows_step_across_range(self) -> None:
        reports = rolling_sla(EVENTS, 0, 1000, 200, 100, 90)
        self.assertEqual(
            [(r.window_start, r.window_end) for r in reports],
            [(start, start + 200) for start in range(0, 801, 100)],
        )
        self.assertEqual([r.downtime_s for r in reports], [30, 30, 0, 0, 20, 20, 0, 0, 0])

    def test_partial_trailing_window_is_dropped(self) -> None:
        reports = rolling_sla(EVENTS, 0, 250, 100, 100, 99)
        self.assertEqual([r.window_start for r in reports], [0, 100])

    def test_range_shorter_than_window_is_empty(self) -> None:
        self.assertEqual(rolling_sla(EVENTS, 0, 50, 100, 10, 99), ())

    def test_window_equal_to_range(self) -> None:
        reports = rolling_sla(EVENTS, 0, 1000, 1000, 1, 99)
        self.assertEqual(reports, (compute_sla(EVENTS, 0, 1000, 99),))

    def test_empty_events(self) -> None:
        reports = rolling_sla([], 0, 30, 10, 10, 99)
        self.assertEqual([r.uptime_pct for r in reports], [100.0, 100.0, 100.0])

    def test_rejects_invalid_inputs(self) -> None:
        cases = [
            {"window_s": 0},
            {"window_s": -10},
            {"window_s": 10.0},
            {"step_s": 0},
            {"step_s": True},
            {"start": 100, "end": 100},
            {"target_pct": 200},
            {"events": [object()]},
        ]
        for overrides in cases:
            kwargs = {"events": EVENTS, "start": 0, "end": 100, "window_s": 10, "step_s": 10, "target_pct": 99}
            kwargs.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(SlaWindowError):
                rolling_sla(**kwargs)


class TestBreachWindows(unittest.TestCase):
    def test_returns_only_breached_windows(self) -> None:
        breaches = breach_windows(EVENTS, 0, 1000, 200, 100, 95)
        self.assertEqual([(b.window_start, b.downtime_s) for b in breaches], [(0, 30), (100, 30), (400, 20), (500, 20)])
        self.assertTrue(all(b.breached for b in breaches))

    def test_no_breaches(self) -> None:
        self.assertEqual(breach_windows(EVENTS, 0, 1000, 1000, 1000, 95), ())
        self.assertEqual(breach_windows([], 0, 100, 10, 10, 100), ())

    def test_initial_down_state(self) -> None:
        breaches = breach_windows([StatusEvent(15, True)], 0, 30, 10, 10, 99, initial_up=False)
        self.assertEqual([(b.window_start, b.downtime_s) for b in breaches], [(0, 10), (10, 5)])

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(SlaWindowError):
            breach_windows(EVENTS, 0, 100, 10, 10, 99, initial_up=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
