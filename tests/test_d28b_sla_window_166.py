import dataclasses
import unittest

from repo_ready.d28b_sla_window_166 import (
    BreachWindow,
    SlaWindowError,
    StatusEvent,
    UptimeSample,
    compute_sla,
    rolling_uptime,
)


def ev(timestamp: int, up: bool) -> StatusEvent:
    return StatusEvent(timestamp, up)


class TestComputeSla(unittest.TestCase):
    def test_no_events_all_up(self) -> None:
        report = compute_sla([], 0, 1000, 99.9)
        self.assertEqual(report.uptime_seconds, 1000)
        self.assertEqual(report.downtime_seconds, 0)
        self.assertEqual(report.uptime_percent, 100.0)
        self.assertAlmostEqual(report.allowed_downtime_seconds, 1.0)
        self.assertAlmostEqual(report.remaining_budget_seconds, 1.0)
        self.assertFalse(report.breached)
        self.assertEqual(report.breach_windows, ())

    def test_no_events_initially_down(self) -> None:
        report = compute_sla([], 0, 100, 50, initial_up=False)
        self.assertEqual(report.downtime_seconds, 100)
        self.assertEqual(report.uptime_percent, 0.0)
        self.assertTrue(report.breached)
        self.assertEqual(report.breach_windows, (BreachWindow(0, 100),))

    def test_single_outage(self) -> None:
        report = compute_sla([ev(100, False), ev(130, True)], 0, 1000, 99.0)
        self.assertEqual(report.downtime_seconds, 30)
        self.assertEqual(report.uptime_seconds, 970)
        self.assertAlmostEqual(report.uptime_percent, 97.0)
        self.assertAlmostEqual(report.allowed_downtime_seconds, 10.0)
        self.assertAlmostEqual(report.remaining_budget_seconds, -20.0)
        self.assertTrue(report.breached)
        self.assertEqual(report.breach_windows, (BreachWindow(100, 130),))
        self.assertEqual(report.breach_windows[0].duration, 30)

    def test_within_budget(self) -> None:
        report = compute_sla([ev(10, False), ev(15, True)], 0, 1000, 99.0)
        self.assertFalse(report.breached)
        self.assertAlmostEqual(report.remaining_budget_seconds, 5.0)

    def test_downtime_exactly_at_budget_is_not_breach(self) -> None:
        report = compute_sla([ev(0, False), ev(10, True)], 0, 100, 90)
        self.assertEqual(report.downtime_seconds, 10)
        self.assertFalse(report.breached)
        self.assertEqual(report.remaining_budget_seconds, 0.0)

    def test_outages_clipped_to_window(self) -> None:
        events = [ev(50, False), ev(120, True), ev(180, False), ev(260, True)]
        report = compute_sla(events, 100, 200, 0)
        self.assertEqual(report.breach_windows, (BreachWindow(100, 120), BreachWindow(180, 200)))
        self.assertEqual(report.downtime_seconds, 40)
        self.assertFalse(report.breached)

    def test_events_outside_window_set_state(self) -> None:
        self.assertEqual(compute_sla([ev(5, False)], 10, 20, 0).downtime_seconds, 10)
        self.assertEqual(
            compute_sla([ev(5, True)], 10, 20, 0, initial_up=False).downtime_seconds, 0
        )
        self.assertEqual(compute_sla([ev(20, False)], 10, 20, 0).downtime_seconds, 0)

    def test_repeated_states_merge(self) -> None:
        events = [ev(10, False), ev(20, False), ev(30, True), ev(40, True)]
        report = compute_sla(events, 0, 100, 0)
        self.assertEqual(report.breach_windows, (BreachWindow(10, 30),))

    def test_open_outage_runs_to_window_end(self) -> None:
        report = compute_sla([ev(90, False)], 0, 100, 0)
        self.assertEqual(report.breach_windows, (BreachWindow(90, 100),))

    def test_input_order_does_not_matter(self) -> None:
        events = [ev(10, False), ev(20, True), ev(50, False), ev(70, True)]
        forward = compute_sla(events, 0, 100, 95)
        self.assertEqual(forward, compute_sla(list(reversed(events)), 0, 100, 95))
        self.assertEqual(forward, compute_sla(iter(events), 0, 100, 95))

    def test_duplicate_identical_events_allowed(self) -> None:
        report = compute_sla([ev(10, False), ev(10, False), ev(20, True)], 0, 100, 0)
        self.assertEqual(report.downtime_seconds, 10)

    def test_target_bounds(self) -> None:
        self.assertEqual(compute_sla([], 0, 100, 0).allowed_downtime_seconds, 100.0)
        full = compute_sla([ev(1, False), ev(2, True)], 0, 100, 100)
        self.assertEqual(full.allowed_downtime_seconds, 0.0)
        self.assertTrue(full.breached)
        self.assertIsInstance(compute_sla([], 0, 100, 99).target_percent, float)

    def test_report_is_frozen(self) -> None:
        report = compute_sla([], 0, 10, 99)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.breached = True  # type: ignore[misc]


class TestRollingUptime(unittest.TestCase):
    def test_sliding_windows(self) -> None:
        events = [ev(10, False), ev(20, True)]
        samples = rolling_uptime(events, 0, 40, 20, 10)
        self.assertEqual(
            samples,
            (
                UptimeSample(0, 20, 50.0),
                UptimeSample(10, 30, 50.0),
                UptimeSample(20, 40, 100.0),
            ),
        )

    def test_partial_trailing_window_omitted(self) -> None:
        samples = rolling_uptime([], 0, 25, 10, 10)
        self.assertEqual([(s.window_start, s.window_end) for s in samples], [(0, 10), (10, 20)])

    def test_window_equal_to_range(self) -> None:
        self.assertEqual(rolling_uptime([], 5, 15, 10, 3), (UptimeSample(5, 15, 100.0),))

    def test_initially_down(self) -> None:
        samples = rolling_uptime([ev(10, True)], 0, 20, 10, 5, initial_up=False)
        self.assertEqual([s.uptime_percent for s in samples], [0.0, 50.0, 100.0])

    def test_deterministic(self) -> None:
        events = [ev(30, True), ev(5, False)]
        self.assertEqual(
            rolling_uptime(events, 0, 60, 20, 7), rolling_uptime(events[::-1], 0, 60, 20, 7)
        )

    def test_invalid_parameters(self) -> None:
        cases = [
            ((0, 10, 0, 1), "window_seconds must be a positive int"),
            ((0, 10, 5, 0), "step_seconds must be a positive int"),
            ((0, 10, 5, -1), "step_seconds must be a positive int"),
            ((0, 10, 5.0, 1), "window_seconds must be a positive int"),
            ((0, 10, True, 1), "window_seconds must be a positive int"),
            ((0, 10, 11, 1), "window_seconds must not exceed end - start"),
            ((10, 10, 1, 1), "window end must be greater than window start"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                with self.assertRaises(SlaWindowError) as ctx:
                    rolling_uptime([], *args)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestValidation(unittest.TestCase):
    def assert_error(self, message: str, func, *args, **kwargs) -> None:
        with self.assertRaises(SlaWindowError) as ctx:
            func(*args, **kwargs)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_event_fields(self) -> None:
        self.assert_error("timestamp must be an int", StatusEvent, 1.5, True)
        self.assert_error("timestamp must be an int", StatusEvent, "1", True)
        self.assert_error("timestamp must be an int", StatusEvent, True, True)
        self.assert_error("timestamp must be non-negative", StatusEvent, -1, True)
        self.assert_error("up must be a bool", StatusEvent, 1, 1)
        self.assert_error("up must be a bool", StatusEvent, 1, None)

    def test_events_container(self) -> None:
        message = "events must be an iterable of StatusEvent"
        self.assert_error(message, compute_sla, None, 0, 10, 99)
        self.assert_error(message, compute_sla, "up", 0, 10, 99)
        self.assert_error(
            "events must contain only StatusEvent instances",
            compute_sla,
            [(1, True)],
            0,
            10,
            99,
        )

    def test_conflicting_duplicate_timestamps(self) -> None:
        self.assert_error(
            "conflicting states at timestamp 5",
            compute_sla,
            [ev(5, False), ev(5, True)],
            0,
            10,
            99,
        )

    def test_window_bounds(self) -> None:
        self.assert_error("window end must be greater than window start", compute_sla, [], 5, 5, 99)
        self.assert_error("window end must be greater than window start", compute_sla, [], 6, 5, 99)
        self.assert_error("window start must be non-negative", compute_sla, [], -1, 5, 99)
        self.assert_error("window end must be an int", compute_sla, [], 0, 5.0, 99)

    def test_target_percent(self) -> None:
        for bad in (-0.1, 100.1, float("nan"), float("inf")):
            with self.subTest(target=bad):
                self.assert_error(
                    "target_percent must be between 0 and 100", compute_sla, [], 0, 10, bad
                )
        for bad in (True, "99", None):
            with self.subTest(target=bad):
                self.assert_error("target_percent must be a number", compute_sla, [], 0, 10, bad)

    def test_initial_up(self) -> None:
        self.assert_error("initial_up must be a bool", compute_sla, [], 0, 10, 99, initial_up=1)
        self.assert_error(
            "initial_up must be a bool", rolling_uptime, [], 0, 10, 5, 5, initial_up=None
        )


if __name__ == "__main__":
    unittest.main()
