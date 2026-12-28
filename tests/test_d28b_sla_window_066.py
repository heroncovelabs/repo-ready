import dataclasses
import unittest

from repo_ready.d28b_sla_window_066 import (
    BreachWindow,
    RollingPoint,
    SlaWindowError,
    StatusEvent,
    compute_sla,
    rolling_uptime,
)


def down(at: float) -> StatusEvent:
    return StatusEvent(at, False)


def up(at: float) -> StatusEvent:
    return StatusEvent(at, True)


class TestComputeSla(unittest.TestCase):
    def test_single_outage(self) -> None:
        report = compute_sla([down(10), up(20)], start=0, end=100, target_pct=95)
        self.assertEqual(report.downtime_s, 10)
        self.assertEqual(report.uptime_s, 90)
        self.assertEqual(report.uptime_pct, 90)
        self.assertEqual(report.budget_s, 5)
        self.assertEqual(report.remaining_budget_s, -5)
        self.assertTrue(report.breached)
        self.assertEqual(report.breaches, (BreachWindow(10, 20),))
        self.assertEqual(report.breaches[0].duration_s, 10)

    def test_within_budget(self) -> None:
        report = compute_sla([down(10), up(12)], start=0, end=100, target_pct=95)
        self.assertEqual(report.remaining_budget_s, 3)
        self.assertFalse(report.breached)

    def test_exactly_on_budget_is_not_breached(self) -> None:
        report = compute_sla([down(0), up(5)], start=0, end=100, target_pct=95)
        self.assertEqual(report.remaining_budget_s, 0)
        self.assertFalse(report.breached)

    def test_empty_events_use_initial_state(self) -> None:
        healthy = compute_sla([], start=0, end=60, target_pct=99.9)
        self.assertEqual((healthy.uptime_pct, healthy.breaches), (100, ()))
        outage = compute_sla([], start=0, end=60, target_pct=99.9, initial_up=False)
        self.assertEqual(outage.uptime_pct, 0)
        self.assertEqual(outage.breaches, (BreachWindow(0, 60),))

    def test_events_outside_window_are_clipped(self) -> None:
        events = [down(-50), up(10), down(90), up(150)]
        report = compute_sla(events, start=0, end=100, target_pct=50)
        self.assertEqual(report.breaches, (BreachWindow(0, 10), BreachWindow(90, 100)))
        self.assertEqual(report.downtime_s, 20)

    def test_events_at_boundaries(self) -> None:
        report = compute_sla([down(0), up(100)], start=0, end=100, target_pct=0)
        self.assertEqual(report.breaches, (BreachWindow(0, 100),))
        self.assertEqual(report.budget_s, 100)
        self.assertFalse(report.breached)
        recovered = compute_sla([up(0)], start=0, end=10, target_pct=100, initial_up=False)
        self.assertEqual(recovered.breaches, ())
        self.assertEqual(recovered.budget_s, 0)

    def test_repeated_states_merge(self) -> None:
        events = [down(10), down(15), up(20), up(25)]
        report = compute_sla(events, start=0, end=100, target_pct=90)
        self.assertEqual(report.breaches, (BreachWindow(10, 20),))

    def test_unordered_input_is_deterministic(self) -> None:
        events = [up(40), down(30), up(20), down(10)]
        report = compute_sla(events, start=0, end=100, target_pct=90)
        self.assertEqual(report, compute_sla(list(reversed(events)), start=0, end=100, target_pct=90))
        self.assertEqual(report.breaches, (BreachWindow(10, 20), BreachWindow(30, 40)))

    def test_identical_duplicate_events_allowed(self) -> None:
        report = compute_sla([down(5), down(5), up(6)], start=0, end=10, target_pct=90)
        self.assertEqual(report.downtime_s, 1)

    def test_float_times_and_values(self) -> None:
        report = compute_sla([down(0.5), up(1.5)], start=0.0, end=4.0, target_pct=75)
        self.assertEqual(report.uptime_pct, 75.0)
        self.assertIsInstance(report.start, float)

    def test_report_is_frozen(self) -> None:
        report = compute_sla([], start=0, end=1, target_pct=99)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.downtime_s = 1  # type: ignore[misc]


class TestRollingUptime(unittest.TestCase):
    def test_windows(self) -> None:
        points = rolling_uptime([down(10), up(20)], start=0, end=40, window_s=20, step_s=10)
        self.assertEqual(
            points,
            (
                RollingPoint(0, 20, 50),
                RollingPoint(10, 30, 50),
                RollingPoint(20, 40, 100),
            ),
        )

    def test_window_larger_than_interval_is_empty(self) -> None:
        self.assertEqual(rolling_uptime([], start=0, end=10, window_s=11, step_s=1), ())

    def test_window_equal_to_interval(self) -> None:
        points = rolling_uptime([], start=0, end=10, window_s=10, step_s=3, initial_up=False)
        self.assertEqual(points, (RollingPoint(0, 10, 0),))

    def test_partial_trailing_window_dropped(self) -> None:
        points = rolling_uptime([], start=0, end=10, window_s=4, step_s=4)
        self.assertEqual([p.start for p in points], [0, 4])

    def test_outage_before_start_carries_over(self) -> None:
        points = rolling_uptime([down(-5), up(5)], start=0, end=20, window_s=10, step_s=10)
        self.assertEqual([p.uptime_pct for p in points], [50, 100])


class TestValidation(unittest.TestCase):
    def assert_invalid(self, message: str, func, *args, **kwargs) -> None:
        with self.assertRaises(SlaWindowError) as ctx:
            func(*args, **kwargs)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_event_fields(self) -> None:
        self.assert_invalid("event time must be a real number", StatusEvent, "1", True)
        self.assert_invalid("event time must be a real number", StatusEvent, True, True)
        self.assert_invalid("event time must be finite", StatusEvent, float("nan"), True)
        self.assert_invalid("event time must be finite", StatusEvent, float("inf"), True)
        self.assert_invalid("event up flag must be a bool", StatusEvent, 1, 1)

    def test_interval(self) -> None:
        self.assert_invalid(
            "start must be earlier than end", compute_sla, [], start=5, end=5, target_pct=99
        )
        self.assert_invalid(
            "start must be earlier than end", compute_sla, [], start=6, end=5, target_pct=99
        )
        self.assert_invalid(
            "end must be finite", compute_sla, [], start=0, end=float("inf"), target_pct=99
        )
        self.assert_invalid(
            "start must be a real number", compute_sla, [], start=None, end=1, target_pct=99
        )

    def test_target(self) -> None:
        for bad in (-0.1, 100.1):
            self.assert_invalid(
                "target_pct must be between 0 and 100",
                compute_sla,
                [],
                start=0,
                end=1,
                target_pct=bad,
            )
        self.assert_invalid(
            "target_pct must be a real number", compute_sla, [], start=0, end=1, target_pct="99"
        )

    def test_events_container(self) -> None:
        message = "events must be a sequence of StatusEvent"
        for bad in (None, "up", {up(1)}, [(1, True)]):
            self.assert_invalid(message, compute_sla, bad, start=0, end=1, target_pct=99)
            self.assert_invalid(message, rolling_uptime, bad, start=0, end=1, window_s=1, step_s=1)

    def test_conflicting_events(self) -> None:
        self.assert_invalid(
            "conflicting events at the same time",
            compute_sla,
            [up(3), down(3)],
            start=0,
            end=10,
            target_pct=99,
        )

    def test_initial_up(self) -> None:
        self.assert_invalid(
            "initial_up must be a bool", compute_sla, [], start=0, end=1, target_pct=99, initial_up=1
        )
        self.assert_invalid(
            "initial_up must be a bool",
            rolling_uptime,
            [],
            start=0,
            end=1,
            window_s=1,
            step_s=1,
            initial_up=None,
        )

    def test_rolling_sizes(self) -> None:
        for field in ("window_s", "step_s"):
            for bad in (0, -1):
                kwargs = {"window_s": 1, "step_s": 1, field: bad}
                self.assert_invalid(
                    f"{field} must be positive", rolling_uptime, [], start=0, end=1, **kwargs
                )
        self.assert_invalid(
            "step_s must be finite",
            rolling_uptime,
            [],
            start=0,
            end=1,
            window_s=1,
            step_s=float("nan"),
        )


if __name__ == "__main__":
    unittest.main()
