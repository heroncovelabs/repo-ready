import dataclasses
import math
import unittest

from repo_ready.d28b_sla_window_106 import (
    Interval,
    RollingSlaReport,
    SlaReport,
    StatusEvent,
    compute_sla,
    rolling_sla,
)


def down(ts: float) -> StatusEvent:
    return StatusEvent(ts, False)


def up(ts: float) -> StatusEvent:
    return StatusEvent(ts, True)


class TestComputeSla(unittest.TestCase):
    def test_single_outage(self) -> None:
        report = compute_sla([down(10), up(15)], start=0, end=100, target_pct=99)
        self.assertEqual(
            report,
            SlaReport(
                window=Interval(0, 100),
                target_pct=99.0,
                uptime_s=95.0,
                downtime_s=5.0,
                uptime_pct=95.0,
                budget_s=1.0,
                remaining_budget_s=-4.0,
                breached=True,
                outages=(Interval(10, 15),),
            ),
        )

    def test_within_budget(self) -> None:
        report = compute_sla([down(10), up(11)], start=0, end=100, target_pct=98)
        self.assertEqual(report.downtime_s, 1.0)
        self.assertEqual(report.remaining_budget_s, 1.0)
        self.assertFalse(report.breached)

    def test_downtime_equal_to_budget_is_not_breach(self) -> None:
        report = compute_sla([down(10), up(12)], start=0, end=100, target_pct=98)
        self.assertEqual(report.remaining_budget_s, 0.0)
        self.assertFalse(report.breached)

    def test_empty_events_use_initial_state(self) -> None:
        healthy = compute_sla([], start=0, end=60, target_pct=99.9)
        self.assertEqual((healthy.uptime_pct, healthy.outages), (100.0, ()))
        outage = compute_sla([], start=0, end=60, target_pct=0, initial_up=False)
        self.assertEqual(outage.uptime_pct, 0.0)
        self.assertEqual(outage.outages, (Interval(0, 60),))
        self.assertFalse(outage.breached)

    def test_events_are_clipped_to_window(self) -> None:
        events = [down(-50), up(5), down(90), up(200)]
        report = compute_sla(events, start=0, end=100, target_pct=50)
        self.assertEqual(report.outages, (Interval(0, 5), Interval(90, 100)))
        self.assertEqual(report.downtime_s, 15.0)

    def test_events_on_window_boundaries(self) -> None:
        report = compute_sla([down(0), up(100)], start=0, end=100, target_pct=50)
        self.assertEqual(report.outages, (Interval(0, 100),))
        after = compute_sla([down(100)], start=0, end=100, target_pct=50)
        self.assertEqual(after.outages, ())

    def test_event_before_window_overrides_initial_state(self) -> None:
        report = compute_sla([up(-1)], start=0, end=10, target_pct=90, initial_up=False)
        self.assertEqual(report.downtime_s, 0.0)

    def test_repeated_states_merge(self) -> None:
        events = [down(10), down(12), up(20), up(25)]
        report = compute_sla(events, start=0, end=100, target_pct=90)
        self.assertEqual(report.outages, (Interval(10, 20),))

    def test_input_order_and_duplicates_do_not_matter(self) -> None:
        events = [down(10), up(15), down(40), up(42)]
        expected = compute_sla(events, start=0, end=50, target_pct=90)
        shuffled = [events[3], events[0], events[2], events[1], events[0]]
        self.assertEqual(compute_sla(shuffled, start=0, end=50, target_pct=90), expected)
        self.assertEqual(compute_sla(tuple(events), start=0, end=50, target_pct=90), expected)

    def test_float_timestamps(self) -> None:
        report = compute_sla([down(0.5), up(1.5)], start=0, end=4, target_pct=75)
        self.assertEqual(report.uptime_pct, 75.0)
        self.assertFalse(report.breached)

    def test_target_bounds(self) -> None:
        perfect = compute_sla([down(1), up(2)], start=0, end=10, target_pct=100)
        self.assertEqual(perfect.budget_s, 0.0)
        self.assertTrue(perfect.breached)
        lax = compute_sla([], start=0, end=10, target_pct=0, initial_up=False)
        self.assertEqual(lax.budget_s, 10.0)
        self.assertFalse(lax.breached)

    def test_result_is_frozen(self) -> None:
        report = compute_sla([], start=0, end=1, target_pct=99)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.breached = True  # type: ignore[misc]


class TestRollingSla(unittest.TestCase):
    def test_overlapping_breaches_merge(self) -> None:
        result = rolling_sla(
            [down(10), up(15)], start=0, end=40, window_s=20, step_s=10, target_pct=80
        )
        self.assertIsInstance(result, RollingSlaReport)
        self.assertEqual(
            [(r.window, r.downtime_s, r.breached) for r in result.reports],
            [
                (Interval(0, 20), 5.0, True),
                (Interval(10, 30), 5.0, True),
                (Interval(20, 40), 0.0, False),
            ],
        )
        self.assertEqual(result.breach_windows, (Interval(0, 30),))

    def test_separate_breaches(self) -> None:
        events = [down(2), up(7), down(32), up(37)]
        result = rolling_sla(events, start=0, end=40, window_s=10, step_s=10, target_pct=80)
        self.assertEqual([r.breached for r in result.reports], [True, False, False, True])
        self.assertEqual(result.breach_windows, (Interval(0, 10), Interval(30, 40)))

    def test_touching_breaches_merge(self) -> None:
        events = [down(5), up(15)]
        result = rolling_sla(events, start=0, end=20, window_s=10, step_s=10, target_pct=60)
        self.assertEqual(result.breach_windows, (Interval(0, 20),))

    def test_partial_trailing_window_is_skipped(self) -> None:
        result = rolling_sla([], start=0, end=25, window_s=10, step_s=10, target_pct=99)
        self.assertEqual([r.window for r in result.reports], [Interval(0, 10), Interval(10, 20)])
        self.assertEqual(result.breach_windows, ())

    def test_window_equal_to_range(self) -> None:
        result = rolling_sla([down(1)], start=0, end=10, window_s=10, step_s=3, target_pct=50)
        self.assertEqual(len(result.reports), 1)
        self.assertEqual(result.reports[0].downtime_s, 9.0)
        self.assertEqual(result.breach_windows, (Interval(0, 10),))

    def test_matches_compute_sla(self) -> None:
        events = [down(3), up(8), down(21), up(22)]
        result = rolling_sla(events, start=0, end=30, window_s=15, step_s=5, target_pct=90)
        for report in result.reports:
            single = compute_sla(
                events, start=report.window.start, end=report.window.end, target_pct=90
            )
            self.assertEqual(report, single)

    def test_deterministic(self) -> None:
        events = [down(3), up(8), down(21), up(22)]
        kwargs = dict(start=0, end=30, window_s=10, step_s=5, target_pct=90)
        self.assertEqual(
            rolling_sla(events, **kwargs), rolling_sla(list(reversed(events)), **kwargs)
        )


class TestValidation(unittest.TestCase):
    def test_status_event_validation(self) -> None:
        for bad in ("1", None, True):
            with self.assertRaises(TypeError):
                StatusEvent(bad, True)  # type: ignore[arg-type]
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                StatusEvent(bad, True)
        with self.assertRaises(TypeError):
            StatusEvent(1, 1)  # type: ignore[arg-type]

    def test_interval_validation(self) -> None:
        with self.assertRaises(ValueError):
            Interval(5, 4)
        with self.assertRaises(TypeError):
            Interval("0", 1)  # type: ignore[arg-type]
        self.assertEqual(Interval(3, 3).duration_s, 0)

    def test_events_container_and_items(self) -> None:
        for bad in ("down", b"x", None, {down(1)}):
            with self.assertRaises(TypeError):
                compute_sla(bad, start=0, end=10, target_pct=99)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_sla([(1, False)], start=0, end=10, target_pct=99)  # type: ignore[list-item]

    def test_conflicting_events_at_same_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "conflicting"):
            compute_sla([down(5), up(5)], start=0, end=10, target_pct=99)

    def test_window_bounds(self) -> None:
        for start, end in ((10, 10), (10, 0)):
            with self.assertRaises(ValueError):
                compute_sla([], start=start, end=end, target_pct=99)
        with self.assertRaises(ValueError):
            compute_sla([], start=0, end=math.inf, target_pct=99)
        with self.assertRaises(TypeError):
            compute_sla([], start=False, end=10, target_pct=99)

    def test_target_pct(self) -> None:
        for bad in (-0.1, 100.1, math.nan):
            with self.assertRaises(ValueError):
                compute_sla([], start=0, end=10, target_pct=bad)
        with self.assertRaises(TypeError):
            compute_sla([], start=0, end=10, target_pct="99")  # type: ignore[arg-type]

    def test_initial_up_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            compute_sla([], start=0, end=10, target_pct=99, initial_up=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rolling_sla(
                [], start=0, end=10, window_s=5, step_s=5, target_pct=99, initial_up=None  # type: ignore[arg-type]
            )

    def test_rolling_parameters(self) -> None:
        base = dict(start=0, end=10, target_pct=99)
        for window_s, step_s in ((0, 1), (-1, 1), (5, 0), (5, -2), (11, 1)):
            with self.assertRaises(ValueError):
                rolling_sla([], window_s=window_s, step_s=step_s, **base)
        with self.assertRaises(TypeError):
            rolling_sla([], window_s="5", step_s=1, **base)  # type: ignore[arg-type]

    def test_error_messages_do_not_echo_values(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            compute_sla("hunter2", start=0, end=10, target_pct=99)  # type: ignore[arg-type]
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
