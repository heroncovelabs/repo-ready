import dataclasses
import unittest

from repo_ready.d28b_sla_window_046 import (
    BreachWindow,
    Interval,
    StatusEvent,
    WindowUptime,
    breach_windows,
    downtime_budget_s,
    downtime_intervals,
    parse_status_events,
    remaining_downtime_budget_s,
    rolling_uptime,
    uptime_percentage,
)


def ev(ts: object, status: object = "up") -> dict:
    return {"timestamp": ts, "status": status}


OUTAGE = [ev(0, "up"), ev(100, "down"), ev(160, "up")]


class TestParseStatusEvents(unittest.TestCase):
    def test_sorts_by_timestamp_and_converts_status(self):
        parsed = parse_status_events([ev(50, "down"), ev(0, "up")])
        self.assertEqual(
            parsed,
            (StatusEvent(0.0, True), StatusEvent(50.0, False)),
        )

    def test_empty_sequence_gives_empty_tuple(self):
        self.assertEqual(parse_status_events([]), ())

    def test_exact_duplicates_are_collapsed(self):
        parsed = parse_status_events([ev(5, "down"), ev(5, "down")])
        self.assertEqual(parsed, (StatusEvent(5.0, False),))

    def test_conflicting_same_timestamp_raises(self):
        with self.assertRaises(ValueError):
            parse_status_events([ev(5, "up"), ev(5, "down")])

    def test_rejects_non_sequence(self):
        with self.assertRaises(TypeError):
            parse_status_events("abc")
        with self.assertRaises(TypeError):
            parse_status_events(None)

    def test_rejects_non_mapping_event(self):
        with self.assertRaises(TypeError):
            parse_status_events([("0", "up")])

    def test_missing_keys_raise(self):
        with self.assertRaises(ValueError):
            parse_status_events([{"timestamp": 0}])
        with self.assertRaises(ValueError):
            parse_status_events([{"status": "up"}])

    def test_invalid_status_raises(self):
        for bad in ("UP", "degraded", None, 1, True):
            with self.subTest(status=bad):
                with self.assertRaises(ValueError):
                    parse_status_events([ev(0, bad)])

    def test_invalid_timestamp_raises(self):
        for bad in (True, "10", None, float("nan"), float("inf")):
            with self.subTest(timestamp=bad):
                with self.assertRaises((TypeError, ValueError)):
                    parse_status_events([ev(bad, "up")])

    def test_error_messages_do_not_echo_values(self):
        with self.assertRaises(ValueError) as ctx:
            parse_status_events([ev(0, "secret-value-xyz")])
        self.assertNotIn("secret-value-xyz", str(ctx.exception))


class TestDowntimeIntervals(unittest.TestCase):
    def test_single_outage_inside_window(self):
        self.assertEqual(
            downtime_intervals(OUTAGE, 0, 200),
            (Interval(100.0, 160.0),),
        )

    def test_outage_is_clipped_to_window(self):
        self.assertEqual(
            downtime_intervals(OUTAGE, 120, 140),
            (Interval(120.0, 140.0),),
        )

    def test_open_outage_runs_to_window_end(self):
        events = [ev(10, "down")]
        self.assertEqual(
            downtime_intervals(events, 0, 50),
            (Interval(10.0, 50.0),),
        )

    def test_no_events_means_no_downtime(self):
        self.assertEqual(downtime_intervals([], 0, 100), ())

    def test_window_before_outage_has_no_intervals(self):
        self.assertEqual(downtime_intervals(OUTAGE, 0, 100), ())

    def test_repeated_down_events_do_not_restart_outage(self):
        events = [ev(10, "down"), ev(20, "down"), ev(30, "up")]
        self.assertEqual(
            downtime_intervals(events, 0, 100),
            (Interval(10.0, 30.0),),
        )

    def test_ordering_of_input_does_not_matter(self):
        shuffled = [OUTAGE[2], OUTAGE[0], OUTAGE[1]]
        self.assertEqual(
            downtime_intervals(shuffled, 0, 200),
            downtime_intervals(OUTAGE, 0, 200),
        )

    def test_invalid_window_raises(self):
        with self.assertRaises(ValueError):
            downtime_intervals(OUTAGE, 50, 50)
        with self.assertRaises(ValueError):
            downtime_intervals(OUTAGE, 50, 10)
        with self.assertRaises(TypeError):
            downtime_intervals(OUTAGE, "0", 10)


class TestUptimePercentage(unittest.TestCase):
    def test_no_events_is_fully_up(self):
        self.assertEqual(uptime_percentage([], 0, 1000), 100.0)

    def test_partial_outage(self):
        # 60s down out of 200s -> 70%
        self.assertAlmostEqual(uptime_percentage(OUTAGE, 0, 200), 70.0)

    def test_fully_down(self):
        self.assertEqual(uptime_percentage([ev(0, "down")], 0, 100), 0.0)

    def test_window_entirely_inside_outage(self):
        self.assertEqual(uptime_percentage(OUTAGE, 110, 150), 0.0)

    def test_window_boundary_is_half_open(self):
        # outage starts exactly at 100; [0, 100) has no downtime
        self.assertEqual(uptime_percentage(OUTAGE, 0, 100), 100.0)

    def test_empty_window_raises(self):
        with self.assertRaises(ValueError):
            uptime_percentage(OUTAGE, 10, 10)

    def test_bool_bounds_rejected(self):
        with self.assertRaises(TypeError):
            uptime_percentage(OUTAGE, False, 10)

    def test_nan_bounds_rejected(self):
        with self.assertRaises(ValueError):
            uptime_percentage(OUTAGE, 0, float("nan"))


class TestDowntimeBudget(unittest.TestCase):
    def test_99_9_over_30_days(self):
        budget = downtime_budget_s(99.9, 30 * 24 * 3600)
        self.assertAlmostEqual(budget, 2592.0)

    def test_100_percent_has_zero_budget(self):
        self.assertEqual(downtime_budget_s(100, 1000), 0.0)

    def test_invalid_slo_raises(self):
        for bad in (0, -1, 100.5, float("nan")):
            with self.subTest(slo=bad):
                with self.assertRaises(ValueError):
                    downtime_budget_s(bad, 1000)

    def test_invalid_period_raises(self):
        for bad in (0, -5):
            with self.subTest(period=bad):
                with self.assertRaises(ValueError):
                    downtime_budget_s(99.0, bad)
        with self.assertRaises(TypeError):
            downtime_budget_s(99.0, "1000")

    def test_slo_type_checked(self):
        with self.assertRaises(TypeError):
            downtime_budget_s(True, 1000)


class TestRemainingBudget(unittest.TestCase):
    def test_remaining_after_outage(self):
        # 200s window, 99% -> budget 2s, 60s down -> -58s
        remaining = remaining_downtime_budget_s(OUTAGE, 99.0, 0, 200)
        self.assertAlmostEqual(remaining, -58.0)

    def test_remaining_with_no_outage(self):
        remaining = remaining_downtime_budget_s([], 99.0, 0, 200)
        self.assertAlmostEqual(remaining, 2.0)

    def test_invalid_window_raises(self):
        with self.assertRaises(ValueError):
            remaining_downtime_budget_s([], 99.0, 5, 5)


class TestRollingUptime(unittest.TestCase):
    def test_full_windows_only(self):
        result = rolling_uptime([], window_s=100, step_s=50, start=0, end=220)
        self.assertEqual(
            [(w.start, w.end) for w in result],
            [(0, 100), (50, 150), (100, 200)],
        )
        self.assertTrue(all(w.uptime_pct == 100.0 for w in result))

    def test_window_uptime_values(self):
        result = rolling_uptime(OUTAGE, window_s=100, step_s=100, start=0, end=200)
        self.assertEqual(
            result,
            (
                WindowUptime(0.0, 100.0, 100.0, 0.0),
                WindowUptime(100.0, 200.0, 40.0, 60.0),
            ),
        )

    def test_window_larger_than_span_returns_empty(self):
        self.assertEqual(
            rolling_uptime([], window_s=500, step_s=10, start=0, end=100),
            (),
        )

    def test_window_equal_to_span_returns_one(self):
        result = rolling_uptime([], window_s=100, step_s=10, start=0, end=100)
        self.assertEqual(len(result), 1)

    def test_invalid_parameters_raise(self):
        with self.assertRaises(ValueError):
            rolling_uptime([], window_s=0, step_s=1, start=0, end=10)
        with self.assertRaises(ValueError):
            rolling_uptime([], window_s=1, step_s=-1, start=0, end=10)
        with self.assertRaises(TypeError):
            rolling_uptime([], window_s=None, step_s=1, start=0, end=10)
        with self.assertRaises(ValueError):
            rolling_uptime([], window_s=1, step_s=1, start=10, end=0)

    def test_keyword_only(self):
        with self.assertRaises(TypeError):
            rolling_uptime([], 1, 1, 0, 10)  # type: ignore[misc]

    def test_results_are_frozen(self):
        result = rolling_uptime([], window_s=10, step_s=10, start=0, end=10)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result[0].uptime_pct = 0.0  # type: ignore[misc]


class TestBreachWindows(unittest.TestCase):
    def test_no_breach_when_above_slo(self):
        self.assertEqual(
            breach_windows(
                [], slo_percent=99.0, window_s=100, step_s=100, start=0, end=500
            ),
            (),
        )

    def test_overlapping_breaches_are_merged(self):
        # 60s outage at [100,160); 99% SLO over 100s windows step 20.
        windows = breach_windows(
            OUTAGE, slo_percent=99.0, window_s=100, step_s=20, start=0, end=300
        )
        self.assertEqual(len(windows), 1)
        span = windows[0]
        self.assertIsInstance(span, BreachWindow)
        self.assertEqual(span.start, 20.0)
        self.assertEqual(span.end, 240.0)
        self.assertAlmostEqual(span.min_uptime_pct, 40.0)

    def test_separate_breaches_stay_separate(self):
        events = [
            ev(10, "down"), ev(20, "up"),
            ev(500, "down"), ev(520, "up"),
        ]
        windows = breach_windows(
            events, slo_percent=99.0, window_s=10, step_s=10, start=0, end=600
        )
        self.assertEqual(len(windows), 2)
        self.assertLess(windows[0].end, windows[1].start)

    def test_empty_events_return_no_breaches(self):
        self.assertEqual(
            breach_windows(
                [], slo_percent=100.0, window_s=10, step_s=5, start=0, end=100
            ),
            (),
        )

    def test_invalid_slo_raises(self):
        with self.assertRaises(ValueError):
            breach_windows(
                [], slo_percent=0, window_s=10, step_s=5, start=0, end=100
            )

    def test_invalid_window_raises(self):
        with self.assertRaises(ValueError):
            breach_windows(
                [], slo_percent=99, window_s=-1, step_s=5, start=0, end=100
            )


class TestIntervalAndEventDataclasses(unittest.TestCase):
    def test_dataclasses_are_frozen(self):
        for obj in (StatusEvent(0.0, True), Interval(0.0, 1.0)):
            with self.subTest(obj=type(obj).__name__):
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    obj.start = 5.0  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
