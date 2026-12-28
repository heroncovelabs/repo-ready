import dataclasses
import unittest

from repo_ready.d28b_sla_window_036 import (
    BreachWindow,
    BudgetStatus,
    RollingPoint,
    StatusEvent,
    UptimeReport,
    breach_windows,
    compute_uptime,
    downtime_budget_s,
    evaluate_budget,
    normalize_events,
    rolling_uptime,
)


def ev(ts, status):
    return {"timestamp": ts, "status": status}


# One hour outage from t=600 to t=1200 inside a 0..3600 period.
OUTAGE = [ev(0, "up"), ev(600, "down"), ev(1200, "up")]


class TestComputeUptime(unittest.TestCase):
    def test_happy_path_reports_up_and_down_seconds(self):
        report = compute_uptime(OUTAGE, 0, 3600)
        self.assertIsInstance(report, UptimeReport)
        self.assertEqual(report.observed_s, 3600)
        self.assertEqual(report.down_s, 600)
        self.assertEqual(report.up_s, 3000)
        self.assertAlmostEqual(report.uptime_percent, 3000 / 3600 * 100)

    def test_sub_window_clips_events(self):
        report = compute_uptime(OUTAGE, 500, 700)
        self.assertEqual(report.down_s, 100)
        self.assertAlmostEqual(report.uptime_percent, 50.0)

    def test_always_up_is_100_percent(self):
        self.assertEqual(compute_uptime([ev(0, "up")], 0, 10).uptime_percent, 100.0)

    def test_always_down_is_zero_percent(self):
        self.assertEqual(compute_uptime([ev(0, "down")], 0, 10).uptime_percent, 0.0)

    def test_event_at_exact_start_counts_from_that_state(self):
        report = compute_uptime([ev(0, "up"), ev(5, "down")], 5, 10)
        self.assertEqual(report.down_s, 5)
        self.assertEqual(report.uptime_percent, 0.0)

    def test_report_is_frozen_dataclass(self):
        report = compute_uptime(OUTAGE, 0, 3600)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.down_s = 0  # type: ignore[misc]

    def test_single_event_covering_period(self):
        report = compute_uptime([StatusEvent(0, "up")], 0, 1)
        self.assertEqual(report.observed_s, 1)

    def test_duplicate_timestamps_up_wins(self):
        report = compute_uptime([ev(0, "up"), ev(5, "down"), ev(5, "up")], 0, 10)
        self.assertEqual(report.down_s, 0)
        self.assertEqual(report.uptime_percent, 100.0)

    def test_input_order_does_not_matter(self):
        shuffled = [OUTAGE[2], OUTAGE[0], OUTAGE[1]]
        self.assertEqual(compute_uptime(shuffled, 0, 3600), compute_uptime(OUTAGE, 0, 3600))

    def test_accepts_status_event_objects(self):
        report = compute_uptime([StatusEvent(0, "up"), StatusEvent(5, "down")], 0, 10)
        self.assertEqual(report.down_s, 5)

    def test_empty_events_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            compute_uptime([], 0, 10)

    def test_uncovered_start_rejected(self):
        with self.assertRaisesRegex(ValueError, "cover the start"):
            compute_uptime([ev(10, "up")], 0, 20)

    def test_empty_period_rejected(self):
        with self.assertRaisesRegex(ValueError, "greater than start"):
            compute_uptime(OUTAGE, 100, 100)

    def test_reversed_period_rejected(self):
        with self.assertRaises(ValueError):
            compute_uptime(OUTAGE, 100, 50)


class TestEventValidation(unittest.TestCase):
    def test_bool_timestamp_rejected(self):
        with self.assertRaises(TypeError):
            StatusEvent(True, "up")

    def test_string_timestamp_rejected(self):
        with self.assertRaises(TypeError):
            StatusEvent("0", "up")

    def test_nan_timestamp_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            StatusEvent(float("nan"), "up")

    def test_infinite_timestamp_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            StatusEvent(float("inf"), "up")

    def test_unknown_status_rejected(self):
        with self.assertRaisesRegex(ValueError, "'up' or 'down'"):
            StatusEvent(0, "degraded")

    def test_non_string_status_rejected(self):
        with self.assertRaises(TypeError):
            StatusEvent(0, 1)

    def test_missing_key_rejected_with_index(self):
        with self.assertRaisesRegex(ValueError, "index 1 is missing"):
            normalize_events([ev(0, "up"), {"timestamp": 5}])

    def test_unknown_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            normalize_events([{"timestamp": 0, "status": "up", "extra": 1}])

    def test_non_mapping_event_rejected(self):
        with self.assertRaisesRegex(TypeError, "index 0"):
            normalize_events(["up"])

    def test_bad_status_in_mapping_reports_index(self):
        with self.assertRaisesRegex(ValueError, "index 1"):
            normalize_events([ev(0, "up"), ev(1, "maybe")])

    def test_string_input_is_not_an_event_sequence(self):
        with self.assertRaises(TypeError):
            normalize_events("up")

    def test_non_iterable_events_rejected(self):
        with self.assertRaises(TypeError):
            compute_uptime(42, 0, 10)

    def test_error_message_does_not_echo_value(self):
        with self.assertRaises(ValueError) as ctx:
            StatusEvent(0, "secret-value-xyz")
        self.assertNotIn("secret-value-xyz", str(ctx.exception))

    def test_normalize_sorts_by_timestamp(self):
        result = normalize_events([ev(9, "up"), ev(1, "down")])
        self.assertEqual([e.timestamp for e in result], [1, 9])
        self.assertTrue(all(isinstance(e, StatusEvent) for e in result))


class TestRollingUptime(unittest.TestCase):
    def test_windows_step_through_period(self):
        points = rolling_uptime(OUTAGE, 0, 3600, 600, 600)
        self.assertEqual(len(points), 6)
        self.assertTrue(all(isinstance(p, RollingPoint) for p in points))
        self.assertEqual(points[0].window_start, 0)
        self.assertEqual(points[-1].window_end, 3600)
        self.assertEqual(points[0].uptime_percent, 100.0)
        self.assertEqual(points[1].uptime_percent, 0.0)
        self.assertEqual(points[2].uptime_percent, 100.0)

    def test_partial_overlap_window(self):
        points = rolling_uptime(OUTAGE, 0, 3600, 600, 300)
        # window [300, 900) has 300s down out of 600s
        self.assertAlmostEqual(points[1].uptime_percent, 50.0)

    def test_window_longer_than_period_yields_nothing(self):
        self.assertEqual(rolling_uptime(OUTAGE, 0, 100, 200, 10), ())

    def test_window_equal_to_period_yields_one_point(self):
        points = rolling_uptime(OUTAGE, 0, 3600, 3600, 60)
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0].uptime_percent, 3000 / 3600 * 100)

    def test_non_positive_window_rejected(self):
        with self.assertRaisesRegex(ValueError, "window_s"):
            rolling_uptime(OUTAGE, 0, 10, 0, 1)

    def test_non_positive_step_rejected(self):
        with self.assertRaisesRegex(ValueError, "step_s"):
            rolling_uptime(OUTAGE, 0, 10, 1, -1)

    def test_bool_window_rejected(self):
        with self.assertRaises(TypeError):
            rolling_uptime(OUTAGE, 0, 10, True, 1)

    def test_nan_step_rejected(self):
        with self.assertRaises(ValueError):
            rolling_uptime(OUTAGE, 0, 10, 1, float("nan"))

    def test_empty_events_rejected(self):
        with self.assertRaises(ValueError):
            rolling_uptime([], 0, 10, 1, 1)

    def test_uncovered_start_rejected(self):
        with self.assertRaises(ValueError):
            rolling_uptime([ev(5, "up")], 0, 10, 1, 1)


class TestDowntimeBudget(unittest.TestCase):
    def test_budget_for_three_nines_over_thirty_days(self):
        self.assertAlmostEqual(downtime_budget_s(99.9, 30 * 86400), 2592.0)

    def test_hundred_percent_target_has_zero_budget(self):
        self.assertEqual(downtime_budget_s(100, 1000), 0)

    def test_target_zero_rejected(self):
        with self.assertRaisesRegex(ValueError, "target_percent"):
            downtime_budget_s(0, 1000)

    def test_target_above_hundred_rejected(self):
        with self.assertRaisesRegex(ValueError, "target_percent"):
            downtime_budget_s(100.1, 1000)

    def test_negative_target_rejected(self):
        with self.assertRaises(ValueError):
            downtime_budget_s(-1, 1000)

    def test_string_target_rejected(self):
        with self.assertRaises(TypeError):
            downtime_budget_s("99", 1000)

    def test_zero_period_rejected(self):
        with self.assertRaises(ValueError):
            downtime_budget_s(99, 0)

    def test_evaluate_budget_within_budget(self):
        status = evaluate_budget(OUTAGE, 0, 3600, 99)
        self.assertIsInstance(status, BudgetStatus)
        self.assertAlmostEqual(status.allowed_s, 36.0)
        self.assertEqual(status.consumed_s, 600)
        self.assertAlmostEqual(status.remaining_s, -564.0)
        self.assertTrue(status.exhausted)

    def test_evaluate_budget_not_exhausted(self):
        status = evaluate_budget(OUTAGE, 0, 3600, 80)
        self.assertAlmostEqual(status.allowed_s, 720.0)
        self.assertAlmostEqual(status.remaining_s, 120.0)
        self.assertFalse(status.exhausted)

    def test_evaluate_budget_exactly_consumed_is_not_exhausted(self):
        status = evaluate_budget(OUTAGE, 0, 3600, 100 - 600 / 3600 * 100)
        self.assertAlmostEqual(status.remaining_s, 0.0)
        self.assertFalse(status.exhausted)

    def test_evaluate_budget_invalid_target(self):
        with self.assertRaises(ValueError):
            evaluate_budget(OUTAGE, 0, 3600, 0)


class TestBreachWindows(unittest.TestCase):
    def test_single_outage_breach(self):
        # 10 minute window at 99%: allowed downtime 6s. Any window fully inside
        # the 600s outage breaches; windows overlapping by >6s breach too.
        result = breach_windows(OUTAGE, 0, 3600, 99, 600)
        self.assertEqual(len(result), 1)
        window = result[0]
        self.assertIsInstance(window, BreachWindow)
        self.assertAlmostEqual(window.start, 6.0)
        self.assertAlmostEqual(window.end, 1200 - 6.0)
        self.assertAlmostEqual(window.min_uptime_percent, 0.0)

    def test_no_breach_when_healthy(self):
        self.assertEqual(breach_windows([ev(0, "up")], 0, 3600, 99, 600), ())

    def test_small_blip_below_allowance_is_no_breach(self):
        events = [ev(0, "up"), ev(100, "down"), ev(101, "up")]
        # 1s down in a 100s window at 99% -> allowed 1s, so not above allowance
        self.assertEqual(breach_windows(events, 0, 1000, 99, 100), ())

    def test_two_separate_breaches(self):
        events = [ev(0, "up"), ev(100, "down"), ev(200, "up"), ev(500, "down"), ev(600, "up")]
        result = breach_windows(events, 0, 1000, 99, 50)
        self.assertEqual(len(result), 2)
        self.assertLess(result[0].end, result[1].start)

    def test_adjacent_breaches_are_merged(self):
        events = [ev(0, "up"), ev(100, "down"), ev(200, "up")]
        result = breach_windows(events, 0, 1000, 99, 50)
        self.assertEqual(len(result), 1)

    def test_window_longer_than_period_yields_nothing(self):
        self.assertEqual(breach_windows(OUTAGE, 0, 100, 99, 200), ())

    def test_window_equal_to_period_is_evaluated(self):
        result = breach_windows(OUTAGE, 0, 3600, 99, 3600)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].start, 0.0)
        self.assertEqual(result[0].end, 0.0)
        self.assertAlmostEqual(result[0].min_uptime_percent, 3000 / 3600 * 100)

    def test_window_equal_to_period_within_budget_is_no_breach(self):
        self.assertEqual(breach_windows([ev(0, "up")], 0, 3600, 99, 3600), ())

    def test_result_is_sorted_and_deterministic(self):
        events = [ev(500, "down"), ev(0, "up"), ev(600, "up"), ev(100, "down"), ev(200, "up")]
        first = breach_windows(events, 0, 1000, 99, 50)
        second = breach_windows(list(reversed(events)), 0, 1000, 99, 50)
        self.assertEqual(first, second)
        starts = [w.start for w in first]
        self.assertEqual(starts, sorted(starts))

    def test_invalid_target_rejected(self):
        with self.assertRaises(ValueError):
            breach_windows(OUTAGE, 0, 3600, 0, 600)

    def test_non_positive_window_rejected(self):
        with self.assertRaisesRegex(ValueError, "window_s"):
            breach_windows(OUTAGE, 0, 3600, 99, 0)

    def test_empty_events_rejected(self):
        with self.assertRaises(ValueError):
            breach_windows([], 0, 3600, 99, 600)

    def test_uncovered_start_rejected(self):
        with self.assertRaises(ValueError):
            breach_windows([ev(50, "down")], 0, 3600, 99, 600)

    def test_min_uptime_reflects_worst_window(self):
        # full outage of 100s inside a 200s window at 50% target
        events = [ev(0, "up"), ev(100, "down"), ev(200, "up")]
        result = breach_windows(events, 0, 300, 50, 100)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].min_uptime_percent, 0.0)


class TestNormalizeEventsOrdering(unittest.TestCase):
    def test_ties_sort_down_before_up(self):
        result = normalize_events([ev(5, "up"), ev(5, "down")])
        self.assertEqual([e.status for e in result], ["down", "up"])

    def test_dataclass_equality_is_value_based(self):
        self.assertEqual(StatusEvent(1, "up"), StatusEvent(1.0, "up"))


if __name__ == "__main__":
    unittest.main()
