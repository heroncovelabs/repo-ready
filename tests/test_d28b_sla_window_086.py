import random
import unittest
from decimal import Decimal

from repo_ready.d28b_sla_window_086 import (
    BreachWindow,
    RollingUptimePoint,
    SlaReport,
    StatusEvent,
    build_sla_report,
    downtime_budget_seconds,
    downtime_seconds,
    find_breach_windows,
    normalize_events,
    rolling_uptime,
    uptime_percent,
)


def up(ts: int) -> StatusEvent:
    return StatusEvent(ts, "up")


def down(ts: int) -> StatusEvent:
    return StatusEvent(ts, "down")


def brute_breaches(events, start, end, window, target):
    """Reference: check every integer window start one at a time."""
    ordered = sorted(events, key=lambda e: e.timestamp)

    def status_at(x):
        current = None
        for event in ordered:
            if event.timestamp <= x:
                current = event.status
        return current

    budget = (window * (100 - Decimal(target)) / 100).__floor__()
    flags = []
    for t in range(start, end - window + 1):
        d = sum(1 for x in range(t, t + window) if status_at(x) == "down")
        flags.append((t, d))
    ranges = []
    for t, d in flags:
        if d > budget:
            if ranges and ranges[-1][1] == t:
                ranges[-1] = (ranges[-1][0], t + 1, max(ranges[-1][2], d))
            else:
                ranges.append((t, t + 1, d))
    return tuple(BreachWindow(a, b, p) for a, b, p in ranges)


class TestStatusEvent(unittest.TestCase):
    def test_valid_event_fields(self) -> None:
        event = StatusEvent(10, "down")
        self.assertEqual(event.timestamp, 10)
        self.assertEqual(event.status, "down")

    def test_negative_timestamp_is_allowed(self) -> None:
        self.assertEqual(StatusEvent(-5, "up").timestamp, -5)

    def test_float_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            StatusEvent(1.0, "up")  # type: ignore[arg-type]

    def test_bool_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            StatusEvent(True, "up")  # type: ignore[arg-type]

    def test_string_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            StatusEvent("10", "up")  # type: ignore[arg-type]

    def test_unknown_status_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StatusEvent(1, "degraded")

    def test_status_is_case_sensitive(self) -> None:
        with self.assertRaises(ValueError):
            StatusEvent(1, "DOWN")

    def test_non_string_status_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StatusEvent(1, None)  # type: ignore[arg-type]


class TestNormalizeEvents(unittest.TestCase):
    def test_sorts_by_timestamp(self) -> None:
        result = normalize_events([down(30), up(0), up(10)])
        self.assertEqual([e.timestamp for e in result], [0, 10, 30])

    def test_order_independent_result(self) -> None:
        first = normalize_events([up(0), down(5), up(9)])
        second = normalize_events([up(9), up(0), down(5)])
        self.assertEqual(first, second)

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(normalize_events([up(0)]), tuple)

    def test_empty_list_gives_empty_tuple(self) -> None:
        self.assertEqual(normalize_events([]), ())

    def test_duplicate_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_events([up(0), down(0)])

    def test_duplicate_identical_event_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_events([up(0), up(0)])

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_events(None)

    def test_generator_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_events(e for e in [up(0)])

    def test_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_events("up")

    def test_dict_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_events({0: "up"})

    def test_item_that_is_not_event_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_events([up(0), (5, "down")])

    def test_list_holding_list_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            normalize_events([[0, "up"]])

    def test_tuple_input_accepted(self) -> None:
        self.assertEqual(normalize_events((up(0), down(4))), (up(0), down(4)))


class TestDowntimeSeconds(unittest.TestCase):
    def test_single_down_interval(self) -> None:
        events = [up(0), down(10), up(20)]
        self.assertEqual(downtime_seconds(events, 0, 100), 10)

    def test_no_events_down_is_zero_when_up_throughout(self) -> None:
        self.assertEqual(downtime_seconds([up(0)], 0, 50), 0)

    def test_down_from_start_to_end(self) -> None:
        self.assertEqual(downtime_seconds([down(0)], 0, 50), 50)

    def test_clipped_to_period(self) -> None:
        events = [up(0), down(10), up(40)]
        self.assertEqual(downtime_seconds(events, 15, 25), 10)

    def test_event_before_period_sets_initial_status(self) -> None:
        events = [down(0), up(30)]
        self.assertEqual(downtime_seconds(events, 10, 20), 10)

    def test_event_at_or_after_end_is_ignored(self) -> None:
        events = [up(0), down(50)]
        self.assertEqual(downtime_seconds(events, 0, 50), 0)

    def test_end_boundary_is_exclusive(self) -> None:
        events = [up(0), down(9)]
        self.assertEqual(downtime_seconds(events, 0, 10), 1)

    def test_start_boundary_inclusive_of_event(self) -> None:
        events = [up(0), down(10)]
        self.assertEqual(downtime_seconds(events, 10, 20), 10)

    def test_multiple_intervals_summed(self) -> None:
        events = [up(0), down(5), up(10), down(20), up(22)]
        self.assertEqual(downtime_seconds(events, 0, 30), 7)

    def test_unordered_input_same_result(self) -> None:
        events = [up(22), down(20), up(10), down(5), up(0)]
        self.assertEqual(downtime_seconds(events, 0, 30), 7)

    def test_missing_initial_event_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_seconds([down(10)], 5, 20)

    def test_empty_events_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_seconds([], 0, 10)

    def test_empty_period_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_seconds([up(0)], 10, 10)

    def test_reversed_period_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_seconds([up(0)], 10, 5)

    def test_float_bounds_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_seconds([up(0)], 0.0, 10)

    def test_none_bounds_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_seconds([up(0)], None, 10)
        with self.assertRaises(TypeError):
            downtime_seconds([up(0)], 0, None)

    def test_bool_bound_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_seconds([up(0)], False, 10)

    def test_huge_bounds_supported(self) -> None:
        big = 10**30
        self.assertEqual(downtime_seconds([up(0), down(big - 5)], big - 10, big), 5)


class TestUptimePercent(unittest.TestCase):
    def test_full_uptime(self) -> None:
        self.assertEqual(uptime_percent([up(0)], 0, 100), Decimal("100.0000"))

    def test_partial_uptime(self) -> None:
        events = [up(0), down(25)]
        self.assertEqual(uptime_percent(events, 0, 100), Decimal("25.0000"))

    def test_full_downtime(self) -> None:
        self.assertEqual(uptime_percent([down(0)], 0, 100), Decimal("0.0000"))

    def test_rounding_half_up_four_places(self) -> None:
        # 1 down second of 3 -> 66.666...% rounds to 66.6667
        events = [up(0), down(2)]
        self.assertEqual(uptime_percent(events, 0, 3), Decimal("66.6667"))

    def test_rounding_exact_half(self) -> None:
        # 1 down second of 20000 -> 99.995% exactly, half-up gives 99.9950
        events = [up(0), down(19999)]
        self.assertEqual(uptime_percent(events, 0, 20000), Decimal("99.9950"))

    def test_one_second_period(self) -> None:
        self.assertEqual(uptime_percent([up(0)], 0, 1), Decimal("100.0000"))

    def test_result_is_decimal(self) -> None:
        self.assertIsInstance(uptime_percent([up(0)], 0, 10), Decimal)

    def test_invalid_events_rejected(self) -> None:
        with self.assertRaises(TypeError):
            uptime_percent(None, 0, 10)


class TestDowntimeBudget(unittest.TestCase):
    def test_three_nines_over_month(self) -> None:
        # 30 days, 99.9% -> 0.1% of 2_592_000 s = 2592 s
        self.assertEqual(downtime_budget_seconds(2_592_000, "99.9"), 2592)

    def test_full_target_has_zero_budget(self) -> None:
        self.assertEqual(downtime_budget_seconds(3600, 100), 0)

    def test_budget_floors_fraction(self) -> None:
        # 10 s * 0.5% = 0.05 s -> floor 0; 1000 s * 0.5% = 5 s exactly
        self.assertEqual(downtime_budget_seconds(10, "99.5"), 0)
        self.assertEqual(downtime_budget_seconds(1000, "99.5"), 5)
        self.assertEqual(downtime_budget_seconds(1000, "99.95"), 0)

    def test_decimal_target(self) -> None:
        self.assertEqual(downtime_budget_seconds(1000, Decimal("99")), 10)

    def test_int_target(self) -> None:
        self.assertEqual(downtime_budget_seconds(1000, 90), 100)

    def test_smallest_positive_target(self) -> None:
        self.assertEqual(downtime_budget_seconds(10, "0.0001"), 9)

    def test_float_target_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(100, 99.9)

    def test_bool_target_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(100, True)

    def test_none_target_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(100, None)

    def test_list_target_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(100, [99])

    def test_zero_target_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(100, 0)

    def test_negative_target_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(100, "-1")

    def test_target_above_100_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(100, "100.01")

    def test_nan_target_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(100, "NaN")

    def test_infinite_target_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(100, "Infinity")

    def test_unparseable_target_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(100, "ninety")

    def test_huge_exponent_target_rejected_fast(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(100, "1e999999999")

    def test_zero_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(0, 99)

    def test_negative_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(-5, 99)

    def test_float_window_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(10.0, 99)

    def test_bool_window_rejected(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(True, 99)


class TestRollingUptime(unittest.TestCase):
    def test_points_at_each_step(self) -> None:
        events = [up(0), down(4), up(6)]
        points = rolling_uptime(events, 0, 10, 4, 2)
        self.assertEqual(
            points,
            (
                RollingUptimePoint(0, Decimal("100.0000")),
                RollingUptimePoint(2, Decimal("50.0000")),
                RollingUptimePoint(4, Decimal("50.0000")),
                RollingUptimePoint(6, Decimal("100.0000")),
            ),
        )

    def test_last_window_must_fit_period(self) -> None:
        points = rolling_uptime([up(0)], 0, 10, 4, 3)
        self.assertEqual([p.window_start for p in points], [0, 3, 6])

    def test_window_equal_to_period_gives_one_point(self) -> None:
        points = rolling_uptime([up(0), down(5)], 0, 10, 10, 1)
        self.assertEqual(points, (RollingUptimePoint(0, Decimal("50.0000")),))

    def test_step_larger_than_range_gives_first_only(self) -> None:
        points = rolling_uptime([up(0)], 0, 10, 2, 100)
        self.assertEqual(points, (RollingUptimePoint(0, Decimal("100.0000")),))

    def test_points_are_tuple_of_dataclasses(self) -> None:
        points = rolling_uptime([up(0)], 0, 4, 2, 1)
        self.assertIsInstance(points, tuple)
        self.assertTrue(all(isinstance(p, RollingUptimePoint) for p in points))

    def test_zero_step_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime([up(0)], 0, 10, 4, 0)

    def test_float_step_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rolling_uptime([up(0)], 0, 10, 4, 1.0)

    def test_window_longer_than_period_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime([up(0)], 0, 10, 11, 1)

    def test_zero_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime([up(0)], 0, 10, 0, 1)

    def test_none_step_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rolling_uptime([up(0)], 0, 10, 4, None)


class TestFindBreachWindows(unittest.TestCase):
    def test_no_downtime_no_breach(self) -> None:
        self.assertEqual(find_breach_windows([up(0)], 0, 100, 10, "99"), ())

    def test_downtime_within_budget_no_breach(self) -> None:
        # budget for 100 s at 90% is 10 s; 10 s of downtime is not over budget
        events = [up(0), down(50), up(60)]
        self.assertEqual(find_breach_windows(events, 0, 100, 100, "90"), ())

    def test_single_breach_range_exact(self) -> None:
        # window 10 s, target 90% -> budget 1 s; outage 5..8 (3 s down)
        events = [up(0), down(5), up(8)]
        result = find_breach_windows(events, 0, 20, 10, "90")
        self.assertEqual(result, brute_breaches(events, 0, 20, 10, "90"))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].peak_downtime_seconds, 3)

    def test_breach_range_matches_hand_calculation(self) -> None:
        # window 10, budget 1. Downtime is [5,8). Window t covers [t,t+10).
        # t=0..6 cover 2 or more down seconds (t=6 covers 6..15 -> 2 s).
        # t=7 covers 7..16 -> 1 s, which is within budget.
        events = [up(0), down(5), up(8)]
        result = find_breach_windows(events, 0, 20, 10, "90")
        self.assertEqual(result, (BreachWindow(0, 7, 3),))

    def test_budget_exactly_met_is_not_breach(self) -> None:
        events = [up(0), down(5), up(6)]
        # window 10, target 90% -> budget 1; downtime of any window is at most 1
        self.assertEqual(find_breach_windows(events, 0, 30, 10, "90"), ())

    def test_downtime_one_over_budget_is_breach(self) -> None:
        events = [down(0), up(2)]
        result = find_breach_windows(events, 0, 30, 10, "90")
        self.assertEqual(result, (BreachWindow(0, 1, 2),))

    def test_breach_at_period_end(self) -> None:
        events = [up(0), down(18)]
        result = find_breach_windows(events, 0, 20, 10, "90")
        self.assertEqual(result, brute_breaches(events, 0, 20, 10, "90"))
        self.assertEqual(result[-1].end, 11)

    def test_two_separate_breaches(self) -> None:
        events = [up(0), down(2), up(4), down(50), up(53), down(80), up(81)]
        result = find_breach_windows(events, 0, 100, 10, "95")
        self.assertEqual(result, brute_breaches(events, 0, 100, 10, "95"))
        self.assertGreaterEqual(len(result), 2)

    def test_target_100_breaches_on_any_downtime(self) -> None:
        events = [up(0), down(5), up(6)]
        result = find_breach_windows(events, 0, 20, 10, 100)
        self.assertEqual(result, brute_breaches(events, 0, 20, 10, 100))
        self.assertEqual(result[0].start, 0)

    def test_window_equal_to_period(self) -> None:
        events = [down(0), up(5)]
        # budget at 60% for 10 s is 4 s; downtime 5 s breaches the single window
        result = find_breach_windows(events, 0, 10, 10, "60")
        self.assertEqual(result, (BreachWindow(0, 1, 5),))

    def test_deterministic_across_calls(self) -> None:
        events = [up(0), down(3), up(9), down(12), up(15)]
        first = find_breach_windows(events, 0, 40, 6, "80")
        second = find_breach_windows(events, 0, 40, 6, "80")
        self.assertEqual(first, second)

    def test_empty_events_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_breach_windows([], 0, 10, 5, "99")

    def test_window_longer_than_period_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_breach_windows([up(0)], 0, 10, 11, "99")

    def test_invalid_target_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_breach_windows([up(0)], 0, 10, 5, 0)
        with self.assertRaises(TypeError):
            find_breach_windows([up(0)], 0, 10, 5, 99.0)

    def test_random_inputs_match_brute_force(self) -> None:
        rng = random.Random(86)
        for _ in range(150):
            end = rng.randint(5, 60)
            count = rng.randint(0, 6)
            stamps = sorted(rng.sample(range(0, end + 10), count))
            events = [StatusEvent(0, rng.choice(["up", "down"]))]
            events += [StatusEvent(ts, rng.choice(["up", "down"])) for ts in stamps if ts != 0]
            window = rng.randint(1, end)
            target = rng.choice(["50", "75", "90", "95", "99.5", "100"])
            expected = brute_breaches(events, 0, end, window, target)
            actual = find_breach_windows(events, 0, end, window, target)
            self.assertEqual(actual, expected, (events, end, window, target))


class TestBuildSlaReport(unittest.TestCase):
    def test_report_fields(self) -> None:
        events = [up(0), down(10), up(20)]
        report = build_sla_report(events, 0, 100, 50, "90")
        self.assertIsInstance(report, SlaReport)
        self.assertEqual(report.period_start, 0)
        self.assertEqual(report.period_end, 100)
        self.assertEqual(report.window_seconds, 50)
        self.assertEqual(report.target_percent, Decimal("90"))
        self.assertEqual(report.total_seconds, 100)
        self.assertEqual(report.downtime_seconds, 10)
        self.assertEqual(report.uptime_percent, Decimal("90.0000"))
        self.assertEqual(report.downtime_budget_seconds, 5)
        self.assertTrue(report.meets_target)

    def test_meets_target_false_when_below(self) -> None:
        report = build_sla_report([up(0), down(10)], 0, 100, 50, "95")
        self.assertFalse(report.meets_target)
        self.assertEqual(report.uptime_percent, Decimal("10.0000"))

    def test_breaches_included(self) -> None:
        events = [up(0), down(10), up(12)]
        report = build_sla_report(events, 0, 100, 10, "95")
        self.assertEqual(report.breach_windows, find_breach_windows(events, 0, 100, 10, "95"))
        self.assertTrue(report.breach_windows)

    def test_no_breaches_when_healthy(self) -> None:
        report = build_sla_report([up(0)], 0, 100, 10, "99")
        self.assertEqual(report.breach_windows, ())
        self.assertTrue(report.meets_target)

    def test_report_is_frozen(self) -> None:
        report = build_sla_report([up(0)], 0, 10, 5, "99")
        with self.assertRaises(Exception):
            report.total_seconds = 3  # type: ignore[misc]

    def test_invalid_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_sla_report([up(0)], 0, 10, 0, "99")

    def test_invalid_period_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_sla_report([up(0)], 10, 10, 5, "99")

    def test_invalid_target_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_sla_report([up(0)], 0, 10, 5, "101")


if __name__ == "__main__":
    unittest.main()
