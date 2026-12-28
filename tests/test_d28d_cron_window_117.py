import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_117 import (
    MAX_INTERVAL,
    CronSchedule,
    OverlapWindow,
    compare_schedules,
    firing_times,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# 2024-01-01 is a Monday.
MONDAY = utc(2024, 1, 1)


class ParseCronTests(unittest.TestCase):
    def test_wildcards_expand_to_full_ranges(self):
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, tuple(range(60)))
        self.assertEqual(schedule.hours, tuple(range(24)))
        self.assertEqual(schedule.days_of_month, tuple(range(1, 32)))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.days_of_week, tuple(range(7)))
        self.assertFalse(schedule.day_or)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self):
        schedule = parse_cron("30,0,15,0 9-17/4 1 */3 *")
        self.assertEqual(schedule.minutes, (0, 15, 30))
        self.assertEqual(schedule.hours, (9, 13, 17))
        self.assertEqual(schedule.months, (1, 4, 7, 10))

    def test_value_with_step_runs_to_field_maximum(self):
        self.assertEqual(parse_cron("50/5 * * * *").minutes, (50, 55))

    def test_sunday_accepts_zero_and_seven(self):
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_boundary_values_are_accepted(self):
        schedule = parse_cron("59 23 31 12 0")
        self.assertEqual(
            (schedule.minutes, schedule.hours, schedule.days_of_month, schedule.months),
            ((59,), (23,), (31,), (12,)),
        )

    def test_whitespace_is_normalised_in_expression(self):
        self.assertEqual(parse_cron("  0   12 * * 1 ").expression, "0 12 * * 1")

    def test_day_or_only_when_both_day_fields_restricted(self):
        self.assertTrue(parse_cron("0 0 1 * 1").day_or)
        self.assertFalse(parse_cron("0 0 */2 * 1").day_or)
        self.assertFalse(parse_cron("0 0 1 * *").day_or)

    def test_non_string_raises_type_error(self):
        for value in (None, 5, ["* * * * *"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_cron(value)

    def test_malformed_expressions_raise_value_error(self):
        cases = [
            "",
            "   ",
            "* * * *",
            "* * * * * *",
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "5-1 * * * *",
            "*/0 * * * *",
            "*/60 * * * *",
            "1,,2 * * * *",
            "1, * * * *",
            "a * * * *",
            "-1 * * * *",
            "1-2-3 * * * *",
            "1/2/3 * * * *",
            "*/ * * * *",
            "+1 * * * *",
            "١ * * * *",
            "JAN * * * *",
        ]
        for expression in cases:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                parse_cron(expression)


class MatchesTests(unittest.TestCase):
    def test_matches_whole_minute_only(self):
        schedule = parse_cron("30 9 * * *")
        self.assertTrue(schedule.matches(utc(2024, 1, 1, 9, 30)))
        self.assertFalse(schedule.matches(utc(2024, 1, 1, 9, 30, 1)))
        self.assertFalse(schedule.matches(utc(2024, 1, 1, 9, 31)))

    def test_day_fields_and_by_default(self):
        schedule = parse_cron("0 0 */2 * 1")
        self.assertTrue(schedule.matches(MONDAY))
        self.assertFalse(schedule.matches(utc(2024, 1, 8)))  # Monday, even day
        self.assertFalse(schedule.matches(utc(2024, 1, 3)))  # Wednesday, odd day

    def test_day_fields_or_when_both_restricted(self):
        schedule = parse_cron("0 0 15 * 1")
        self.assertTrue(schedule.matches(utc(2024, 1, 8)))  # Monday
        self.assertTrue(schedule.matches(utc(2024, 1, 15)))  # day 15
        self.assertFalse(schedule.matches(utc(2024, 1, 16)))

    def test_rejects_naive_and_non_utc(self):
        schedule = parse_cron("* * * * *")
        with self.assertRaises(ValueError):
            schedule.matches(datetime(2024, 1, 1))
        with self.assertRaises(ValueError):
            schedule.matches(datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=1))))
        with self.assertRaises(TypeError):
            schedule.matches("2024-01-01T00:00Z")


class FiringTimesTests(unittest.TestCase):
    def test_hourly_over_one_day(self):
        times = firing_times("0 * * * *", MONDAY, MONDAY + timedelta(days=1))
        self.assertEqual(len(times), 24)
        self.assertEqual(times[0], MONDAY)
        self.assertEqual(times[-1], utc(2024, 1, 1, 23))
        self.assertEqual(list(times), sorted(times))

    def test_interval_is_half_open(self):
        times = firing_times("*/15 * * * *", utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 1, 0))
        self.assertEqual(
            times,
            (utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 15), utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 0, 45)),
        )

    def test_partial_minute_start_rounds_up(self):
        times = firing_times("* * * * *", utc(2024, 1, 1, 0, 0, 30), utc(2024, 1, 1, 0, 3))
        self.assertEqual(times, (utc(2024, 1, 1, 0, 1), utc(2024, 1, 1, 0, 2)))

    def test_empty_interval_has_no_firings(self):
        self.assertEqual(firing_times("* * * * *", MONDAY, MONDAY), ())

    def test_impossible_date_never_fires(self):
        self.assertEqual(firing_times("0 0 30 2 *", MONDAY, MONDAY + MAX_INTERVAL), ())

    def test_leap_day_fires_once_in_leap_year(self):
        self.assertEqual(firing_times("0 0 29 2 *", MONDAY, MONDAY + MAX_INTERVAL), (utc(2024, 2, 29),))

    def test_accepts_parsed_schedule_and_equivalent_utc_tzinfo(self):
        zero = timezone(timedelta(0), "Z")
        start = datetime(2024, 1, 1, tzinfo=zero)
        times = firing_times(parse_cron("0 12 * * *"), start, start + timedelta(days=2))
        self.assertEqual(times, (utc(2024, 1, 1, 12), utc(2024, 1, 2, 12)))
        self.assertIs(times[0].tzinfo, UTC)

    def test_full_maximum_interval_is_allowed(self):
        self.assertEqual(len(firing_times("0 0 * * *", MONDAY, MONDAY + MAX_INTERVAL)), 366)

    def test_invalid_intervals(self):
        with self.assertRaises(ValueError):
            firing_times("* * * * *", MONDAY, MONDAY - timedelta(minutes=1))
        with self.assertRaises(ValueError):
            firing_times("* * * * *", MONDAY, MONDAY + MAX_INTERVAL + timedelta(minutes=1))
        with self.assertRaises(ValueError):
            firing_times("* * * * *", datetime(2024, 1, 1), MONDAY)
        with self.assertRaises(ValueError):
            firing_times("* * * * *", MONDAY, datetime(2024, 1, 2, tzinfo=timezone(timedelta(hours=-5))))
        with self.assertRaises(TypeError):
            firing_times("* * * * *", MONDAY.date(), MONDAY)

    def test_invalid_schedule_type(self):
        with self.assertRaises(TypeError):
            firing_times(42, MONDAY, MONDAY)
        with self.assertRaises(ValueError):
            firing_times("bad", MONDAY, MONDAY)


class CompareSchedulesTests(unittest.TestCase):
    def test_counts_and_single_minute_overlaps(self):
        report = compare_schedules("*/15 * * * *", "*/20 * * * *", MONDAY, MONDAY + timedelta(hours=2))
        self.assertEqual(report.first_count, 8)
        self.assertEqual(report.second_count, 6)
        self.assertEqual(report.overlap_count, 2)
        self.assertEqual(
            report.windows,
            (
                OverlapWindow(utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 1)),
                OverlapWindow(utc(2024, 1, 1, 1, 0), utc(2024, 1, 1, 1, 1)),
            ),
        )
        self.assertEqual((report.start, report.end), (MONDAY, MONDAY + timedelta(hours=2)))

    def test_consecutive_shared_minutes_merge_into_windows(self):
        report = compare_schedules("0-9 * * * *", "5-14 * * * *", MONDAY, MONDAY + timedelta(hours=2))
        self.assertEqual(report.overlap_count, 10)
        self.assertEqual(
            report.windows,
            (
                OverlapWindow(utc(2024, 1, 1, 0, 5), utc(2024, 1, 1, 0, 10)),
                OverlapWindow(utc(2024, 1, 1, 1, 5), utc(2024, 1, 1, 1, 10)),
            ),
        )
        self.assertEqual([window.firings for window in report.windows], [5, 5])

    def test_windows_span_hour_and_day_boundaries(self):
        report = compare_schedules("* * * * *", "58,59,0,1 23,0 * * *", MONDAY, MONDAY + timedelta(days=2))
        self.assertEqual(
            report.windows,
            (
                OverlapWindow(utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 2)),
                OverlapWindow(utc(2024, 1, 1, 0, 58), utc(2024, 1, 1, 1, 0)),
                OverlapWindow(utc(2024, 1, 1, 23, 0), utc(2024, 1, 1, 23, 2)),
                OverlapWindow(utc(2024, 1, 1, 23, 58), utc(2024, 1, 2, 0, 2)),
                OverlapWindow(utc(2024, 1, 2, 0, 58), utc(2024, 1, 2, 1, 0)),
                OverlapWindow(utc(2024, 1, 2, 23, 0), utc(2024, 1, 2, 23, 2)),
                OverlapWindow(utc(2024, 1, 2, 23, 58), utc(2024, 1, 3, 0, 0)),
            ),
        )
        self.assertEqual(report.overlap_count, sum(window.firings for window in report.windows))

    def test_disjoint_schedules_have_no_windows(self):
        report = compare_schedules("0 9 * * 1-5", "0 9 * * 0,6", MONDAY, MONDAY + timedelta(days=7))
        self.assertEqual((report.first_count, report.second_count), (5, 2))
        self.assertEqual(report.overlap_count, 0)
        self.assertEqual(report.windows, ())

    def test_empty_interval(self):
        report = compare_schedules("* * * * *", "* * * * *", MONDAY, MONDAY)
        self.assertEqual((report.first_count, report.second_count, report.overlap_count), (0, 0, 0))
        self.assertEqual(report.windows, ())

    def test_is_deterministic_and_symmetric(self):
        args = (MONDAY, MONDAY + timedelta(days=3))
        first = compare_schedules("*/7 */3 * * *", "*/5 * * * 1,3", *args)
        again = compare_schedules(parse_cron("*/7 */3 * * *"), parse_cron("*/5 * * * 1,3"), *args)
        swapped = compare_schedules("*/5 * * * 1,3", "*/7 */3 * * *", *args)
        self.assertEqual(first, again)
        self.assertEqual(first.windows, swapped.windows)
        self.assertEqual(first.overlap_count, swapped.overlap_count)
        starts = [window.start for window in first.windows]
        self.assertEqual(starts, sorted(starts))

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            compare_schedules(None, "* * * * *", MONDAY, MONDAY)
        with self.assertRaises(TypeError):
            compare_schedules("* * * * *", 3.5, MONDAY, MONDAY)
        with self.assertRaises(ValueError):
            compare_schedules("* * * * *", "* * *", MONDAY, MONDAY)
        with self.assertRaises(ValueError):
            compare_schedules("* * * * *", "* * * * *", MONDAY + timedelta(days=1), MONDAY)

    def test_schedule_is_immutable(self):
        schedule = parse_cron("* * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        with self.assertRaises(AttributeError):
            schedule.minutes = (1,)


if __name__ == "__main__":
    unittest.main()
