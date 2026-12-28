import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_067 import (
    MAX_INTERVAL,
    CronWindowError,
    OverlapWindow,
    compare_schedules,
    firing_times,
    parse_cron,
)

UTC = timezone.utc


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_cover_full_ranges(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, frozenset(range(60)))
        self.assertEqual(schedule.hours, frozenset(range(24)))
        self.assertEqual(schedule.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(schedule.months, frozenset(range(1, 13)))
        self.assertEqual(schedule.days_of_week, frozenset(range(7)))
        self.assertFalse(schedule.dom_restricted)
        self.assertFalse(schedule.dow_restricted)

    def test_lists_ranges_and_steps(self) -> None:
        schedule = parse_cron("0,30 9-17/4 */10 1-3 1-5")
        self.assertEqual(schedule.minutes, frozenset({0, 30}))
        self.assertEqual(schedule.hours, frozenset({9, 13, 17}))
        self.assertEqual(schedule.days_of_month, frozenset({1, 11, 21, 31}))
        self.assertEqual(schedule.months, frozenset({1, 2, 3}))
        self.assertEqual(schedule.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertFalse(schedule.dom_restricted)
        self.assertTrue(schedule.dow_restricted)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, frozenset({50, 55}))

    def test_boundary_values_and_sunday_alias(self) -> None:
        schedule = parse_cron("59 23 31 12 7")
        self.assertEqual(schedule.minutes, frozenset({59}))
        self.assertEqual(schedule.hours, frozenset({23}))
        self.assertEqual(schedule.days_of_month, frozenset({31}))
        self.assertEqual(schedule.months, frozenset({12}))
        self.assertEqual(schedule.days_of_week, frozenset({0}))

    def test_normalises_whitespace_in_expression(self) -> None:
        self.assertEqual(parse_cron("  0\t12  * * *\n").expression, "0 12 * * *")

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(FrozenInstanceError):
            schedule.minutes = frozenset()  # type: ignore[misc]

    def test_rejects_malformed_expressions(self) -> None:
        malformed = [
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
            "-1 * * * *",
            "5-1 * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "1-/2 * * * *",
            "1,,2 * * * *",
            "a * * * *",
            "* * * JAN *",
            "* * * * MON",
            "1.5 * * * *",
            "١ * * * *",
            "@daily",
        ]
        for expression in malformed:
            with self.subTest(expression=expression):
                with self.assertRaises(CronWindowError):
                    parse_cron(expression)

    def test_error_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("bad")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_cron(None)  # type: ignore[arg-type]


class TestMatches(unittest.TestCase):
    def test_matches_ignores_seconds(self) -> None:
        schedule = parse_cron("15 10 * * *")
        self.assertTrue(schedule.matches(utc(2026, 1, 5, 10, 15, 42)))
        self.assertFalse(schedule.matches(utc(2026, 1, 5, 10, 16)))

    def test_restricted_dom_and_dow_match_either(self) -> None:
        # 2026-01-13 is a Tuesday, 2026-01-12 a Monday, 2026-01-14 a Wednesday.
        schedule = parse_cron("0 0 13 * 1")
        self.assertTrue(schedule.matches_day(utc(2026, 1, 13)))
        self.assertTrue(schedule.matches_day(utc(2026, 1, 12)))
        self.assertFalse(schedule.matches_day(utc(2026, 1, 14)))

    def test_single_restricted_day_field_must_match(self) -> None:
        schedule = parse_cron("0 0 13 * *")
        self.assertTrue(schedule.matches_day(utc(2026, 1, 13)))
        self.assertFalse(schedule.matches_day(utc(2026, 1, 12)))

    def test_month_is_always_required(self) -> None:
        schedule = parse_cron("0 0 13 2 1")
        self.assertFalse(schedule.matches_day(utc(2026, 1, 13)))
        self.assertTrue(schedule.matches_day(utc(2026, 2, 13)))


class TestFiringTimes(unittest.TestCase):
    def test_hourly_firings_in_half_open_interval(self) -> None:
        times = firing_times("0 * * * *", utc(2026, 3, 1, 0), utc(2026, 3, 1, 3))
        self.assertEqual(times, (utc(2026, 3, 1, 0), utc(2026, 3, 1, 1), utc(2026, 3, 1, 2)))

    def test_start_with_seconds_skips_that_minute(self) -> None:
        times = firing_times("* * * * *", utc(2026, 3, 1, 0, 0, 30), utc(2026, 3, 1, 0, 3))
        self.assertEqual(times, (utc(2026, 3, 1, 0, 1), utc(2026, 3, 1, 0, 2)))

    def test_empty_interval_has_no_firings(self) -> None:
        moment = utc(2026, 3, 1)
        self.assertEqual(firing_times("* * * * *", moment, moment), ())

    def test_never_existing_date_never_fires(self) -> None:
        self.assertEqual(firing_times("0 0 30 2 *", utc(2026, 1, 1), utc(2026, 12, 31)), ())

    def test_leap_day(self) -> None:
        times = firing_times("0 12 29 2 *", utc(2028, 1, 1), utc(2028, 12, 31))
        self.assertEqual(times, (utc(2028, 2, 29, 12),))

    def test_crosses_year_boundary_in_order(self) -> None:
        times = firing_times("59 23 31 12 *", utc(2026, 12, 31), utc(2027, 1, 1, 0, 1))
        self.assertEqual(times, (utc(2026, 12, 31, 23, 59),))
        times = firing_times("0 0 * * *", utc(2026, 12, 30, 12), utc(2027, 1, 2))
        self.assertEqual(times, (utc(2026, 12, 31), utc(2027, 1, 1)))

    def test_accepts_parsed_schedule_and_other_utc_tzinfo(self) -> None:
        zero = timezone(timedelta(0), "Z")
        times = firing_times(
            parse_cron("30 6 * * *"),
            datetime(2026, 5, 1, tzinfo=zero),
            datetime(2026, 5, 3, tzinfo=zero),
        )
        self.assertEqual(times, (utc(2026, 5, 1, 6, 30), utc(2026, 5, 2, 6, 30)))
        self.assertIs(times[0].tzinfo, UTC)

    def test_full_maximum_interval_is_accepted(self) -> None:
        start = utc(2026, 1, 1)
        times = firing_times("0 0 1 * *", start, start + MAX_INTERVAL)
        self.assertEqual(len(times), 13)

    def test_rejects_invalid_intervals(self) -> None:
        start = utc(2026, 1, 1)
        cases = [
            (start, start - timedelta(minutes=1)),
            (start, start + MAX_INTERVAL + timedelta(minutes=1)),
            (datetime(2026, 1, 1), start),
            (start, datetime(2026, 1, 2)),
            (start, datetime(2026, 1, 2, tzinfo=timezone(timedelta(hours=2)))),
        ]
        for begin, end in cases:
            with self.subTest(begin=begin, end=end):
                with self.assertRaises(CronWindowError):
                    firing_times("* * * * *", begin, end)

    def test_rejects_non_datetime_bounds(self) -> None:
        with self.assertRaises(TypeError):
            firing_times("* * * * *", "2026-01-01", utc(2026, 1, 2))  # type: ignore[arg-type]

    def test_rejects_malformed_schedule(self) -> None:
        with self.assertRaises(CronWindowError):
            firing_times("* * *", utc(2026, 1, 1), utc(2026, 1, 2))


class TestCompareSchedules(unittest.TestCase):
    def test_counts_and_overlaps(self) -> None:
        report = compare_schedules(
            "*/15 * * * *", "0,30 * * * *", utc(2026, 6, 1, 9), utc(2026, 6, 1, 11)
        )
        self.assertEqual(report.first_count, 8)
        self.assertEqual(report.second_count, 4)
        self.assertEqual(report.overlap_count, 4)
        self.assertEqual(
            [window.start for window in report.overlaps],
            [utc(2026, 6, 1, 9), utc(2026, 6, 1, 9, 30), utc(2026, 6, 1, 10), utc(2026, 6, 1, 10, 30)],
        )
        self.assertTrue(all(window.firings == 1 for window in report.overlaps))
        self.assertEqual(report.start, utc(2026, 6, 1, 9))
        self.assertEqual(report.end, utc(2026, 6, 1, 11))

    def test_consecutive_shared_minutes_merge_into_windows(self) -> None:
        report = compare_schedules(
            "0-9 12 * * *", "5-14 12 * * *", utc(2026, 6, 1), utc(2026, 6, 3)
        )
        self.assertEqual(report.first_count, 20)
        self.assertEqual(report.second_count, 20)
        self.assertEqual(report.overlap_count, 10)
        self.assertEqual(
            report.overlaps,
            (
                OverlapWindow(utc(2026, 6, 1, 12, 5), utc(2026, 6, 1, 12, 10), 5),
                OverlapWindow(utc(2026, 6, 2, 12, 5), utc(2026, 6, 2, 12, 10), 5),
            ),
        )

    def test_window_ending_at_midnight(self) -> None:
        report = compare_schedules(
            "* * * * *", "58,59 23 * * *", utc(2026, 6, 1, 23), utc(2026, 6, 2, 0, 1)
        )
        self.assertEqual(
            report.overlaps,
            (OverlapWindow(utc(2026, 6, 1, 23, 58), utc(2026, 6, 2), 2),),
        )

    def test_disjoint_schedules_have_no_overlap(self) -> None:
        report = compare_schedules("0 * * * *", "30 * * * *", utc(2026, 6, 1), utc(2026, 6, 2))
        self.assertEqual((report.first_count, report.second_count), (24, 24))
        self.assertEqual(report.overlap_count, 0)
        self.assertEqual(report.overlaps, ())

    def test_empty_interval(self) -> None:
        moment = utc(2026, 6, 1)
        report = compare_schedules("* * * * *", "* * * * *", moment, moment)
        self.assertEqual((report.first_count, report.second_count, report.overlap_count), (0, 0, 0))
        self.assertEqual(report.overlaps, ())

    def test_identical_schedules_overlap_completely(self) -> None:
        report = compare_schedules(
            "* * * * *", parse_cron("* * * * *"), utc(2026, 6, 1), utc(2026, 6, 1, 1)
        )
        self.assertEqual(report.overlap_count, 60)
        self.assertEqual(report.overlaps, (OverlapWindow(utc(2026, 6, 1), utc(2026, 6, 1, 1), 60),))

    def test_is_deterministic_and_symmetric(self) -> None:
        args = (utc(2026, 1, 1), utc(2026, 2, 1))
        first = compare_schedules("*/7 */3 * * 1-5", "0-20 9 1,15 * *", *args)
        second = compare_schedules("*/7 */3 * * 1-5", "0-20 9 1,15 * *", *args)
        swapped = compare_schedules("0-20 9 1,15 * *", "*/7 */3 * * 1-5", *args)
        self.assertEqual(first, second)
        self.assertEqual(first.overlaps, swapped.overlaps)
        starts = [window.start for window in first.overlaps]
        self.assertEqual(starts, sorted(starts))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(CronWindowError):
            compare_schedules("* * * * *", "", utc(2026, 1, 1), utc(2026, 1, 2))
        with self.assertRaises(CronWindowError):
            compare_schedules("* * * * *", "* * * * *", utc(2026, 1, 2), utc(2026, 1, 1))
        with self.assertRaises(TypeError):
            compare_schedules("* * * * *", 5, utc(2026, 1, 1), utc(2026, 1, 2))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
