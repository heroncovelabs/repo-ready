import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_007 import (
    MAX_SPAN_DAYS,
    CronSchedule,
    OverlapWindow,
    count_firings,
    firing_times,
    overlap_windows,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_parses_star_fields(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, frozenset(range(60)))
        self.assertEqual(schedule.hours, frozenset(range(24)))
        self.assertEqual(schedule.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(schedule.months, frozenset(range(1, 13)))
        self.assertEqual(schedule.days_of_week, frozenset(range(7)))
        self.assertTrue(schedule.dom_star)
        self.assertTrue(schedule.dow_star)

    def test_parses_step_range_and_list(self) -> None:
        schedule = parse_cron("*/15 9-11,14 1,15 */3 1-5")
        self.assertEqual(schedule.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(schedule.hours, frozenset({9, 10, 11, 14}))
        self.assertEqual(schedule.days_of_month, frozenset({1, 15}))
        self.assertEqual(schedule.months, frozenset({1, 4, 7, 10}))
        self.assertEqual(schedule.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertFalse(schedule.dom_star)
        self.assertFalse(schedule.dow_star)

    def test_single_value_with_step_runs_to_field_max(self) -> None:
        schedule = parse_cron("5/20 * * * *")
        self.assertEqual(schedule.minutes, frozenset({5, 25, 45}))

    def test_sunday_seven_normalises_to_zero(self) -> None:
        schedule = parse_cron("0 0 * * 7")
        self.assertEqual(schedule.days_of_week, frozenset({0}))

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_cron("  0\t3  * *   1 ").minutes, frozenset({0}))

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("0 0 * * *")
        with self.assertRaises(FrozenInstanceError):
            schedule.minutes = frozenset()  # type: ignore[misc]

    def test_wrong_field_count_raises(self) -> None:
        for bad in ("", "* * * *", "* * * * * *", "@daily"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron(None)  # type: ignore[arg-type]

    def test_out_of_range_values_raise(self) -> None:
        for bad in ("60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *", "* * * 13 *", "* * * * 8"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_malformed_items_raise(self) -> None:
        for bad in (
            "a * * * *",
            "-1 * * * *",
            "1- * * * *",
            "5-1 * * * *",
            "*/0 * * * *",
            "*/x * * * *",
            "*/ * * * *",
            "1,,2 * * * *",
            "1.5 * * * *",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)


class TestFiringTimes(unittest.TestCase):
    def test_every_fifteen_minutes(self) -> None:
        times = firing_times(parse_cron("*/15 * * * *"), utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 1, 0))
        self.assertEqual(times, [utc(2024, 1, 1, 0, m) for m in (0, 15, 30, 45)])

    def test_end_is_exclusive_and_start_inclusive(self) -> None:
        schedule = parse_cron("0 * * * *")
        self.assertEqual(
            firing_times(schedule, utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 2, 0)),
            [utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 1, 0)],
        )

    def test_start_mid_minute_rounds_up(self) -> None:
        schedule = parse_cron("* * * * *")
        start = datetime(2024, 1, 1, 0, 0, 30, tzinfo=UTC)
        times = firing_times(schedule, start, utc(2024, 1, 1, 0, 2))
        self.assertEqual(times, [utc(2024, 1, 1, 0, 1)])

    def test_empty_when_no_minute_fits(self) -> None:
        schedule = parse_cron("30 12 * * *")
        self.assertEqual(firing_times(schedule, utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 12, 30)), [])

    def test_day_of_month_and_weekday_or_rule(self) -> None:
        # 2024-01-01 is a Monday.  Day 15 OR Friday (5).
        schedule = parse_cron("0 0 15 * 5")
        times = firing_times(schedule, utc(2024, 1, 1), utc(2024, 1, 17))
        self.assertEqual([t.day for t in times], [5, 12, 15])

    def test_weekday_only_when_dom_is_star(self) -> None:
        schedule = parse_cron("0 0 * * 1")
        times = firing_times(schedule, utc(2024, 1, 1), utc(2024, 1, 15))
        self.assertEqual([t.day for t in times], [1, 8])

    def test_dom_only_when_dow_is_star(self) -> None:
        schedule = parse_cron("0 0 2 * *")
        times = firing_times(schedule, utc(2024, 1, 1), utc(2024, 3, 1))
        self.assertEqual([t.month for t in times], [1, 2])

    def test_sunday_matches_zero_and_seven(self) -> None:
        # 2024-01-07 is a Sunday.
        for expr in ("0 0 * * 0", "0 0 * * 7"):
            with self.subTest(expr=expr):
                times = firing_times(parse_cron(expr), utc(2024, 1, 1), utc(2024, 1, 8))
                self.assertEqual([t.day for t in times], [7])

    def test_month_restriction(self) -> None:
        schedule = parse_cron("0 0 1 6 *")
        times = firing_times(schedule, utc(2024, 1, 1), utc(2025, 1, 1))
        self.assertEqual(times, [utc(2024, 6, 1)])

    def test_leap_day_only_in_leap_year(self) -> None:
        schedule = parse_cron("0 0 29 2 *")
        self.assertEqual(
            firing_times(schedule, utc(2023, 6, 1), utc(2024, 3, 1)),
            [utc(2024, 2, 29)],
        )

    def test_empty_interval_raises(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(ValueError):
            firing_times(schedule, utc(2024, 1, 1), utc(2024, 1, 1))

    def test_reversed_interval_raises(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(ValueError):
            firing_times(schedule, utc(2024, 1, 2), utc(2024, 1, 1))

    def test_naive_datetime_raises(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(ValueError):
            firing_times(schedule, datetime(2024, 1, 1), utc(2024, 1, 2))

    def test_non_utc_offset_raises(self) -> None:
        schedule = parse_cron("* * * * *")
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(ValueError):
            firing_times(schedule, datetime(2024, 1, 1, tzinfo=plus_one), utc(2024, 1, 2))

    def test_non_datetime_raises(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(ValueError):
            firing_times(schedule, "2024-01-01", utc(2024, 1, 2))  # type: ignore[arg-type]

    def test_non_schedule_raises(self) -> None:
        with self.assertRaises(ValueError):
            firing_times("* * * * *", utc(2024, 1, 1), utc(2024, 1, 2))  # type: ignore[arg-type]

    def test_span_limit_is_enforced(self) -> None:
        schedule = parse_cron("0 0 * * *")
        start = utc(2024, 1, 1)
        at_limit = start + timedelta(days=MAX_SPAN_DAYS)
        self.assertEqual(len(firing_times(schedule, start, at_limit)), MAX_SPAN_DAYS)
        with self.assertRaises(ValueError):
            firing_times(schedule, start, at_limit + timedelta(minutes=1))


class TestCountFirings(unittest.TestCase):
    def test_hourly_over_a_day(self) -> None:
        schedule = parse_cron("0 * * * *")
        self.assertEqual(count_firings(schedule, utc(2024, 1, 1), utc(2024, 1, 2)), 24)

    def test_zero_when_no_firings(self) -> None:
        schedule = parse_cron("0 0 30 2 *")
        self.assertEqual(count_firings(schedule, utc(2024, 1, 1), utc(2025, 1, 1)), 0)

    def test_matches_length_of_firing_times(self) -> None:
        schedule = parse_cron("*/7 3,4 * * 1-5")
        start, end = utc(2024, 2, 1), utc(2024, 3, 1)
        self.assertEqual(count_firings(schedule, start, end), len(firing_times(schedule, start, end)))


class TestOverlapWindows(unittest.TestCase):
    def test_no_overlap_gives_empty_list(self) -> None:
        windows = overlap_windows(
            parse_cron("0 * * * *"), parse_cron("30 * * * *"), utc(2024, 1, 1), utc(2024, 1, 2)
        )
        self.assertEqual(windows, [])

    def test_single_coinciding_minute(self) -> None:
        windows = overlap_windows(
            parse_cron("0 * * * *"), parse_cron("0 12 * * *"), utc(2024, 1, 1), utc(2024, 1, 2)
        )
        self.assertEqual(
            windows,
            [OverlapWindow(start=utc(2024, 1, 1, 12, 0), end=utc(2024, 1, 1, 12, 1), firings=1)],
        )

    def test_consecutive_minutes_merge(self) -> None:
        windows = overlap_windows(
            parse_cron("* 10-11 * * *"), parse_cron("0-14 10 * * *"), utc(2024, 1, 1), utc(2024, 1, 2)
        )
        self.assertEqual(
            windows,
            [OverlapWindow(start=utc(2024, 1, 1, 10, 0), end=utc(2024, 1, 1, 10, 15), firings=15)],
        )

    def test_separate_runs_stay_separate(self) -> None:
        windows = overlap_windows(
            parse_cron("*/10 * * * *"), parse_cron("0-5,20-25 * * * *"), utc(2024, 1, 1), utc(2024, 1, 1, 1)
        )
        # Coinciding minutes are 0 and 20; they are not adjacent, so two windows.
        self.assertEqual(
            windows,
            [
                OverlapWindow(utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 1), 1),
                OverlapWindow(utc(2024, 1, 1, 0, 20), utc(2024, 1, 1, 0, 21), 1),
            ],
        )

    def test_window_end_is_exclusive_and_bounded_by_interval(self) -> None:
        windows = overlap_windows(
            parse_cron("* * * * *"), parse_cron("* * * * *"), utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 3)
        )
        self.assertEqual(
            windows,
            [OverlapWindow(start=utc(2024, 1, 1, 0, 0), end=utc(2024, 1, 1, 0, 3), firings=3)],
        )

    def test_identical_schedules_overlap_fully(self) -> None:
        schedule = parse_cron("0 9 * * 1-5")
        windows = overlap_windows(schedule, schedule, utc(2024, 1, 1), utc(2024, 1, 8))
        self.assertEqual([w.start.day for w in windows], [1, 2, 3, 4, 5])
        self.assertTrue(all(w.firings == 1 for w in windows))

    def test_invalid_interval_raises(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(ValueError):
            overlap_windows(schedule, schedule, utc(2024, 1, 2), utc(2024, 1, 1))


class TestAwkwardCases(unittest.TestCase):
    def test_stepped_range_selects_start_then_every_step(self) -> None:
        self.assertEqual(parse_cron("1-30/5 * * * *").minutes, frozenset({1, 6, 11, 16, 21, 26}))

    def test_range_with_step_past_end_keeps_only_in_range_values(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 1-7/3").days_of_week, frozenset({0, 1, 4}))

    def test_last_minute_of_year_fires_once(self) -> None:
        times = firing_times(parse_cron("59 23 31 12 *"), utc(2024, 1, 1), utc(2025, 1, 1))
        self.assertEqual(times, [utc(2024, 12, 31, 23, 59)])

    def test_adjacent_minutes_across_hour_boundary_merge(self) -> None:
        # Both fire at 00:00, 00:59, 01:00 and 01:59; 00:59 and 01:00 are adjacent.
        windows = overlap_windows(
            parse_cron("0,59 * * * *"), parse_cron("0,59 0-1 * * *"), utc(2024, 1, 1), utc(2024, 1, 1, 2)
        )
        self.assertEqual(
            windows,
            [
                OverlapWindow(start=utc(2024, 1, 1, 0, 0), end=utc(2024, 1, 1, 0, 1), firings=1),
                OverlapWindow(start=utc(2024, 1, 1, 0, 59), end=utc(2024, 1, 1, 1, 1), firings=2),
                OverlapWindow(start=utc(2024, 1, 1, 1, 59), end=utc(2024, 1, 1, 2, 0), firings=1),
            ],
        )

    def test_overlap_truncated_by_interval_end(self) -> None:
        windows = overlap_windows(
            parse_cron("0-59 10 * * *"), parse_cron("* 10 * * *"), utc(2024, 1, 1, 10, 0), utc(2024, 1, 1, 10, 4)
        )
        self.assertEqual(
            windows,
            [OverlapWindow(start=utc(2024, 1, 1, 10, 0), end=utc(2024, 1, 1, 10, 4), firings=4)],
        )

    def test_dom_or_rule_with_sunday_seven(self) -> None:
        # 2024-01-07 is a Sunday and 2024-01-15 is day 15: both fire under "15 OR Sunday(7)".
        times = firing_times(parse_cron("0 0 15 * 7"), utc(2024, 1, 1), utc(2024, 1, 16))
        self.assertEqual([t.day for t in times], [7, 14, 15])


if __name__ == "__main__":
    unittest.main()
