import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_027 import (
    MAX_INTERVAL,
    CronWindowReport,
    OverlapWindow,
    compute_cron_window,
    firing_times,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_cover_full_ranges(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, tuple(range(60)))
        self.assertEqual(schedule.hours, tuple(range(24)))
        self.assertEqual(schedule.days_of_month, tuple(range(1, 32)))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.days_of_week, tuple(range(7)))
        self.assertFalse(schedule.day_of_month_restricted)
        self.assertFalse(schedule.day_of_week_restricted)

    def test_lists_ranges_and_steps(self) -> None:
        schedule = parse_cron("*/15 9-17/4 1,15 1-3 5/1")
        self.assertEqual(schedule.minutes, (0, 15, 30, 45))
        self.assertEqual(schedule.hours, (9, 13, 17))
        self.assertEqual(schedule.days_of_month, (1, 15))
        self.assertEqual(schedule.months, (1, 2, 3))
        self.assertEqual(schedule.days_of_week, (0, 5, 6))
        self.assertTrue(schedule.day_of_month_restricted)
        self.assertTrue(schedule.day_of_week_restricted)

    def test_values_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(parse_cron("30,5,5,10-12 * * * *").minutes, (5, 10, 11, 12, 30))

    def test_sunday_seven_normalises_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 0,7").days_of_week, (0,))

    def test_boundary_values_accepted(self) -> None:
        schedule = parse_cron("0,59 0,23 1,31 1,12 0,6")
        self.assertEqual(schedule.minutes, (0, 59))
        self.assertEqual(schedule.hours, (0, 23))
        self.assertEqual(schedule.days_of_month, (1, 31))
        self.assertEqual(schedule.months, (1, 12))
        self.assertEqual(schedule.days_of_week, (0, 6))

    def test_expression_whitespace_is_normalised(self) -> None:
        self.assertEqual(parse_cron("  0   12 * *\t1 ").expression, "0 12 * * 1")

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(FrozenInstanceError):
            schedule.minutes = (1,)  # type: ignore[misc]

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_cron(None)  # type: ignore[arg-type]

    def test_rejects_wrong_field_count(self) -> None:
        for expression in ("", "   ", "* * * *", "* * * * * *"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "5 fields"):
                    parse_cron(expression)

    def test_rejects_malformed_fields(self) -> None:
        bad = [
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "*/0 * * * *",
            "5-1 * * * *",
            "1,,2 * * * *",
            "-1 * * * *",
            "1-2-3 * * * *",
            "a * * * *",
            "* * * JAN *",
            "+1 * * * *",
            "*/ * * * *",
            "*-5 * * * *",
            "١ * * * *",
        ]
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_cron(expression)


class TestMatching(unittest.TestCase):
    def test_day_of_month_or_week_when_both_restricted(self) -> None:
        # 2026-01-01 is a Thursday, 2026-01-05 a Monday.
        schedule = parse_cron("0 0 1 * 1")
        self.assertTrue(schedule.matches(utc(2026, 1, 1)))
        self.assertTrue(schedule.matches(utc(2026, 1, 5)))
        self.assertFalse(schedule.matches(utc(2026, 1, 2)))

    def test_day_of_month_and_week_when_one_is_wildcard(self) -> None:
        schedule = parse_cron("0 0 1 * *")
        self.assertTrue(schedule.matches(utc(2026, 1, 1)))
        self.assertFalse(schedule.matches(utc(2026, 1, 5)))
        weekly = parse_cron("0 0 */2 * 1")
        self.assertFalse(weekly.matches(utc(2026, 1, 1)))
        self.assertTrue(weekly.matches(utc(2026, 1, 5)))
        self.assertFalse(weekly.matches(utc(2026, 1, 12)))

    def test_minute_and_hour_must_match(self) -> None:
        schedule = parse_cron("30 6 * * *")
        self.assertTrue(schedule.matches(utc(2026, 3, 1, 6, 30)))
        self.assertFalse(schedule.matches(utc(2026, 3, 1, 6, 31)))
        self.assertFalse(schedule.matches(utc(2026, 3, 1, 7, 30)))


class TestFiringTimes(unittest.TestCase):
    def test_lists_firings_in_order_with_exclusive_end(self) -> None:
        times = firing_times("0 */6 * * *", utc(2026, 1, 1), utc(2026, 1, 2))
        self.assertEqual(
            times,
            (utc(2026, 1, 1, 0), utc(2026, 1, 1, 6), utc(2026, 1, 1, 12), utc(2026, 1, 1, 18)),
        )

    def test_start_is_inclusive_mid_day(self) -> None:
        times = firing_times("0 * * * *", utc(2026, 1, 1, 22), utc(2026, 1, 2, 2))
        self.assertEqual(times, tuple(utc(2026, 1, 1, 22) + timedelta(hours=h) for h in range(4)))

    def test_empty_interval(self) -> None:
        self.assertEqual(firing_times("* * * * *", utc(2026, 1, 1), utc(2026, 1, 1)), ())

    def test_impossible_date_never_fires(self) -> None:
        self.assertEqual(firing_times("0 0 30 2 *", utc(2026, 1, 1), utc(2026, 12, 31)), ())

    def test_leap_day(self) -> None:
        times = firing_times("0 0 29 2 *", utc(2028, 1, 1), utc(2028, 12, 31))
        self.assertEqual(times, (utc(2028, 2, 29),))

    def test_accepts_non_utc_named_zero_offset(self) -> None:
        zero = timezone(timedelta(0), "Z")
        start = datetime(2026, 1, 1, tzinfo=zero)
        times = firing_times("0 0 * * *", start, start + timedelta(days=2))
        self.assertEqual(times, (utc(2026, 1, 1), utc(2026, 1, 2)))
        self.assertIs(times[0].tzinfo, UTC)


class TestComputeCronWindow(unittest.TestCase):
    def test_counts_and_overlaps(self) -> None:
        report = compute_cron_window(
            "*/15 * * * *", "*/10 * * * *", utc(2026, 1, 1), utc(2026, 1, 1, 2)
        )
        self.assertIsInstance(report, CronWindowReport)
        self.assertEqual(report.first_count, 8)
        self.assertEqual(report.second_count, 12)
        self.assertEqual(
            report.overlaps,
            (
                OverlapWindow(utc(2026, 1, 1, 0, 0), utc(2026, 1, 1, 0, 1), 1),
                OverlapWindow(utc(2026, 1, 1, 0, 30), utc(2026, 1, 1, 0, 31), 1),
                OverlapWindow(utc(2026, 1, 1, 1, 0), utc(2026, 1, 1, 1, 1), 1),
                OverlapWindow(utc(2026, 1, 1, 1, 30), utc(2026, 1, 1, 1, 31), 1),
            ),
        )
        self.assertEqual(report.overlap_count, 4)

    def test_consecutive_shared_minutes_merge_into_one_window(self) -> None:
        report = compute_cron_window(
            "0-9 12 * * *", "5-20 12 * * *", utc(2026, 1, 1), utc(2026, 1, 3)
        )
        self.assertEqual(report.first_count, 20)
        self.assertEqual(report.second_count, 32)
        self.assertEqual(
            report.overlaps,
            (
                OverlapWindow(utc(2026, 1, 1, 12, 5), utc(2026, 1, 1, 12, 10), 5),
                OverlapWindow(utc(2026, 1, 2, 12, 5), utc(2026, 1, 2, 12, 10), 5),
            ),
        )
        self.assertEqual(report.overlap_count, 10)

    def test_window_spans_midnight(self) -> None:
        report = compute_cron_window(
            "58,59 23 * * *", "0,1 0 * * *", utc(2026, 1, 1), utc(2026, 1, 3)
        )
        self.assertEqual(report.overlaps, ())
        merged = compute_cron_window(
            "* * * * *", "58,59 23 * * *", utc(2026, 1, 1, 23), utc(2026, 1, 2, 1)
        )
        self.assertEqual(
            merged.overlaps,
            (OverlapWindow(utc(2026, 1, 1, 23, 58), utc(2026, 1, 2, 0, 0), 2),),
        )

    def test_disjoint_schedules(self) -> None:
        report = compute_cron_window(
            "0 0 * * 1", "0 0 * * 2", utc(2026, 1, 1), utc(2026, 2, 1)
        )
        self.assertEqual(report.first_count, 4)
        self.assertEqual(report.second_count, 4)
        self.assertEqual(report.overlaps, ())
        self.assertEqual(report.overlap_count, 0)

    def test_identical_schedules_overlap_completely(self) -> None:
        report = compute_cron_window("0 9 * * *", "0 9 * * *", utc(2026, 1, 1), utc(2026, 1, 4))
        self.assertEqual(report.first_count, 3)
        self.assertEqual(report.overlap_count, 3)
        self.assertEqual([w.start for w in report.overlaps], [utc(2026, 1, d, 9) for d in (1, 2, 3)])

    def test_accepts_parsed_schedules(self) -> None:
        first = parse_cron("0 * * * *")
        report = compute_cron_window(first, "0 0 * * *", utc(2026, 1, 1), utc(2026, 1, 2))
        self.assertEqual((report.first_count, report.second_count, report.overlap_count), (24, 1, 1))

    def test_empty_interval(self) -> None:
        report = compute_cron_window("* * * * *", "* * * * *", utc(2026, 1, 1), utc(2026, 1, 1))
        self.assertEqual((report.first_count, report.second_count, report.overlaps), (0, 0, ()))

    def test_maximum_interval_is_accepted(self) -> None:
        start = utc(2026, 1, 1)
        report = compute_cron_window("0 0 1 1 *", "0 0 1 * *", start, start + MAX_INTERVAL)
        self.assertEqual((report.first_count, report.second_count), (2, 13))
        self.assertEqual(report.overlap_count, 2)

    def test_report_is_deterministic(self) -> None:
        args = ("*/7 * * * *", "*/3 * * * *", utc(2026, 1, 1), utc(2026, 1, 1, 6))
        self.assertEqual(compute_cron_window(*args), compute_cron_window(*args))

    def test_rejects_invalid_interval(self) -> None:
        start = utc(2026, 1, 1)
        cases = [
            (datetime(2026, 1, 1), start, "timezone-aware UTC"),
            (start, datetime(2026, 1, 2), "timezone-aware UTC"),
            (datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=1))), utc(2026, 1, 2), "UTC"),
            (utc(2026, 1, 1, 0, 0, 30), utc(2026, 1, 2), "whole minute"),
            (start, start.replace(microsecond=1), "whole minute"),
            (utc(2026, 1, 2), start, "before start"),
            (start, start + MAX_INTERVAL + timedelta(minutes=1), "exceed"),
        ]
        for begin, end, message in cases:
            with self.subTest(begin=begin, end=end):
                with self.assertRaisesRegex(ValueError, message):
                    compute_cron_window("* * * * *", "* * * * *", begin, end)

    def test_rejects_non_datetime_bounds(self) -> None:
        with self.assertRaises(TypeError):
            compute_cron_window("* * * * *", "* * * * *", "2026-01-01", utc(2026, 1, 2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            firing_times("* * * * *", utc(2026, 1, 1), None)  # type: ignore[arg-type]

    def test_rejects_malformed_schedules(self) -> None:
        with self.assertRaises(ValueError):
            compute_cron_window("* * * *", "* * * * *", utc(2026, 1, 1), utc(2026, 1, 2))
        with self.assertRaises(TypeError):
            compute_cron_window("* * * * *", 5, utc(2026, 1, 1), utc(2026, 1, 2))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
