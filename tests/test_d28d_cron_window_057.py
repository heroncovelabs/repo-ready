import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_057 import (
    MAX_INTERVAL,
    CronWindowError,
    OverlapReport,
    OverlapWindow,
    compare_schedules,
    firing_times,
    parse_cron,
)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_lists_ranges_and_steps(self) -> None:
        schedule = parse_cron(" 5,1-3\t*/6 10-20/5 * 5-7 ")
        self.assertEqual(schedule.minutes, {1, 2, 3, 5})
        self.assertEqual(schedule.hours, {0, 6, 12, 18})
        self.assertEqual(schedule.days_of_month, {10, 15, 20})
        self.assertEqual(schedule.months, set(range(1, 13)))
        self.assertEqual(schedule.days_of_week, {5, 6, 0})

    def test_rejects_malformed_expressions(self) -> None:
        bad = (
            "", "   ", "* * * *", "* * * * * *", "@daily", None,
            "60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *",
            "* * * 0 *", "* * * 13 *", "* * * * 8", "* * * JAN *",
            "5-1 * * * *", "*/0 * * * *", "*/60 * * * *", "5/2 * * * *",
            "1, * * * *", ",1 * * * *", "1- * * * *", "-1 * * * *",
            "001 * * * *", "\u0661 * * * *", "* * * * *\n", "*\n* * * *",
        )
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(CronWindowError):
                    parse_cron(expression)

    def test_rejects_invalid_hand_built_schedule(self) -> None:
        schedule = parse_cron("* * * * *")
        for change in (
            {"minutes": frozenset()},
            {"minutes": frozenset({60})},
            {"hours": {1}},
            {"days_of_week": frozenset({7})},
            {"months": frozenset({True})},
            {"either_day": 1},
        ):
            with self.subTest(change=change):
                with self.assertRaises(CronWindowError):
                    replace(schedule, **change)


class TestFiringTimes(unittest.TestCase):
    def test_interval_is_half_open(self) -> None:
        times = firing_times("*/15 * * * *", utc(2026, 1, 1), utc(2026, 1, 1, 0, 30))
        self.assertEqual(times, (utc(2026, 1, 1), utc(2026, 1, 1, 0, 15)))

    def test_partial_minute_start(self) -> None:
        times = firing_times("* * * * *", utc(2026, 1, 1, 0, 0, 1), utc(2026, 1, 1, 0, 2))
        self.assertEqual(times, (utc(2026, 1, 1, 0, 1),))

    def test_day_fields(self) -> None:
        start, end = utc(2026, 1, 1), utc(2026, 2, 1)
        # Either: the 13th or any Friday (2, 9, 16, 23, 30 January 2026).
        either = firing_times("0 0 13 * 5", start, end)
        self.assertEqual([t.day for t in either], [2, 9, 13, 16, 23, 30])
        # A leading '*' means both must match: odd days that are Fridays.
        both = firing_times("0 0 */2 * 5", start, end)
        self.assertEqual([t.day for t in both], [9, 23])

    def test_impossible_date_never_fires(self) -> None:
        self.assertEqual(firing_times("0 0 31 2 *", utc(2026, 1, 1), utc(2027, 1, 1)), ())

    def test_interval_limit(self) -> None:
        start = utc(2028, 1, 1)
        self.assertEqual(len(firing_times("0 0 * * *", start, start + MAX_INTERVAL)), 366)
        with self.assertRaises(CronWindowError):
            firing_times("0 0 * * *", start, start + MAX_INTERVAL + timedelta(microseconds=1))

    def test_rejects_invalid_interval(self) -> None:
        good = utc(2026, 1, 1)
        plus_one = datetime(2026, 1, 2, tzinfo=timezone(timedelta(hours=1)))
        for start, end in (
            (datetime(2026, 1, 1), good),
            (good, plus_one),
            (good, "2026-01-02"),
            (None, good),
            (good, good - timedelta(microseconds=1)),
        ):
            with self.subTest(start=start, end=end):
                with self.assertRaises(CronWindowError):
                    firing_times("* * * * *", start, end)


class TestCompareSchedules(unittest.TestCase):
    def test_counts_and_merged_windows(self) -> None:
        report = compare_schedules(
            "0-2,10 0 * * *", "1-5,10 0 * * *", utc(2026, 1, 1), utc(2026, 1, 2)
        )
        self.assertEqual((report.first_count, report.second_count), (4, 6))
        self.assertEqual(report.overlap_count, 3)
        self.assertEqual(
            report.windows,
            (
                OverlapWindow(utc(2026, 1, 1, 0, 1), utc(2026, 1, 1, 0, 3)),
                OverlapWindow(utc(2026, 1, 1, 0, 10), utc(2026, 1, 1, 0, 11)),
            ),
        )

    def test_empty_interval(self) -> None:
        now = utc(2026, 1, 1)
        self.assertEqual(
            compare_schedules("* * * * *", "* * * * *", now, now),
            OverlapReport(0, 0, 0, ()),
        )

    def test_window_is_clipped_at_datetime_max(self) -> None:
        end = datetime.max.replace(tzinfo=timezone.utc)
        start = utc(9999, 12, 31, 23, 59)
        report = compare_schedules("* * * * *", "* * * * *", start, end)
        self.assertEqual(report.windows, (OverlapWindow(start, end),))


if __name__ == "__main__":
    unittest.main()
