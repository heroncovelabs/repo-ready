import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_107 import (
    MAX_INTERVAL,
    CronWindowReport,
    OverlapWindow,
    compare_schedules,
    count_firings,
    fire_times,
    parse_cron,
)


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


# 2026-12-28 is a Monday.
START = utc(2026, 12, 28)
ONE_DAY = START + timedelta(days=1)


class TestParseCron(unittest.TestCase):
    def test_wildcards_expand_to_full_ranges(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, frozenset(range(60)))
        self.assertEqual(cron.hours, frozenset(range(24)))
        self.assertEqual(cron.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(cron.months, frozenset(range(1, 13)))
        self.assertEqual(cron.days_of_week, frozenset(range(7)))
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_lists_ranges_and_steps(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15 1-3 1-5")
        self.assertEqual(cron.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(cron.hours, frozenset({9, 13, 17}))
        self.assertEqual(cron.days_of_month, frozenset({1, 15}))
        self.assertEqual(cron.months, frozenset({1, 2, 3}))
        self.assertEqual(cron.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertTrue(cron.dom_restricted)
        self.assertTrue(cron.dow_restricted)

    def test_single_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, frozenset({50, 55}))

    def test_boundary_values_accepted(self) -> None:
        cron = parse_cron("0,59 0,23 1,31 1,12 0,6")
        self.assertEqual(cron.minutes, frozenset({0, 59}))
        self.assertEqual(cron.days_of_month, frozenset({1, 31}))

    def test_sunday_as_seven_normalised_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_whitespace_normalised_in_expression(self) -> None:
        self.assertEqual(parse_cron("  0   12 * *\t* ").expression, "0 12 * * *")

    def test_star_step_does_not_restrict_day_fields(self) -> None:
        cron = parse_cron("0 0 */2 * */2")
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_schedule_is_frozen(self) -> None:
        cron = parse_cron("* * * * *")
        with self.assertRaises(FrozenInstanceError):
            cron.expression = "0 0 * * *"  # type: ignore[misc]

    def test_rejects_non_string(self) -> None:
        for bad in (None, 5, ["*"] * 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_cron(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_expressions(self) -> None:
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
            "*/61 * * * *",
            "1,,2 * * * *",
            "1, * * * *",
            "-1 * * * *",
            "1-2-3 * * * *",
            "a * * * *",
            "*/ * * * *",
            "1/2/3 * * * *",
            "JAN * * * *",
            "² * * * *",
        ]
        for expression in cases:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                parse_cron(expression)


class TestFireTimes(unittest.TestCase):
    def test_hourly_over_one_day(self) -> None:
        times = fire_times("0 * * * *", START, ONE_DAY)
        self.assertEqual(len(times), 24)
        self.assertEqual(times[0], START)
        self.assertEqual(times[-1], utc(2026, 12, 28, 23))
        self.assertEqual(times, sorted(times))

    def test_interval_is_half_open(self) -> None:
        times = fire_times("30 12 * * *", utc(2026, 12, 28, 12, 30), utc(2026, 12, 29, 12, 30))
        self.assertEqual(times, [utc(2026, 12, 28, 12, 30)])

    def test_empty_interval_yields_nothing(self) -> None:
        self.assertEqual(fire_times("* * * * *", START, START), [])

    def test_partial_day_start_and_end(self) -> None:
        times = fire_times("*/20 * * * *", utc(2026, 12, 28, 10, 5), utc(2026, 12, 28, 11, 1))
        self.assertEqual(
            times,
            [utc(2026, 12, 28, 10, 20), utc(2026, 12, 28, 10, 40), utc(2026, 12, 28, 11, 0)],
        )

    def test_day_of_week_filter(self) -> None:
        week = START + timedelta(days=7)
        times = fire_times("0 9 * * 1", START, week)
        self.assertEqual(times, [utc(2026, 12, 28, 9)])

    def test_dom_or_dow_when_both_restricted(self) -> None:
        # Fires on the 1st of the month or on any Monday.
        times = fire_times("0 0 1 * 1", START, utc(2027, 1, 12))
        self.assertEqual(times, [utc(2026, 12, 28), utc(2027, 1, 1), utc(2027, 1, 4), utc(2027, 1, 11)])

    def test_dom_and_dow_when_dow_is_star_step(self) -> None:
        # dow "*/1" is unrestricted, so only the day-of-month applies.
        times = fire_times("0 0 1 * */1", START, utc(2027, 1, 12))
        self.assertEqual(times, [utc(2027, 1, 1)])

    def test_leap_day_and_month_lengths(self) -> None:
        start = utc(2027, 1, 1)
        self.assertEqual(count_firings("0 0 31 * *", start, start + MAX_INTERVAL), 7)
        self.assertEqual(count_firings("0 0 29 2 *", utc(2028, 1, 1), utc(2028, 12, 31)), 1)
        self.assertEqual(count_firings("0 0 29 2 *", start, utc(2027, 12, 31)), 0)

    def test_accepts_parsed_schedule(self) -> None:
        cron = parse_cron("15 6 * * *")
        self.assertEqual(fire_times(cron, START, ONE_DAY), [utc(2026, 12, 28, 6, 15)])

    def test_maximum_interval_allowed(self) -> None:
        self.assertEqual(count_firings("0 0 * * *", START, START + MAX_INTERVAL), 366)

    def test_every_minute_count(self) -> None:
        self.assertEqual(count_firings("* * * * *", START, ONE_DAY), 1440)

    def test_non_utc_aware_offset_zero_is_accepted(self) -> None:
        zero = timezone(timedelta(0), "Z")
        start = datetime(2026, 12, 28, tzinfo=zero)
        times = fire_times("0 0 * * *", start, start + timedelta(days=1))
        self.assertEqual(times, [START])
        self.assertIs(times[0].tzinfo, timezone.utc)


class TestIntervalValidation(unittest.TestCase):
    def test_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            fire_times("* * * * *", "2026-12-28", ONE_DAY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            fire_times("* * * * *", START, None)  # type: ignore[arg-type]

    def test_rejects_naive_and_non_utc(self) -> None:
        naive = datetime(2026, 12, 28)
        plus_one = datetime(2026, 12, 28, tzinfo=timezone(timedelta(hours=1)))
        for bad in (naive, plus_one):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fire_times("* * * * *", bad, ONE_DAY)

    def test_rejects_unaligned_bounds(self) -> None:
        with self.assertRaises(ValueError):
            fire_times("* * * * *", START.replace(second=1), ONE_DAY)
        with self.assertRaises(ValueError):
            fire_times("* * * * *", START, ONE_DAY.replace(microsecond=1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            fire_times("* * * * *", ONE_DAY, START)

    def test_rejects_interval_over_maximum(self) -> None:
        with self.assertRaises(ValueError):
            fire_times("* * * * *", START, START + MAX_INTERVAL + timedelta(minutes=1))

    def test_compare_validates_both_schedules(self) -> None:
        with self.assertRaises(ValueError):
            compare_schedules("* * * * *", "bad", START, ONE_DAY)
        with self.assertRaises(TypeError):
            compare_schedules(None, "* * * * *", START, ONE_DAY)  # type: ignore[arg-type]


class TestCompareSchedules(unittest.TestCase):
    def test_counts_and_single_minute_windows(self) -> None:
        report = compare_schedules("*/15 * * * *", "*/10 * * * *", START, utc(2026, 12, 28, 2))
        self.assertIsInstance(report, CronWindowReport)
        self.assertEqual((report.count_a, report.count_b, report.shared_count), (8, 12, 4))
        self.assertEqual(
            [w.start for w in report.windows],
            [utc(2026, 12, 28, h, m) for h in (0, 1) for m in (0, 30)],
        )
        self.assertTrue(all(w.firings == 1 for w in report.windows))
        self.assertTrue(all(w.end - w.start == timedelta(minutes=1) for w in report.windows))

    def test_consecutive_shared_minutes_merge_into_one_window(self) -> None:
        report = compare_schedules("0-9 12 * * *", "5-20 12 * * *", START, ONE_DAY)
        self.assertEqual(report.count_a, 10)
        self.assertEqual(report.count_b, 16)
        self.assertEqual(
            report.windows,
            (OverlapWindow(utc(2026, 12, 28, 12, 5), utc(2026, 12, 28, 12, 10), 5),),
        )

    def test_window_spans_midnight(self) -> None:
        report = compare_schedules("* 23,0 * * *", "58,59,0,1 * * * *", START, utc(2026, 12, 30))
        starts = [(w.start, w.end, w.firings) for w in report.windows]
        self.assertEqual(
            starts,
            [
                (utc(2026, 12, 28, 0, 0), utc(2026, 12, 28, 0, 2), 2),
                (utc(2026, 12, 28, 0, 58), utc(2026, 12, 28, 1, 0), 2),
                (utc(2026, 12, 28, 23, 0), utc(2026, 12, 28, 23, 2), 2),
                (utc(2026, 12, 28, 23, 58), utc(2026, 12, 29, 0, 2), 4),
                (utc(2026, 12, 29, 0, 58), utc(2026, 12, 29, 1, 0), 2),
                (utc(2026, 12, 29, 23, 0), utc(2026, 12, 29, 23, 2), 2),
                (utc(2026, 12, 29, 23, 58), utc(2026, 12, 30, 0, 0), 2),
            ],
        )
        self.assertEqual(report.shared_count, sum(w.firings for w in report.windows))

    def test_disjoint_schedules_have_no_windows(self) -> None:
        report = compare_schedules("0 * * * *", "30 * * * *", START, ONE_DAY)
        self.assertEqual((report.count_a, report.count_b, report.shared_count), (24, 24, 0))
        self.assertEqual(report.windows, ())

    def test_identical_schedules_overlap_fully(self) -> None:
        report = compare_schedules("* * * * *", parse_cron("* * * * *"), START, ONE_DAY)
        self.assertEqual(report.shared_count, 1440)
        self.assertEqual(report.windows, (OverlapWindow(START, ONE_DAY, 1440),))

    def test_empty_interval_report(self) -> None:
        report = compare_schedules("* * * * *", "* * * * *", START, START)
        self.assertEqual(report, CronWindowReport(START, START, 0, 0, 0, ()))

    def test_order_of_arguments_only_swaps_counts(self) -> None:
        forward = compare_schedules("*/2 * * * *", "*/3 * * * *", START, ONE_DAY)
        backward = compare_schedules("*/3 * * * *", "*/2 * * * *", START, ONE_DAY)
        self.assertEqual((forward.count_a, forward.count_b), (backward.count_b, backward.count_a))
        self.assertEqual(forward.windows, backward.windows)

    def test_report_is_deterministic(self) -> None:
        args = ("*/7 1-3 * * 1-5", "*/5 2-4 * * *", START, START + timedelta(days=14))
        self.assertEqual(compare_schedules(*args), compare_schedules(*args))

    def test_report_is_frozen(self) -> None:
        report = compare_schedules("* * * * *", "* * * * *", START, START)
        with self.assertRaises(FrozenInstanceError):
            report.count_a = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
