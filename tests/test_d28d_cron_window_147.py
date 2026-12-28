import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_147 import (
    MAX_INTERVAL,
    CronParseError,
    CronSchedule,
    OverlapWindow,
    compare_schedules,
    firing_times,
    parse_cron,
)

UTC = timezone.utc


def at(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_expand_to_full_ranges(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, frozenset(range(60)))
        self.assertEqual(cron.hours, frozenset(range(24)))
        self.assertEqual(cron.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(cron.months, frozenset(range(1, 13)))
        self.assertEqual(cron.days_of_week, frozenset(range(7)))
        self.assertFalse(cron.day_of_month_restricted)
        self.assertFalse(cron.day_of_week_restricted)

    def test_lists_ranges_and_steps(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15 1-3 1-5")
        self.assertEqual(cron.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(cron.hours, frozenset({9, 13, 17}))
        self.assertEqual(cron.days_of_month, frozenset({1, 15}))
        self.assertEqual(cron.months, frozenset({1, 2, 3}))
        self.assertEqual(cron.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertTrue(cron.day_of_month_restricted)
        self.assertTrue(cron.day_of_week_restricted)

    def test_start_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, frozenset({50, 55}))

    def test_boundary_values_are_accepted(self) -> None:
        cron = parse_cron("0,59 0,23 1,31 1,12 0,6")
        self.assertEqual(cron.minutes, frozenset({0, 59}))
        self.assertEqual(cron.days_of_month, frozenset({1, 31}))

    def test_sunday_seven_normalises_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_whitespace_is_normalised_in_expression(self) -> None:
        self.assertEqual(parse_cron("  0   12 * *\t* ").expression, "0 12 * * *")

    def test_schedule_is_frozen(self) -> None:
        cron = parse_cron("0 0 * * *")
        with self.assertRaises(FrozenInstanceError):
            cron.minutes = frozenset()  # type: ignore[misc]

    def test_malformed_expressions_raise(self) -> None:
        bad = [
            "",
            "   ",
            "* * * *",
            "* * * * * *",
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 13 *",
            "* * * * 8",
            "-1 * * * *",
            "5-1 * * * *",
            "1- * * * *",
            "1-2-3 * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "/5 * * * *",
            "1/2/3 * * * *",
            "1,,2 * * * *",
            "1, * * * *",
            "a * * * *",
            "* * * JAN *",
            "* * * * MON",
            "@daily",
            "+1 * * * *",
            "١ * * * *",
        ]
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(CronParseError):
                    parse_cron(expression)

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CronParseError, ValueError))

    def test_non_string_expression_raises(self) -> None:
        for value in (None, 5, ["*"] * 5):
            with self.subTest(value=value):
                with self.assertRaises(CronParseError):
                    parse_cron(value)  # type: ignore[arg-type]


class TestMatches(unittest.TestCase):
    def test_matches_minute_and_hour(self) -> None:
        cron = parse_cron("30 9 * * *")
        self.assertTrue(cron.matches(at(2026, 1, 5, 9, 30)))
        self.assertFalse(cron.matches(at(2026, 1, 5, 9, 31)))

    def test_restricted_day_fields_are_ored(self) -> None:
        cron = parse_cron("0 0 13 * 5")
        self.assertTrue(cron.matches(at(2026, 1, 13)))  # Tuesday the 13th
        self.assertTrue(cron.matches(at(2026, 1, 16)))  # Friday
        self.assertFalse(cron.matches(at(2026, 1, 14)))

    def test_wildcard_day_of_week_requires_day_of_month(self) -> None:
        cron = parse_cron("0 0 13 * *")
        self.assertTrue(cron.matches(at(2026, 1, 13)))
        self.assertFalse(cron.matches(at(2026, 1, 16)))

    def test_stepped_wildcard_day_of_week_counts_as_unrestricted(self) -> None:
        cron = parse_cron("0 0 1 * */2")
        self.assertTrue(cron.matches(at(2026, 3, 1)))  # Sunday the 1st
        self.assertFalse(cron.matches(at(2026, 4, 1)))  # Wednesday the 1st
        self.assertFalse(cron.matches(at(2026, 3, 3)))  # Tuesday


class TestFiringTimes(unittest.TestCase):
    def test_hourly_in_half_open_interval(self) -> None:
        times = firing_times("0 * * * *", at(2026, 1, 1), at(2026, 1, 1, 3))
        self.assertEqual(times, [at(2026, 1, 1, 0), at(2026, 1, 1, 1), at(2026, 1, 1, 2)])

    def test_start_inclusive_end_exclusive(self) -> None:
        times = firing_times("*/30 * * * *", at(2026, 1, 1, 0, 30), at(2026, 1, 1, 1, 30))
        self.assertEqual(times, [at(2026, 1, 1, 0, 30), at(2026, 1, 1, 1, 0)])

    def test_start_with_seconds_skips_that_minute(self) -> None:
        times = firing_times("* * * * *", at(2026, 1, 1, 0, 0, 30), at(2026, 1, 1, 0, 3))
        self.assertEqual(times, [at(2026, 1, 1, 0, 1), at(2026, 1, 1, 0, 2)])

    def test_empty_interval_has_no_firings(self) -> None:
        self.assertEqual(firing_times("* * * * *", at(2026, 1, 1), at(2026, 1, 1)), [])

    def test_impossible_date_never_fires(self) -> None:
        self.assertEqual(firing_times("0 0 30 2 *", at(2026, 1, 1), at(2026, 12, 31)), [])

    def test_leap_day_and_year_boundary(self) -> None:
        times = firing_times("0 0 29 2 *", at(2027, 6, 1), at(2028, 6, 1))
        self.assertEqual(times, [at(2028, 2, 29)])

    def test_accepts_parsed_schedule(self) -> None:
        cron = parse_cron("0 12 * * 1")
        times = firing_times(cron, at(2026, 1, 1), at(2026, 1, 15))
        self.assertEqual(times, [at(2026, 1, 5, 12), at(2026, 1, 12, 12)])

    def test_maximum_interval_is_accepted(self) -> None:
        start = at(2026, 1, 1)
        times = firing_times("0 0 1 * *", start, start + MAX_INTERVAL)
        self.assertEqual(len(times), 13)

    def test_invalid_intervals_raise(self) -> None:
        start = at(2026, 1, 1)
        naive = datetime(2026, 1, 2)
        offset = datetime(2026, 1, 2, tzinfo=timezone(timedelta(hours=2)))
        cases = [
            (start, naive),
            (naive, start),
            (start, offset),
            (at(2026, 1, 2), start),
            (start, start + MAX_INTERVAL + timedelta(minutes=1)),
        ]
        for begin, end in cases:
            with self.subTest(begin=begin, end=end):
                with self.assertRaises(ValueError):
                    firing_times("* * * * *", begin, end)

    def test_non_datetime_bounds_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            firing_times("* * * * *", "2026-01-01", at(2026, 1, 2))  # type: ignore[arg-type]

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(CronParseError):
            firing_times("* * *", at(2026, 1, 1), at(2026, 1, 2))


class TestCompareSchedules(unittest.TestCase):
    def test_counts_and_contiguous_windows(self) -> None:
        report = compare_schedules(
            "0-9 * * * *", "5-14 * * * *", at(2026, 1, 1), at(2026, 1, 1, 2)
        )
        self.assertEqual(report.first_count, 20)
        self.assertEqual(report.second_count, 20)
        self.assertEqual(report.shared_count, 10)
        self.assertEqual(
            report.windows,
            (
                OverlapWindow(at(2026, 1, 1, 0, 5), at(2026, 1, 1, 0, 10)),
                OverlapWindow(at(2026, 1, 1, 1, 5), at(2026, 1, 1, 1, 10)),
            ),
        )
        self.assertEqual([w.minutes for w in report.windows], [5, 5])

    def test_window_spans_hour_boundary(self) -> None:
        report = compare_schedules(
            "0-1,58-59 * * * *", "* * * * *", at(2026, 1, 1, 0, 30), at(2026, 1, 1, 1, 30)
        )
        self.assertEqual(report.shared_count, 4)
        self.assertEqual(
            report.windows, (OverlapWindow(at(2026, 1, 1, 0, 58), at(2026, 1, 1, 1, 2)),)
        )

    def test_window_merges_across_midnight(self) -> None:
        report = compare_schedules(
            "* * * * *", "* 23,0 * * *", at(2026, 1, 1, 22), at(2026, 1, 2, 2)
        )
        self.assertEqual(report.shared_count, 120)
        self.assertEqual(
            report.windows, (OverlapWindow(at(2026, 1, 1, 23), at(2026, 1, 2, 1)),)
        )
        self.assertEqual(report.windows[0].minutes, 120)

    def test_disjoint_schedules_have_no_windows(self) -> None:
        report = compare_schedules("0 * * * *", "30 * * * *", at(2026, 1, 1), at(2026, 1, 2))
        self.assertEqual((report.first_count, report.second_count), (24, 24))
        self.assertEqual(report.shared_count, 0)
        self.assertEqual(report.windows, ())

    def test_identical_schedules_overlap_fully(self) -> None:
        report = compare_schedules("0 0 * * *", "0 0 * * *", at(2026, 1, 1), at(2026, 1, 4))
        self.assertEqual(report.shared_count, 3)
        self.assertEqual(
            [w.start for w in report.windows], [at(2026, 1, 1), at(2026, 1, 2), at(2026, 1, 3)]
        )

    def test_empty_interval_report(self) -> None:
        start = at(2026, 1, 1)
        report = compare_schedules("* * * * *", "* * * * *", start, start)
        self.assertEqual((report.first_count, report.second_count, report.shared_count), (0, 0, 0))
        self.assertEqual(report.windows, ())
        self.assertEqual((report.start, report.end), (start, start))

    def test_result_is_deterministic_and_ordered(self) -> None:
        args = ("*/7 * * * *", "*/3 * * * *", at(2026, 1, 1), at(2026, 1, 2))
        first = compare_schedules(*args)
        self.assertEqual(first, compare_schedules(*args))
        starts = [w.start for w in first.windows]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(first.shared_count, 24 * 3)

    def test_accepts_parsed_schedules(self) -> None:
        first = parse_cron("0 9 * * 1-5")
        second = parse_cron("0 9 * * 0,6")
        self.assertIsInstance(first, CronSchedule)
        report = compare_schedules(first, second, at(2026, 1, 1), at(2026, 1, 8))
        self.assertEqual((report.first_count, report.second_count), (5, 2))
        self.assertEqual(report.windows, ())

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(CronParseError):
            compare_schedules("* * * * *", "bad", at(2026, 1, 1), at(2026, 1, 2))
        with self.assertRaises(ValueError):
            compare_schedules("* * * * *", "* * * * *", at(2026, 1, 2), at(2026, 1, 1))


if __name__ == "__main__":
    unittest.main()
