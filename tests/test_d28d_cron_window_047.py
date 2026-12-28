import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_047 import (
    MAX_SPAN_DAYS,
    CronSchedule,
    count_firings,
    firing_times,
    overlap_report,
    parse_cron,
)

UTC = timezone.utc


def dt(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_star_fields_are_full_ranges(self) -> None:
        sched = parse_cron("* * * * *")
        self.assertEqual(sched.minutes, frozenset(range(60)))
        self.assertEqual(sched.hours, frozenset(range(24)))
        self.assertEqual(sched.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(sched.months, frozenset(range(1, 13)))
        self.assertEqual(sched.days_of_week, frozenset(range(7)))
        self.assertFalse(sched.dom_restricted)
        self.assertFalse(sched.dow_restricted)

    def test_lists_ranges_and_steps(self) -> None:
        sched = parse_cron("0,30 9-11 1,15 */3 1-5")
        self.assertEqual(sched.minutes, frozenset({0, 30}))
        self.assertEqual(sched.hours, frozenset({9, 10, 11}))
        self.assertEqual(sched.days_of_month, frozenset({1, 15}))
        self.assertEqual(sched.months, frozenset({1, 4, 7, 10}))
        self.assertEqual(sched.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertTrue(sched.dom_restricted)
        self.assertTrue(sched.dow_restricted)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("10/20 * * * *").minutes, frozenset({10, 30, 50}))

    def test_range_with_step(self) -> None:
        self.assertEqual(parse_cron("5-30/5 * * * *").minutes, frozenset(range(5, 31, 5)))

    def test_sunday_seven_maps_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_expression_is_normalised(self) -> None:
        self.assertEqual(parse_cron("  0   12 * * *  ").expression, "0 12 * * *")

    def test_boundary_values_accepted(self) -> None:
        sched = parse_cron("59 23 31 12 0")
        self.assertEqual(sched.minutes, frozenset({59}))
        self.assertEqual(sched.hours, frozenset({23}))
        self.assertEqual(sched.days_of_month, frozenset({31}))
        self.assertEqual(sched.months, frozenset({12}))
        self.assertEqual(sched.days_of_week, frozenset({0}))

    def test_wrong_field_count_raises(self) -> None:
        for bad in ("", "* * * *", "* * * * * *", "0 0 * * * *"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, 5, ["* * * * *"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)  # type: ignore[arg-type]

    def test_out_of_range_raises(self) -> None:
        for bad in ("60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *", "* * * 13 *", "* * * 0 *", "* * * * 8"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_reversed_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("30-10 * * * *")

    def test_bad_step_raises(self) -> None:
        for bad in ("*/0 * * * *", "*/x * * * *", "*/ * * * *"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_non_numeric_and_empty_items_raise(self) -> None:
        for bad in ("a * * * *", "-5 * * * *", "1,,2 * * * *", ",1 * * * *", "1, * * * *", "1.5 * * * *"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_schedule_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cron("* * * * *").expression = "x"  # type: ignore[misc]

    def test_returns_cron_schedule(self) -> None:
        self.assertIsInstance(parse_cron("* * * * *"), CronSchedule)


class TestFiringTimes(unittest.TestCase):
    def test_every_minute_over_one_hour(self) -> None:
        times = firing_times("* * * * *", dt(2024, 1, 1, 0, 0), dt(2024, 1, 1, 1, 0))
        self.assertEqual(len(times), 60)
        self.assertEqual(times[0], dt(2024, 1, 1, 0, 0))
        self.assertEqual(times[-1], dt(2024, 1, 1, 0, 59))

    def test_daily_at_nine_thirty(self) -> None:
        times = firing_times("30 9 * * *", dt(2024, 1, 1), dt(2024, 1, 4))
        self.assertEqual(times, [dt(2024, 1, 1, 9, 30), dt(2024, 1, 2, 9, 30), dt(2024, 1, 3, 9, 30)])

    def test_end_is_exclusive_and_start_inclusive(self) -> None:
        with self.assertRaises(ValueError):
            firing_times("0 0 * * *", dt(2024, 1, 1), dt(2024, 1, 1))
        self.assertEqual(firing_times("0 0 * * *", dt(2024, 1, 1), dt(2024, 1, 1, 0, 1)), [dt(2024, 1, 1)])
        self.assertEqual(firing_times("0 0 * * *", dt(2024, 1, 1, 0, 1), dt(2024, 1, 2)), [])

    def test_start_with_seconds_rounds_up_to_next_minute(self) -> None:
        times = firing_times("* * * * *", dt(2024, 1, 1, 0, 0, 30), dt(2024, 1, 1, 0, 3))
        self.assertEqual(times, [dt(2024, 1, 1, 0, 1), dt(2024, 1, 1, 0, 2)])

    def test_start_exactly_on_minute_is_kept(self) -> None:
        times = firing_times("* * * * *", dt(2024, 1, 1, 0, 0), dt(2024, 1, 1, 0, 2))
        self.assertEqual(times, [dt(2024, 1, 1, 0, 0), dt(2024, 1, 1, 0, 1)])

    def test_leap_day_and_month_rollover(self) -> None:
        times = firing_times("0 0 29 2 *", dt(2024, 1, 1), dt(2024, 3, 1))
        self.assertEqual(times, [dt(2024, 2, 29)])

    def test_day_of_month_and_weekday_or_semantics(self) -> None:
        # 2024-01-01 is a Monday; the 13th of January 2024 is a Saturday.
        times = firing_times("0 0 13 * 1", dt(2024, 1, 1), dt(2024, 1, 15))
        self.assertEqual(times, [dt(2024, 1, 1), dt(2024, 1, 8), dt(2024, 1, 13)])

    def test_weekday_only_and_sunday_seven(self) -> None:
        sundays_zero = firing_times("0 0 * * 0", dt(2024, 1, 1), dt(2024, 1, 15))
        sundays_seven = firing_times("0 0 * * 7", dt(2024, 1, 1), dt(2024, 1, 15))
        self.assertEqual(sundays_zero, [dt(2024, 1, 7), dt(2024, 1, 14)])
        self.assertEqual(sundays_zero, sundays_seven)

    def test_dom_restricted_with_star_weekday_is_and_only_dom(self) -> None:
        times = firing_times("0 0 1 * *", dt(2024, 1, 1), dt(2024, 3, 1))
        self.assertEqual(times, [dt(2024, 1, 1), dt(2024, 2, 1)])

    def test_month_restriction(self) -> None:
        times = firing_times("0 12 * 6 *", dt(2024, 5, 31), dt(2024, 6, 2))
        self.assertEqual(times, [dt(2024, 6, 1, 12, 0)])

    def test_empty_when_no_match_in_window(self) -> None:
        self.assertEqual(firing_times("0 0 * 2 *", dt(2024, 3, 1), dt(2024, 12, 31)), [])

    def test_accepts_parsed_schedule(self) -> None:
        sched = parse_cron("0 6 * * *")
        self.assertEqual(firing_times(sched, dt(2024, 1, 1), dt(2024, 1, 2)), [dt(2024, 1, 1, 6, 0)])

    def test_results_are_chronological(self) -> None:
        times = firing_times("*/20 */5 * * *", dt(2024, 1, 1), dt(2024, 1, 2))
        self.assertEqual(times, sorted(times))
        # hours 0,5,10,15,20 (5 values) x minutes 0,20,40 (3 values)
        self.assertEqual(len(times), 15)
        self.assertEqual(times[:3], [dt(2024, 1, 1, 0, 0), dt(2024, 1, 1, 0, 20), dt(2024, 1, 1, 0, 40)])

    def test_full_year_span_is_allowed(self) -> None:
        times = firing_times("0 0 1 1 *", dt(2024, 1, 1), dt(2025, 1, 1))
        self.assertEqual(times, [dt(2024, 1, 1)])

    def test_span_boundary(self) -> None:
        end = dt(2024, 1, 1) + timedelta(days=MAX_SPAN_DAYS)
        self.assertEqual(count_firings("0 0 1 1 *", dt(2024, 1, 1), end), 1)
        with self.assertRaises(ValueError):
            firing_times("0 0 * * *", dt(2024, 1, 1), end + timedelta(minutes=1))

    def test_invalid_windows_raise(self) -> None:
        with self.assertRaises(ValueError):
            firing_times("* * * * *", dt(2024, 1, 2), dt(2024, 1, 1))
        with self.assertRaises(ValueError):
            firing_times("* * * * *", dt(2024, 1, 1), dt(2024, 1, 1))

    def test_naive_and_non_utc_datetimes_raise(self) -> None:
        naive = datetime(2024, 1, 1)
        offset = datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=2)))
        with self.assertRaises(ValueError):
            firing_times("* * * * *", naive, dt(2024, 1, 2))
        with self.assertRaises(ValueError):
            firing_times("* * * * *", dt(2024, 1, 1), offset + timedelta(days=1))
        with self.assertRaises(ValueError):
            firing_times("* * * * *", "2024-01-01", dt(2024, 1, 2))  # type: ignore[arg-type]

    def test_bad_schedule_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            firing_times(42, dt(2024, 1, 1), dt(2024, 1, 2))  # type: ignore[arg-type]

    def test_count_matches_list_length(self) -> None:
        self.assertEqual(count_firings("*/15 * * * *", dt(2024, 1, 1), dt(2024, 1, 2)), 96)


class TestOverlapReport(unittest.TestCase):
    def test_partial_overlap(self) -> None:
        report = overlap_report("0 * * * *", "0 */2 * * *", dt(2024, 1, 1), dt(2024, 1, 1, 6))
        self.assertEqual(report.count_a, 6)
        self.assertEqual(report.count_b, 3)
        self.assertEqual(report.overlap_count, 3)
        self.assertEqual(
            report.overlaps,
            (dt(2024, 1, 1, 0), dt(2024, 1, 1, 2), dt(2024, 1, 1, 4)),
        )

    def test_disjoint_schedules_have_no_overlap(self) -> None:
        report = overlap_report("0 1 * * *", "0 2 * * *", dt(2024, 1, 1), dt(2024, 1, 3))
        self.assertEqual(report.count_a, 2)
        self.assertEqual(report.count_b, 2)
        self.assertEqual(report.overlap_count, 0)
        self.assertEqual(report.overlaps, ())

    def test_empty_window(self) -> None:
        with self.assertRaises(ValueError):
            overlap_report("* * * * *", "* * * * *", dt(2024, 1, 1), dt(2024, 1, 1))

    def test_identical_schedules_overlap_fully(self) -> None:
        report = overlap_report("*/30 * * * *", "*/30 * * * *", dt(2024, 1, 1), dt(2024, 1, 2))
        self.assertEqual(report.count_a, 48)
        self.assertEqual(report.overlap_count, 48)
        self.assertEqual(report.overlaps[0], dt(2024, 1, 1, 0, 0))
        self.assertEqual(report.overlaps[-1], dt(2024, 1, 1, 23, 30))

    def test_report_fields_echo_normalised_window(self) -> None:
        report = overlap_report("0 0 * * *", "0 0 * * *", dt(2024, 1, 1, 0, 0, 30), dt(2024, 1, 2))
        self.assertEqual(report.start, dt(2024, 1, 1, 0, 1))
        self.assertEqual(report.end, dt(2024, 1, 2))
        # The only midnight in the window is 2024-01-01 00:00, which is before the
        # rounded start (00:01), so nothing fires in the window.
        self.assertEqual(report.count_a, 0)
        self.assertEqual(report.overlaps, ())

    def test_accepts_mixed_schedule_types(self) -> None:
        sched = parse_cron("0 12 * * *")
        report = overlap_report(sched, "0 */6 * * *", dt(2024, 1, 1), dt(2024, 1, 3))
        self.assertEqual(report.overlap_count, 2)
        self.assertEqual(report.overlaps, (dt(2024, 1, 1, 12), dt(2024, 1, 2, 12)))

    def test_invalid_inputs_propagate(self) -> None:
        with self.assertRaises(ValueError):
            overlap_report("bad", "* * * * *", dt(2024, 1, 1), dt(2024, 1, 2))
        with self.assertRaises(ValueError):
            overlap_report("* * * * *", "* * * * *", dt(2024, 1, 1), datetime(2024, 1, 2))


class TestAwkwardInputs(unittest.TestCase):
    def test_non_ascii_digits_are_rejected(self) -> None:
        for bad in ("\u0663 * * * *", "* \uff11\uff12 * * *", "\u00b2 * * * *"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_whitespace_only_expression_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("   ")

    def test_schedule_that_never_fires_gives_no_overlap(self) -> None:
        report = overlap_report("0 0 30 2 *", "* * * * *", dt(2024, 1, 1), dt(2024, 1, 2))
        self.assertEqual(report.count_a, 0)
        self.assertEqual(report.count_b, 1440)
        self.assertEqual(report.overlap_count, 0)
        self.assertEqual(report.overlaps, ())

    def test_end_minute_is_excluded_from_overlap(self) -> None:
        report = overlap_report("0 * * * *", "0 * * * *", dt(2024, 1, 1, 0), dt(2024, 1, 1, 2))
        self.assertEqual(report.overlaps, (dt(2024, 1, 1, 0), dt(2024, 1, 1, 1)))

    def test_first_and_last_overlap_minutes_are_kept(self) -> None:
        report = overlap_report("59 23 * * *", "59 23 * * *", dt(2024, 1, 1), dt(2024, 1, 3))
        self.assertEqual(report.overlaps, (dt(2024, 1, 1, 23, 59), dt(2024, 1, 2, 23, 59)))
        self.assertTrue(all(t.tzinfo is UTC for t in report.overlaps))

    def test_dom_or_weekday_rule_applies_in_overlap(self) -> None:
        # 2024-01-13 is a Saturday and 2024-01-01 a Monday.
        report = overlap_report("0 0 13 * 1", "0 0 * * 6", dt(2024, 1, 1), dt(2024, 1, 14))
        self.assertEqual(report.count_a, 3)
        # A fires on Mondays (1, 8) or the 13th; only the 13th is also a Saturday.
        self.assertEqual(report.overlaps, (dt(2024, 1, 13),))

    def test_seconds_in_start_do_not_change_overlap_window(self) -> None:
        report = overlap_report("0 0 * * *", "0 0 * * *", dt(2024, 1, 1, 0, 0, 0, 1), dt(2024, 1, 2))
        self.assertEqual(report.start, dt(2024, 1, 1, 0, 1))
        self.assertEqual(report.overlaps, ())

    def test_zero_padded_values_are_accepted(self) -> None:
        self.assertEqual(parse_cron("05 09 * * *").minutes, frozenset({5}))
        self.assertEqual(parse_cron("05 09 * * *").hours, frozenset({9}))
