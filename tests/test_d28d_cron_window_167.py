import unittest
from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

from repo_ready.d28d_cron_window_167 import (
    MAX_DURATION_MINUTES,
    MAX_WINDOW_DAYS,
    CronSchedule,
    OverlapWindow,
    count_firings,
    firing_times,
    overlap_windows,
    parse_cron,
)

UTC = timezone.utc


def at(day: int, hour: int = 0, minute: int = 0, month: int = 1) -> datetime:
    return datetime(2026, month, day, hour, minute, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_cover_full_ranges(self) -> None:
        sched = parse_cron("* * * * *")
        self.assertEqual(sched.minutes, frozenset(range(60)))
        self.assertEqual(sched.hours, frozenset(range(24)))
        self.assertEqual(sched.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(sched.months, frozenset(range(1, 13)))
        self.assertEqual(sched.days_of_week, frozenset(range(7)))
        self.assertTrue(sched.dom_star)
        self.assertTrue(sched.dow_star)

    def test_lists_ranges_and_steps(self) -> None:
        sched = parse_cron("0,30 9-11 1-7/3 */4 1-5")
        self.assertEqual(sched.minutes, frozenset({0, 30}))
        self.assertEqual(sched.hours, frozenset({9, 10, 11}))
        self.assertEqual(sched.days_of_month, frozenset({1, 4, 7}))
        self.assertEqual(sched.months, frozenset({1, 5, 9}))
        self.assertEqual(sched.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertFalse(sched.dom_star)
        self.assertFalse(sched.dow_star)

    def test_single_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("5/20 * * * *").minutes, frozenset({5, 25, 45}))

    def test_sunday_seven_is_sunday_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_surrounding_whitespace_is_allowed(self) -> None:
        self.assertEqual(parse_cron("  0   12 * * *  ").hours, frozenset({12}))

    def test_returns_frozen_schedule(self) -> None:
        sched = parse_cron("0 0 * * *")
        self.assertIsInstance(sched, CronSchedule)
        with self.assertRaises(FrozenInstanceError):
            sched.minutes = frozenset({1})  # type: ignore[misc]

    def test_rejects_non_string(self) -> None:
        for bad in (None, 5, b"0 0 * * *", ["0", "0", "*", "*", "*"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_cron(bad)  # type: ignore[arg-type]

    def test_rejects_empty_and_wrong_field_count(self) -> None:
        for bad in ("", "   ", "* * * *", "* * * * * *", "0 0 * * * extra"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_rejects_out_of_range_values(self) -> None:
        bad_exprs = [
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "0-60 * * * *",
            "* * * * 0-8",
        ]
        for bad in bad_exprs:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_rejects_reversed_range(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("10-5 * * * *")

    def test_rejects_zero_or_missing_step(self) -> None:
        for bad in ("*/0 * * * *", "*/ * * * *", "*/-1 * * * *", "0-10/0 * * * *"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_rejects_malformed_items(self) -> None:
        bad_exprs = [
            "a * * * *",
            "1.5 * * * *",
            "-1 * * * *",
            "+5 * * * *",
            "1-2-3 * * * *",
            "1,,2 * * * *",
            "1, * * * *",
            "L * * * *",
            "? * * * *",
            "0000 * * * *",
            "00000000000000000000000 * * * *",
        ]
        for bad in bad_exprs:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_rejects_non_ascii_digits(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("\u0665 * * * *")  # Arabic-Indic digit five


class TestCronScheduleValidation(unittest.TestCase):
    def test_matches_date_uses_cron_weekday_numbering(self) -> None:
        sunday = parse_cron("0 0 * * 0")
        self.assertTrue(sunday.matches_date(date(2026, 1, 4)))  # Sunday
        self.assertFalse(sunday.matches_date(date(2026, 1, 5)))  # Monday

    def test_dom_and_dow_restricted_use_or(self) -> None:
        sched = parse_cron("0 0 13 * 5")  # 13th or any Friday
        self.assertTrue(sched.matches_date(date(2026, 2, 13)))  # Friday, not 13th
        self.assertTrue(sched.matches_date(date(2026, 1, 13)))  # Tuesday 13th
        self.assertFalse(sched.matches_date(date(2026, 1, 14)))  # Wednesday

    def test_star_dom_uses_and_with_dow(self) -> None:
        sched = parse_cron("0 0 * * 5")
        self.assertTrue(sched.matches_date(date(2026, 1, 2)))
        self.assertFalse(sched.matches_date(date(2026, 1, 3)))

    def test_matches_date_rejects_datetime_and_strings(self) -> None:
        sched = parse_cron("0 0 * * *")
        with self.assertRaises(TypeError):
            sched.matches_date(at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sched.matches_date("2026-01-01")  # type: ignore[arg-type]

    def test_direct_construction_is_validated(self) -> None:
        good = dict(
            expression="x",
            minutes=frozenset({0}),
            hours=frozenset({0}),
            days_of_month=frozenset({1}),
            months=frozenset({1}),
            days_of_week=frozenset({0}),
        )
        CronSchedule(**good)
        bad_cases = [
            {"minutes": [0]},
            {"minutes": frozenset()},
            {"minutes": frozenset({60})},
            {"hours": frozenset({True})},
            {"days_of_month": frozenset({0})},
            {"months": frozenset({"1"})},
            {"days_of_week": frozenset({7})},
            {"dom_star": 1},
            {"expression": None},
        ]
        for override in bad_cases:
            with self.subTest(override=override):
                kwargs = dict(good, **override)
                with self.assertRaises((TypeError, ValueError)):
                    CronSchedule(**kwargs)


class TestFiringTimes(unittest.TestCase):
    def test_every_fifteen_minutes_over_one_day(self) -> None:
        self.assertEqual(count_firings("*/15 * * * *", at(1), at(2)), 96)

    def test_interval_is_half_open(self) -> None:
        # 00:00 is included at the start, 01:00 is excluded at the end.
        times = firing_times("0 * * * *", at(1, 0), at(1, 1))
        self.assertEqual(times, (at(1, 0),))

    def test_start_inside_a_minute_skips_that_firing(self) -> None:
        start = datetime(2026, 1, 1, 0, 0, 30, tzinfo=UTC)
        self.assertEqual(firing_times("0 * * * *", start, at(1, 2)), (at(1, 1),))

    def test_results_are_ascending_and_unique(self) -> None:
        times = firing_times("30,0 */12 * * *", at(1), at(3))
        self.assertEqual(list(times), sorted(set(times)))
        self.assertEqual(len(times), 8)

    def test_day_filter_respects_months_and_weekdays(self) -> None:
        # Mondays in January 2026: 5, 12, 19, 26.
        times = firing_times("0 9 * 1 1", at(1), at(31, 23, 59))
        self.assertEqual(
            times, (at(5, 9), at(12, 9), at(19, 9), at(26, 9))
        )

    def test_leap_day_is_counted(self) -> None:
        start = datetime(2028, 2, 28, tzinfo=UTC)
        end = datetime(2028, 3, 2, tzinfo=UTC)
        self.assertEqual(count_firings("0 0 29 2 *", start, end), 1)
        self.assertEqual(count_firings("0 0 29 2 *", datetime(2026, 2, 1, tzinfo=UTC), datetime(2026, 3, 1, tzinfo=UTC)), 0)

    def test_empty_when_no_day_matches(self) -> None:
        self.assertEqual(firing_times("0 0 31 2 *", at(1), at(31)), ())
        self.assertEqual(count_firings("0 0 31 2 *", at(1), at(31)), 0)

    def test_schedule_object_accepted(self) -> None:
        sched = parse_cron("0 12 * * *")
        self.assertEqual(count_firings(sched, at(1), at(11)), 10)

    def test_non_utc_aware_datetimes_are_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        start = datetime(2026, 1, 1, 2, 0, tzinfo=plus_two)  # 00:00 UTC
        end = datetime(2026, 1, 1, 4, 0, tzinfo=plus_two)  # 02:00 UTC
        self.assertEqual(firing_times("0 * * * *", start, end), (at(1, 0), at(1, 1)))

    def test_maximum_window_is_accepted(self) -> None:
        end = at(1) + timedelta(days=MAX_WINDOW_DAYS)
        self.assertEqual(count_firings("0 0 * * *", at(1), end), MAX_WINDOW_DAYS)

    def test_empty_schedule_string_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            count_firings("", at(1), at(2))


class TestIntervalValidation(unittest.TestCase):
    def test_start_must_precede_end(self) -> None:
        with self.assertRaises(ValueError):
            count_firings("* * * * *", at(2), at(1))
        with self.assertRaises(ValueError):
            count_firings("* * * * *", at(1), at(1))

    def test_window_longer_than_maximum_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            count_firings("* * * * *", at(1), at(1) + timedelta(days=MAX_WINDOW_DAYS, minutes=1))

    def test_naive_datetimes_are_rejected(self) -> None:
        naive = datetime(2026, 1, 1)
        with self.assertRaises(ValueError):
            count_firings("0 0 * * *", naive, at(2))
        with self.assertRaises(ValueError):
            count_firings("0 0 * * *", at(1), naive)

    def test_non_datetime_bounds_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            count_firings("0 0 * * *", date(2026, 1, 1), at(2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            count_firings("0 0 * * *", at(1), "2026-01-02")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            count_firings("0 0 * * *", None, at(2))  # type: ignore[arg-type]

    def test_schedule_argument_type_is_checked(self) -> None:
        with self.assertRaises(TypeError):
            count_firings(None, at(1), at(2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            count_firings(["0 0 * * *"], at(1), at(2))  # type: ignore[arg-type]


class TestOverlapWindows(unittest.TestCase):
    def test_hourly_and_half_hourly_with_one_minute_jobs(self) -> None:
        windows = overlap_windows("0 * * * *", "30 * * * *", at(1), at(1, 2))
        self.assertEqual(windows, ())

    def test_overlap_with_forty_five_minute_jobs(self) -> None:
        windows = overlap_windows("0 * * * *", "30 * * * *", at(1), at(1, 2), 45)
        self.assertEqual(
            windows,
            (
                OverlapWindow(at(1, 0, 30), at(1, 0, 45)),
                OverlapWindow(at(1, 1, 0), at(1, 1, 15)),
                OverlapWindow(at(1, 1, 30), at(1, 1, 45)),
            ),
        )
        self.assertEqual([w.minutes for w in windows], [15, 15, 15])

    def test_identical_schedules_overlap_for_full_duration(self) -> None:
        windows = overlap_windows("0 12 * * *", "0 12 * * *", at(1), at(3), 10)
        self.assertEqual(windows, (OverlapWindow(at(1, 12), at(1, 12, 10)), OverlapWindow(at(2, 12), at(2, 12, 10))))

    def test_merged_runs_form_one_window(self) -> None:
        # Job A runs 00:00-00:30 (30 min) and job B starts at 00:10 for 30 min.
        windows = overlap_windows("0 0 * * *", "10 0 * * *", at(1), at(2), 30)
        self.assertEqual(windows, (OverlapWindow(at(1, 0, 10), at(1, 0, 30)),))

    def test_disjoint_schedules_have_no_windows(self) -> None:
        self.assertEqual(overlap_windows("0 1 * * *", "0 2 * * *", at(1), at(2), 30), ())

    def test_adjacent_runs_do_not_overlap(self) -> None:
        # [00:00, 00:30) and [00:30, 01:00) only touch.
        self.assertEqual(overlap_windows("0 0 * * *", "30 0 * * *", at(1), at(2), 30), ())

    def test_windows_are_ascending_and_disjoint(self) -> None:
        windows = overlap_windows("*/10 * * * *", "*/7 * * * *", at(1), at(1, 6), 25)
        self.assertTrue(windows)
        for left, right in zip(windows, windows[1:]):
            self.assertLess(left.end, right.start)

    def test_overlap_is_symmetric(self) -> None:
        a = overlap_windows("0,20 * * * *", "5 * * * *", at(1), at(1, 6), 12)
        b = overlap_windows("5 * * * *", "0,20 * * * *", at(1), at(1, 6), 12)
        self.assertEqual(a, b)

    def test_duration_boundaries(self) -> None:
        # Every-minute jobs with 1-minute runs merge into one 5-minute window.
        windows = overlap_windows("* * * * *", "* * * * *", at(1), at(1, 0, 5), 1)
        self.assertEqual(windows, (OverlapWindow(at(1, 0), at(1, 0, 5)),))
        full = overlap_windows("0 0 * * *", "0 0 * * *", at(1), at(2), MAX_DURATION_MINUTES)
        self.assertEqual(full[0].minutes, MAX_DURATION_MINUTES)

    def test_duration_must_be_int_in_range(self) -> None:
        for bad in (0, -1, MAX_DURATION_MINUTES + 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                overlap_windows("0 0 * * *", "0 0 * * *", at(1), at(2), bad)
        for bad in (1.0, "5", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                overlap_windows("0 0 * * *", "0 0 * * *", at(1), at(2), bad)  # type: ignore[arg-type]

    def test_default_duration_is_one_minute(self) -> None:
        self.assertEqual(
            overlap_windows("0 0 * * *", "0 0 * * *", at(1), at(2)),
            (OverlapWindow(at(1, 0), at(1, 0, 1)),),
        )

    def test_empty_when_interval_has_no_firings(self) -> None:
        self.assertEqual(overlap_windows("0 0 31 2 *", "0 0 * * *", at(1), at(2)), ())

    def test_invalid_schedule_or_interval_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            overlap_windows("", "0 0 * * *", at(1), at(2))
        with self.assertRaises(TypeError):
            overlap_windows("0 0 * * *", 5, at(1), at(2))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            overlap_windows("0 0 * * *", "0 0 * * *", at(2), at(1))
        with self.assertRaises(ValueError):
            overlap_windows("0 0 * * *", "0 0 * * *", datetime(2026, 1, 1), at(2))


class TestOverlapWindowDataclass(unittest.TestCase):
    def test_minutes_property(self) -> None:
        self.assertEqual(OverlapWindow(at(1), at(1, 1, 30)).minutes, 90)

    def test_rejects_empty_or_reversed_window(self) -> None:
        with self.assertRaises(ValueError):
            OverlapWindow(at(1), at(1))
        with self.assertRaises(ValueError):
            OverlapWindow(at(2), at(1))

    def test_rejects_naive_or_non_utc_or_wrong_types(self) -> None:
        with self.assertRaises(ValueError):
            OverlapWindow(datetime(2026, 1, 1), at(2))
        with self.assertRaises(ValueError):
            OverlapWindow(datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=1))), at(2))
        with self.assertRaises(TypeError):
            OverlapWindow("2026-01-01", at(2))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
