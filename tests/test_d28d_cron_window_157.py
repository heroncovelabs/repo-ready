import dataclasses
import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.d28d_cron_window_157 import (
    MAX_SPAN_DAYS,
    CronSchedule,
    OverlapWindow,
    count_firings,
    count_overlap_minutes,
    firing_times,
    overlap_windows,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_select_full_ranges(self) -> None:
        sched = parse_cron("* * * * *")
        self.assertEqual(len(sched.minutes), 60)
        self.assertEqual(len(sched.hours), 24)
        self.assertEqual(sched.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(sched.months, frozenset(range(1, 13)))
        self.assertEqual(sched.days_of_week, frozenset(range(7)))
        self.assertFalse(sched.dom_restricted)
        self.assertFalse(sched.dow_restricted)

    def test_number_range_step_and_list(self) -> None:
        sched = parse_cron("5 1-3 */10 2,4-5 1-5/2")
        self.assertEqual(sched.minutes, frozenset({5}))
        self.assertEqual(sched.hours, frozenset({1, 2, 3}))
        self.assertEqual(sched.days_of_month, frozenset({1, 11, 21, 31}))
        self.assertEqual(sched.months, frozenset({2, 4, 5}))
        self.assertEqual(sched.days_of_week, frozenset({1, 3, 5}))
        # A field starting with "*" is unrestricted, even with a step.
        self.assertFalse(sched.dom_restricted)
        self.assertTrue(sched.dow_restricted)

    def test_bare_number_with_step_runs_to_field_top(self) -> None:
        self.assertEqual(parse_cron("10/20 * * * *").minutes, frozenset({10, 30, 50}))

    def test_sunday_alias_seven_maps_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_whitespace_is_normalised_in_source(self) -> None:
        self.assertEqual(parse_cron("  0\t0 *  * *  ").source, "0 0 * * *")

    def test_wrong_type_is_type_error(self) -> None:
        for bad in (None, 5, b"0 0 * * *", ["0", "0", "*", "*", "*"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_cron(bad)  # type: ignore[arg-type]

    def test_empty_expression_is_value_error(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_wrong_field_count_is_value_error(self) -> None:
        for bad in ("* * * *", "* * * * * *", "0 0 * * * extra"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_out_of_range_values_are_rejected(self) -> None:
        for bad in ("60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *",
                    "* * * 0 *", "* * * 13 *", "* * * * 8"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_malformed_tokens_are_rejected(self) -> None:
        for bad in ("a * * * *", "-1 * * * *", "+5 * * * *", "1.5 * * * *",
                    "1-2-3 * * * *", "5-1 * * * *", "1,,2 * * * *", ", * * * *",
                    "1, * * * *", "*/0 * * * *", "*/61 * * * *", "1/x * * * *",
                    "\u0661 * * * *", "JAN * * * *"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_direct_construction_is_validated(self) -> None:
        good = parse_cron("0 0 * * *")
        with self.assertRaises(TypeError):
            dataclasses.replace(good, minutes=[0])  # list, not frozenset
        with self.assertRaises(ValueError):
            dataclasses.replace(good, minutes=frozenset({60}))
        with self.assertRaises(TypeError):
            dataclasses.replace(good, minutes=frozenset({"0"}))
        with self.assertRaises(TypeError):
            dataclasses.replace(good, dom_restricted=1)
        with self.assertRaises(TypeError):
            dataclasses.replace(good, source=None)
        with self.assertRaises(TypeError):
            dataclasses.replace(good, days_of_week=frozenset())


class TestFiringTimes(unittest.TestCase):
    def test_hourly_schedule_in_one_day(self) -> None:
        got = firing_times("0 * * * *", utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(len(got), 24)
        self.assertEqual(got[0], utc(2024, 1, 1, 0, 0))
        self.assertEqual(got[-1], utc(2024, 1, 1, 23, 0))

    def test_results_are_ascending_utc(self) -> None:
        got = firing_times("30 2,1 * * *", utc(2024, 1, 1), utc(2024, 1, 3))
        self.assertEqual(got, sorted(got))
        self.assertTrue(all(t.utcoffset() == timedelta(0) for t in got))
        self.assertEqual(got[0], utc(2024, 1, 1, 1, 30))

    def test_end_is_exclusive_and_start_inclusive(self) -> None:
        got = firing_times("0 12 * * *", utc(2024, 1, 1, 12), utc(2024, 1, 1, 12))
        self.assertEqual(got, [])
        got = firing_times("0 12 * * *", utc(2024, 1, 1, 12), utc(2024, 1, 1, 12, 1))
        self.assertEqual(got, [utc(2024, 1, 1, 12)])
        got = firing_times("0 12 * * *", utc(2024, 1, 1, 11, 59), utc(2024, 1, 1, 12))
        self.assertEqual(got, [])

    def test_sub_minute_boundaries_round_to_minutes(self) -> None:
        # start 12:00:30 excludes the 12:00 firing; end 12:01:30 includes 12:01.
        got = firing_times("* * * * *", utc(2024, 1, 1, 12, 0, 30), utc(2024, 1, 1, 12, 1, 30))
        self.assertEqual(got, [utc(2024, 1, 1, 12, 1)])
        got = firing_times("* * * * *", utc(2024, 1, 1, 12), utc(2024, 1, 1, 12, 0, 30))
        self.assertEqual(got, [utc(2024, 1, 1, 12, 0)])

    def test_leap_day_matches(self) -> None:
        self.assertEqual(count_firings("0 0 29 2 *", utc(2024, 1, 1), utc(2025, 1, 1)), 1)
        self.assertEqual(count_firings("0 0 29 2 *", utc(2025, 1, 1), utc(2026, 1, 1)), 0)

    def test_dom_and_dow_restricted_use_or(self) -> None:
        # 2024-01-01 is a Monday; 1st of the month OR any Monday in the 1st week.
        got = firing_times("0 0 1 * 1", utc(2024, 1, 1), utc(2024, 1, 9))
        self.assertEqual([t.day for t in got], [1, 8])

    def test_dom_star_uses_and_with_dow(self) -> None:
        # Only Mondays: day-of-month is "*" so it does not widen the match.
        got = firing_times("0 0 * * 1", utc(2024, 1, 1), utc(2024, 1, 15))
        self.assertEqual([t.day for t in got], [1, 8])

    def test_sunday_seven_matches_sunday(self) -> None:
        # 2024-01-07 is a Sunday.
        got = firing_times("0 0 * * 7", utc(2024, 1, 1), utc(2024, 1, 8))
        self.assertEqual([t.day for t in got], [7])

    def test_accepts_prebuilt_schedule(self) -> None:
        sched = parse_cron("15 * * * *")
        self.assertEqual(count_firings(sched, utc(2024, 1, 1), utc(2024, 1, 2)), 24)

    def test_empty_day_range_yields_nothing(self) -> None:
        self.assertEqual(firing_times("0 0 * * *", utc(2024, 1, 1), utc(2024, 1, 1)), [])

    def test_bad_schedule_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            firing_times(None, utc(2024, 1, 1), utc(2024, 1, 2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            count_firings(42, utc(2024, 1, 1), utc(2024, 1, 2))  # type: ignore[arg-type]

    def test_bad_datetime_types_are_type_error(self) -> None:
        with self.assertRaises(TypeError):
            firing_times("0 0 * * *", date(2024, 1, 1), utc(2024, 1, 2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            count_firings("0 0 * * *", utc(2024, 1, 1), "2024-01-02")  # type: ignore[arg-type]

    def test_naive_datetime_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            firing_times("0 0 * * *", datetime(2024, 1, 1), utc(2024, 1, 2))

    def test_non_utc_offset_is_value_error(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(ValueError):
            firing_times("0 0 * * *", datetime(2024, 1, 1, tzinfo=plus_one), utc(2024, 1, 2))

    def test_reversed_interval_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            firing_times("0 0 * * *", utc(2024, 1, 2), utc(2024, 1, 1))

    def test_span_limit(self) -> None:
        start = utc(2024, 1, 1)
        ok_end = start + timedelta(days=MAX_SPAN_DAYS)
        self.assertEqual(count_firings("0 0 1 1 *", start, ok_end), 1)
        with self.assertRaises(ValueError):
            firing_times("0 0 * * *", start, ok_end + timedelta(minutes=1))

    def test_huge_datetime_range_does_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            firing_times("* * * * *", datetime.min.replace(tzinfo=UTC),
                         datetime.max.replace(tzinfo=UTC))

    def test_end_near_datetime_max_does_not_overflow(self) -> None:
        end = datetime.max.replace(tzinfo=UTC)
        start = end - timedelta(minutes=2)
        # Rounding end up to a whole minute would overflow: reported as ValueError.
        with self.assertRaises(ValueError):
            firing_times("* * * * *", start, end)
        # Whole-minute end at the very last representable minute works.
        got = firing_times("* * * * *", datetime.max.replace(tzinfo=UTC, second=0, microsecond=0) - timedelta(minutes=2),
                           datetime.max.replace(tzinfo=UTC, second=0, microsecond=0))
        self.assertEqual(len(got), 2)


class TestCountFirings(unittest.TestCase):
    def test_every_minute_for_one_hour(self) -> None:
        self.assertEqual(count_firings("* * * * *", utc(2024, 3, 1), utc(2024, 3, 1, 1)), 60)

    def test_empty_interval_is_zero(self) -> None:
        self.assertEqual(count_firings("* * * * *", utc(2024, 3, 1), utc(2024, 3, 1)), 0)

    def test_matches_firing_times_length(self) -> None:
        start, end = utc(2024, 2, 27), utc(2024, 3, 3)
        self.assertEqual(count_firings("*/7 3-5 * * 1-5", start, end),
                         len(firing_times("*/7 3-5 * * 1-5", start, end)))


class TestOverlapWindows(unittest.TestCase):
    def test_shared_single_minutes(self) -> None:
        got = overlap_windows("0 * * * *", "0 */2 * * *", utc(2024, 1, 1), utc(2024, 1, 1, 6))
        self.assertEqual(
            got,
            [
                OverlapWindow(utc(2024, 1, 1, 0), utc(2024, 1, 1, 0, 1)),
                OverlapWindow(utc(2024, 1, 1, 2), utc(2024, 1, 1, 2, 1)),
                OverlapWindow(utc(2024, 1, 1, 4), utc(2024, 1, 1, 4, 1)),
            ],
        )

    def test_adjacent_minutes_merge_into_one_window(self) -> None:
        got = overlap_windows("0-4 10 * * *", "2-6 10 * * *", utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(got, [OverlapWindow(utc(2024, 1, 1, 10, 2), utc(2024, 1, 1, 10, 5))])
        self.assertEqual(got[0].minutes, 3)

    def test_no_overlap_is_empty_list(self) -> None:
        self.assertEqual(overlap_windows("0 1 * * *", "0 2 * * *", utc(2024, 1, 1), utc(2024, 1, 2)), [])

    def test_identical_schedules_overlap_everywhere(self) -> None:
        got = overlap_windows("* * * * *", "* * * * *", utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(got, [OverlapWindow(utc(2024, 1, 1), utc(2024, 1, 2))])
        self.assertEqual(got[0].minutes, 1440)

    def test_windows_are_ascending_and_non_touching(self) -> None:
        got = overlap_windows("* * * * *", "0-10,20 * * * *", utc(2024, 1, 1), utc(2024, 1, 1, 2))
        self.assertEqual([w.start for w in got], sorted(w.start for w in got))
        for left, right in zip(got, got[1:]):
            self.assertLess(left.end, right.start)

    def test_window_clipped_to_interval(self) -> None:
        got = overlap_windows("* * * * *", "* * * * *", utc(2024, 1, 1, 0, 0, 30), utc(2024, 1, 1, 0, 3))
        self.assertEqual(got, [OverlapWindow(utc(2024, 1, 1, 0, 1), utc(2024, 1, 1, 0, 3))])

    def test_window_validation(self) -> None:
        with self.assertRaises(ValueError):
            OverlapWindow(utc(2024, 1, 1, 1), utc(2024, 1, 1, 1))
        with self.assertRaises(ValueError):
            OverlapWindow(utc(2024, 1, 1, 2), utc(2024, 1, 1, 1))
        with self.assertRaises(ValueError):
            OverlapWindow(datetime(2024, 1, 1), utc(2024, 1, 1, 1))
        with self.assertRaises(TypeError):
            OverlapWindow("2024", utc(2024, 1, 1, 1))  # type: ignore[arg-type]

    def test_bad_arguments_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            overlap_windows(None, "0 0 * * *", utc(2024, 1, 1), utc(2024, 1, 2))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            overlap_windows("0 0 * * *", "bad", utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            overlap_windows("0 0 * * *", "0 0 * * *", utc(2024, 1, 2), utc(2024, 1, 1))


class TestCountOverlapMinutes(unittest.TestCase):
    def test_counts_coincident_minutes(self) -> None:
        self.assertEqual(
            count_overlap_minutes("0,30 * * * *", "0 * * * *", utc(2024, 1, 1), utc(2024, 1, 2)),
            24,
        )

    def test_equals_sum_of_window_minutes(self) -> None:
        args = ("*/5 * * * *", "*/3 * * * *", utc(2024, 1, 1), utc(2024, 1, 3))
        total = sum(w.minutes for w in overlap_windows(*args))
        self.assertEqual(count_overlap_minutes(*args), total)

    def test_zero_when_disjoint(self) -> None:
        self.assertEqual(
            count_overlap_minutes("0 1 * * *", "0 2 * * *", utc(2024, 1, 1), utc(2024, 1, 2)), 0
        )

    def test_bad_arguments_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            count_overlap_minutes("* * * * *", 1, utc(2024, 1, 1), utc(2024, 1, 2))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            count_overlap_minutes("* * * * *", "* * * * *", datetime(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            count_overlap_minutes("* * * * *", "* * * * *", utc(2024, 1, 1), utc(2024, 1, 1) - timedelta(days=1))


if __name__ == "__main__":
    unittest.main()
