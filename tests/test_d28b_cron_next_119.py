import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_119 import (
    CronSchedule,
    cron_next,
    cron_next_times,
    parse_cron,
)

UTC = timezone.utc
EST = timezone(timedelta(hours=-5))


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
        self.assertTrue(schedule.dom_star)
        self.assertTrue(schedule.dow_star)

    def test_single_values(self) -> None:
        schedule = parse_cron("30 6 15 7 3")
        self.assertEqual(schedule.minutes, (30,))
        self.assertEqual(schedule.hours, (6,))
        self.assertEqual(schedule.days_of_month, (15,))
        self.assertEqual(schedule.months, (7,))
        self.assertEqual(schedule.days_of_week, (3,))
        self.assertFalse(schedule.dom_star)
        self.assertFalse(schedule.dow_star)

    def test_ranges_lists_and_steps(self) -> None:
        schedule = parse_cron("0,15,45 1-3 */10 1-12/5 0-6/2")
        self.assertEqual(schedule.minutes, (0, 15, 45))
        self.assertEqual(schedule.hours, (1, 2, 3))
        self.assertEqual(schedule.days_of_month, (1, 11, 21, 31))
        self.assertEqual(schedule.months, (1, 6, 11))
        self.assertEqual(schedule.days_of_week, (0, 2, 4, 6))

    def test_step_from_single_value_runs_to_field_max(self) -> None:
        self.assertEqual(parse_cron("5/20 * * * *").minutes, (5, 25, 45))

    def test_duplicates_are_merged_and_sorted(self) -> None:
        self.assertEqual(parse_cron("5,1,5,3 * * * *").minutes, (1, 3, 5))

    def test_day_of_week_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_month_and_weekday_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * JAN-mar MON,fri")
        self.assertEqual(schedule.months, (1, 2, 3))
        self.assertEqual(schedule.days_of_week, (1, 5))

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_cron("  0\t0 *  * *\n"), parse_cron("0 0 * * *"))

    def test_dom_star_flag_for_stepped_wildcard(self) -> None:
        schedule = parse_cron("0 0 */2 * 1")
        self.assertTrue(schedule.dom_star)
        self.assertFalse(schedule.dow_star)

    def test_schedule_is_frozen_and_typed(self) -> None:
        schedule = parse_cron("0 0 * * *")
        self.assertIsInstance(schedule, CronSchedule)
        with self.assertRaises(FrozenInstanceError):
            schedule.minutes = (1,)  # type: ignore[misc]

    def test_equal_expressions_compare_equal(self) -> None:
        self.assertEqual(parse_cron("1,0 * * * *"), parse_cron("0,1 * * * *"))


class TestParseCronErrors(unittest.TestCase):
    def test_non_string_is_type_error(self) -> None:
        for bad in (None, b"0 0 * * *", ["0", "0", "*", "*", "*"], 0):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_cron(bad)  # type: ignore[arg-type]

    def test_empty_and_blank_are_value_errors(self) -> None:
        for bad in ("", "   ", "\n\t"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_wrong_field_count(self) -> None:
        for bad in ("* * * *", "* * * * * *", "@daily", "0 0 * * * *"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_out_of_range_values(self) -> None:
        bad_expressions = (
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
        )
        for bad in bad_expressions:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_out_of_range_inside_range_or_list(self) -> None:
        for bad in ("0-60 * * * *", "* * * * 0-8", "1,61 * * * *", "* * 5-40 * *"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_reversed_range(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("10-5 * * * *")

    def test_zero_or_negative_step(self) -> None:
        for bad in ("*/0 * * * *", "* * * * 0-6/0", "*/-1 * * * *"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_malformed_tokens(self) -> None:
        bad_expressions = (
            "a * * * *",
            "1.5 * * * *",
            "-1 * * * *",
            "+1 * * * *",
            "1- * * * *",
            "-5 * * * *",
            "1-2-3 * * * *",
            "*/ * * * *",
            "1/ * * * *",
            "1,,2 * * * *",
            "1, * * * *",
            "* * * * MONDAY",
            "* * * jan-foo *",
            "* * L * *",
        )
        for bad in bad_expressions:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cron(bad)

    def test_non_ascii_digits_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("\u0661 * * * *")

    def test_huge_numbers_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("9" * 5000 + " * * * *")
        with self.assertRaises(ValueError):
            parse_cron("* * * * */" + "9" * 5000)


class TestCronNextHappyPaths(unittest.TestCase):
    def test_every_minute_advances_by_one_minute(self) -> None:
        self.assertEqual(cron_next("* * * * *", utc(2024, 1, 1, 10, 0)), utc(2024, 1, 1, 10, 1))

    def test_strictly_after_when_exactly_on_match(self) -> None:
        self.assertEqual(cron_next("0 12 * * *", utc(2024, 3, 1, 12, 0)), utc(2024, 3, 2, 12, 0))

    def test_seconds_before_match_still_fires_at_match(self) -> None:
        self.assertEqual(
            cron_next("0 12 * * *", utc(2024, 3, 1, 11, 59, 59, 999999)), utc(2024, 3, 1, 12, 0)
        )

    def test_seconds_after_match_moves_to_next(self) -> None:
        self.assertEqual(
            cron_next("0 12 * * *", utc(2024, 3, 1, 12, 0, 1)), utc(2024, 3, 2, 12, 0)
        )

    def test_hourly_at_fifteen_minutes(self) -> None:
        self.assertEqual(cron_next("15 * * * *", utc(2024, 1, 1, 0, 20)), utc(2024, 1, 1, 1, 15))

    def test_rolls_over_to_next_day(self) -> None:
        self.assertEqual(cron_next("30 9 * * *", utc(2024, 1, 1, 9, 45)), utc(2024, 1, 2, 9, 30))

    def test_rolls_over_to_next_month_and_year(self) -> None:
        self.assertEqual(cron_next("0 0 1 * *", utc(2024, 12, 15)), utc(2025, 1, 1, 0, 0))

    def test_leap_day(self) -> None:
        self.assertEqual(cron_next("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29))

    def test_month_list(self) -> None:
        self.assertEqual(cron_next("0 0 1 3,9 *", utc(2024, 4, 1)), utc(2024, 9, 1))

    def test_weekday_only(self) -> None:
        # 2024-01-01 was a Monday; next Friday is 2024-01-05.
        self.assertEqual(cron_next("0 9 * * 5", utc(2024, 1, 1)), utc(2024, 1, 5, 9, 0))

    def test_sunday_as_zero_and_seven(self) -> None:
        after = utc(2024, 1, 1)  # Monday
        self.assertEqual(cron_next("0 0 * * 0", after), utc(2024, 1, 7))
        self.assertEqual(cron_next("0 0 * * 7", after), utc(2024, 1, 7))

    def test_dom_and_dow_both_restricted_use_or(self) -> None:
        # Day 15 of the month OR any Friday (5).
        self.assertEqual(cron_next("0 0 15 * 5", utc(2024, 1, 1)), utc(2024, 1, 5))
        self.assertEqual(cron_next("0 0 15 * 5", utc(2024, 1, 6)), utc(2024, 1, 12))
        self.assertEqual(cron_next("0 0 15 * 5", utc(2024, 1, 12)), utc(2024, 1, 15))

    def test_dom_star_uses_and_with_weekday(self) -> None:
        # Starts with '*' in day-of-month, so only Fridays match.
        self.assertEqual(cron_next("0 0 */2 * 5", utc(2024, 1, 1)), utc(2024, 1, 5))
        self.assertEqual(cron_next("0 0 * * 5", utc(2024, 1, 6)), utc(2024, 1, 12))

    def test_dow_star_uses_and_with_day_of_month(self) -> None:
        self.assertEqual(cron_next("0 0 13 * *", utc(2024, 1, 1)), utc(2024, 1, 13))

    def test_stepped_minutes_roll_into_next_hour(self) -> None:
        self.assertEqual(cron_next("*/20 * * * *", utc(2024, 1, 1, 0, 41)), utc(2024, 1, 1, 1, 0))

    def test_non_utc_aware_input_is_converted(self) -> None:
        # 07:30 at UTC-5 is 12:30 UTC; next 13:00 UTC match is 13:00 UTC.
        after = datetime(2024, 1, 1, 7, 30, tzinfo=EST)
        self.assertEqual(cron_next("0 13 * * *", after), utc(2024, 1, 1, 13, 0))

    def test_result_is_utc_aware(self) -> None:
        result = cron_next("0 0 * * *", datetime(2024, 1, 1, 5, 0, tzinfo=EST))
        self.assertEqual(result.utcoffset(), timedelta(0))
        self.assertEqual(result.second, 0)
        self.assertEqual(result.microsecond, 0)

    def test_accepts_datetime_subclass_values(self) -> None:
        class Stamp(datetime):
            pass

        after = Stamp(2024, 1, 1, 0, 0, tzinfo=UTC)
        self.assertEqual(cron_next("5 0 * * *", after), utc(2024, 1, 1, 0, 5))


class TestCronNextBoundaries(unittest.TestCase):
    def test_end_of_year_wrap(self) -> None:
        self.assertEqual(
            cron_next("59 23 31 12 *", utc(2024, 12, 31, 23, 58)), utc(2024, 12, 31, 23, 59)
        )

    def test_impossible_date_raises(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("0 0 31 2 *", utc(2024, 1, 1))

    def test_never_matching_weekday_date_combination_is_bounded(self) -> None:
        # Feb 30 never exists, but the OR rule still matches February Sundays.
        self.assertEqual(cron_next("0 0 30 2 0", utc(2024, 1, 1)), utc(2024, 2, 4))

    def test_near_datetime_max_still_finds_next(self) -> None:
        self.assertEqual(
            cron_next("0 0 * * *", datetime(9999, 12, 30, 12, 0, tzinfo=UTC)),
            datetime(9999, 12, 31, 0, 0, tzinfo=UTC),
        )

    def test_no_match_past_datetime_max_raises(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("0 0 1 1 *", datetime(9999, 6, 1, tzinfo=UTC))

    def test_datetime_max_cannot_advance_one_minute(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("* * * * *", datetime.max.replace(tzinfo=UTC))

    def test_min_datetime_with_positive_offset_overflows_cleanly(self) -> None:
        plus = timezone(timedelta(hours=5))
        with self.assertRaises(ValueError):
            cron_next("* * * * *", datetime.min.replace(tzinfo=plus))


class TestCronNextInputErrors(unittest.TestCase):
    def test_naive_datetime_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("* * * * *", datetime(2024, 1, 1))

    def test_non_datetime_is_type_error(self) -> None:
        for bad in (None, "2024-01-01", 0, 1704067200.0, timedelta(0)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    cron_next("* * * * *", bad)  # type: ignore[arg-type]

    def test_bad_expression_propagates(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("61 * * * *", utc(2024, 1, 1))
        with self.assertRaises(TypeError):
            cron_next(None, utc(2024, 1, 1))  # type: ignore[arg-type]


class TestCronNextTimes(unittest.TestCase):
    def test_returns_ascending_sequence(self) -> None:
        times = cron_next_times("0 */6 * * *", utc(2024, 1, 1), 5)
        self.assertEqual(
            times,
            [
                utc(2024, 1, 1, 6),
                utc(2024, 1, 1, 12),
                utc(2024, 1, 1, 18),
                utc(2024, 1, 2, 0),
                utc(2024, 1, 2, 6),
            ],
        )
        self.assertEqual(times, sorted(times))

    def test_each_result_matches_chained_cron_next(self) -> None:
        times = cron_next_times("*/7 9-10 * * 1-5", utc(2024, 1, 1), 6)
        current = utc(2024, 1, 1)
        for expected in times:
            current = cron_next("*/7 9-10 * * 1-5", current)
            self.assertEqual(current, expected)

    def test_zero_count_returns_empty_list(self) -> None:
        self.assertEqual(cron_next_times("* * * * *", utc(2024, 1, 1), 0), [])

    def test_repeated_calls_are_deterministic(self) -> None:
        first = cron_next_times("13 4 * * 0", utc(2023, 6, 1), 4)
        second = cron_next_times("13 4 * * 0", utc(2023, 6, 1), 4)
        self.assertEqual(first, second)

    def test_negative_count_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            cron_next_times("* * * * *", utc(2024, 1, 1), -1)

    def test_non_int_count_is_type_error(self) -> None:
        for bad in (True, False, 1.0, "3", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    cron_next_times("* * * * *", utc(2024, 1, 1), bad)  # type: ignore[arg-type]

    def test_exhausting_impossible_schedule_raises(self) -> None:
        with self.assertRaises(ValueError):
            cron_next_times("0 0 31 2 *", utc(2024, 1, 1), 1)

    def test_naive_start_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            cron_next_times("* * * * *", datetime(2024, 1, 1), 1)


if __name__ == "__main__":
    unittest.main()
