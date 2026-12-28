import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_049 import (
    CronError,
    CronSchedule,
    next_fire,
    next_fires,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_expand_to_full_ranges(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(schedule.minute.values, tuple(range(60)))
        self.assertEqual(schedule.hour.values, tuple(range(24)))
        self.assertEqual(schedule.day_of_month.values, tuple(range(1, 32)))
        self.assertEqual(schedule.month.values, tuple(range(1, 13)))
        self.assertEqual(schedule.day_of_week.values, tuple(range(7)))
        self.assertTrue(schedule.minute.wildcard)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self) -> None:
        schedule = parse_cron("30,0,15,0 9-17/4 1-10/3 */6 1-5")
        self.assertEqual(schedule.minute.values, (0, 15, 30))
        self.assertEqual(schedule.hour.values, (9, 13, 17))
        self.assertEqual(schedule.day_of_month.values, (1, 4, 7, 10))
        self.assertEqual(schedule.month.values, (1, 7))
        self.assertEqual(schedule.day_of_week.values, (1, 2, 3, 4, 5))
        self.assertFalse(schedule.day_of_week.wildcard)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minute.values, (50, 55))

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan-MAR,Dec mon,FRI")
        self.assertEqual(schedule.month.values, (1, 2, 3, 12))
        self.assertEqual(schedule.day_of_week.values, (1, 5))

    def test_sunday_seven_folds_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").day_of_week.values, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").day_of_week.values, (0, 5, 6))

    def test_boundary_values_accepted(self) -> None:
        schedule = parse_cron("59 23 31 12 6")
        self.assertEqual(schedule.minute.values, (59,))
        self.assertEqual(schedule.hour.values, (23,))
        self.assertEqual(schedule.day_of_month.values, (31,))

    def test_expression_whitespace_is_normalised(self) -> None:
        self.assertEqual(parse_cron("  0\t12  * *   * ").expression, "0 12 * * *")

    def test_invalid_expressions_raise(self) -> None:
        bad = [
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
            "+1 * * * *",
            "a * * * *",
            "1,,2 * * * *",
            "1, * * * *",
            "5-1 * * * *",
            "1-2-3 * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "*/x * * * *",
            "1/2/3 * * * *",
            "** * * * *",
            "* * * FOO *",
            "* * * * MON-FOO",
            "² * * * *",
            "0 0 30 2 *",
            "0 0 31 4,6,9,11 *",
        ]
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(CronError):
                    parse_cron(expression)

    def test_non_string_expression_raises(self) -> None:
        for value in (None, 5, b"* * * * *", ["*"] * 5):
            with self.subTest(value=value):
                with self.assertRaises(CronError):
                    parse_cron(value)  # type: ignore[arg-type]

    def test_cron_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CronError, ValueError))

    def test_impossible_day_allowed_when_day_of_week_can_fire(self) -> None:
        schedule = parse_cron("0 0 30 2 1")
        self.assertEqual(next_fire(schedule, utc(2024, 1, 1)), utc(2024, 2, 5))


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", utc(2024, 1, 1, 0, 0)), utc(2024, 1, 1, 0, 1))

    def test_seconds_and_microseconds_are_truncated(self) -> None:
        after = utc(2024, 1, 1, 10, 0, 59, 999999)
        self.assertEqual(next_fire("* * * * *", after), utc(2024, 1, 1, 10, 1))

    def test_daily_at_fixed_time(self) -> None:
        self.assertEqual(next_fire("30 9 * * *", utc(2024, 3, 10, 9, 29)), utc(2024, 3, 10, 9, 30))
        self.assertEqual(next_fire("30 9 * * *", utc(2024, 3, 10, 9, 30)), utc(2024, 3, 11, 9, 30))

    def test_rolls_over_year_end(self) -> None:
        self.assertEqual(next_fire("0 0 1 1 *", utc(2024, 12, 31, 23, 59)), utc(2025, 1, 1))

    def test_last_minute_of_year(self) -> None:
        self.assertEqual(
            next_fire("59 23 31 12 *", utc(2024, 6, 1)), utc(2024, 12, 31, 23, 59)
        )

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2023, 1, 1)), utc(2024, 2, 29))
        self.assertEqual(next_fire("0 0 29 2 *", utc(2024, 2, 29)), utc(2028, 2, 29))

    def test_leap_day_across_skipped_century(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_day_31_skips_short_months(self) -> None:
        self.assertEqual(next_fire("0 12 31 * *", utc(2024, 4, 1)), utc(2024, 5, 31, 12))

    def test_day_of_week_only(self) -> None:
        # 2024-01-01 is a Monday.
        self.assertEqual(next_fire("0 8 * * 0", utc(2024, 1, 1)), utc(2024, 1, 7, 8))
        self.assertEqual(next_fire("0 8 * * 7", utc(2024, 1, 1)), utc(2024, 1, 7, 8))
        self.assertEqual(next_fire("0 8 * * MON", utc(2024, 1, 1, 8)), utc(2024, 1, 8, 8))

    def test_day_of_month_or_day_of_week_when_both_restricted(self) -> None:
        # Fires on the 15th or on any Friday; 2024-01-05 is a Friday.
        self.assertEqual(next_fire("0 0 15 * 5", utc(2024, 1, 1)), utc(2024, 1, 5))
        self.assertEqual(next_fire("0 0 15 * 5", utc(2024, 1, 12)), utc(2024, 1, 15))

    def test_wildcard_step_day_of_month_combines_with_and(self) -> None:
        # "*/2" is wildcard-based, so the day must be odd AND a Monday.
        self.assertEqual(next_fire("0 0 */2 * 1", utc(2024, 1, 2)), utc(2024, 1, 15))

    def test_hour_and_minute_steps(self) -> None:
        self.assertEqual(next_fire("*/15 */6 * * *", utc(2024, 1, 1, 0, 50)), utc(2024, 1, 1, 6))

    def test_non_utc_input_is_converted_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        result = next_fire("0 * * * *", datetime(2024, 1, 1, 1, 30, tzinfo=plus_two))
        self.assertEqual(result, utc(2024, 1, 1, 0))
        self.assertIs(result.tzinfo, UTC)

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("0 0 * * *")
        self.assertEqual(next_fire(schedule, utc(2024, 1, 1)), utc(2024, 1, 2))

    def test_result_matches_schedule(self) -> None:
        schedule = parse_cron("7 3 * 2 2")
        result = next_fire(schedule, utc(2024, 1, 1))
        self.assertTrue(schedule.matches(result))
        self.assertEqual(result, utc(2024, 2, 6, 3, 7))

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(CronError):
            next_fire("* * * * *", datetime(2024, 1, 1))

    def test_non_datetime_rejected(self) -> None:
        for value in (None, "2024-01-01T00:00:00Z", 0):
            with self.subTest(value=value):
                with self.assertRaises(CronError):
                    next_fire("* * * * *", value)  # type: ignore[arg-type]

    def test_invalid_expression_rejected(self) -> None:
        with self.assertRaises(CronError):
            next_fire("bad", utc(2024, 1, 1))

    def test_no_fire_before_datetime_max_raises(self) -> None:
        with self.assertRaises(CronError):
            next_fire("0 0 1 1 *", utc(9999, 6, 1))

    def test_deterministic(self) -> None:
        after = utc(2024, 5, 17, 13, 42)
        results = {next_fire("*/7 1-3 * * 1-5", after) for _ in range(5)}
        self.assertEqual(len(results), 1)


class TestNextFires(unittest.TestCase):
    def test_returns_ascending_sequence(self) -> None:
        fires = next_fires("0 */8 * * *", utc(2024, 1, 1, 1), 4)
        self.assertEqual(
            fires,
            [utc(2024, 1, 1, 8), utc(2024, 1, 1, 16), utc(2024, 1, 2), utc(2024, 1, 2, 8)],
        )
        self.assertEqual(fires, sorted(fires))

    def test_zero_count_returns_empty_list(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2024, 1, 1), 0), [])

    def test_matches_repeated_next_fire(self) -> None:
        after = utc(2024, 2, 27)
        fires = next_fires("15 6 * * *", after, 3)
        moment = after
        for fire in fires:
            moment = next_fire("15 6 * * *", moment)
            self.assertEqual(fire, moment)

    def test_invalid_count_rejected(self) -> None:
        for count in (-1, 1.0, "3", True, None):
            with self.subTest(count=count):
                with self.assertRaises(CronError):
                    next_fires("* * * * *", utc(2024, 1, 1), count)  # type: ignore[arg-type]

    def test_invalid_after_rejected_even_for_zero_count(self) -> None:
        with self.assertRaises(CronError):
            next_fires("* * * * *", datetime(2024, 1, 1), 0)


if __name__ == "__main__":
    unittest.main()
