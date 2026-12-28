import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_169 import (
    CronError,
    CronSchedule,
    next_fire,
    next_fires,
    parse_cron,
)


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_all_wildcards_expand_full_ranges(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, tuple(range(60)))
        self.assertEqual(schedule.hours, tuple(range(24)))
        self.assertEqual(schedule.days_of_month, tuple(range(1, 32)))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.days_of_week, tuple(range(7)))
        self.assertFalse(schedule.day_of_month_restricted)
        self.assertFalse(schedule.day_of_week_restricted)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self) -> None:
        schedule = parse_cron("30,0,15,0 */6 1-10/3 2/5 *")
        self.assertEqual(schedule.minutes, (0, 15, 30))
        self.assertEqual(schedule.hours, (0, 6, 12, 18))
        self.assertEqual(schedule.days_of_month, (1, 4, 7, 10))
        self.assertEqual(schedule.months, (2, 7, 12))
        self.assertTrue(schedule.day_of_month_restricted)

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
        self.assertEqual(schedule.months, (1, 3, 4, 5))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(schedule.day_of_week_restricted)

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_boundary_values_accepted(self) -> None:
        schedule = parse_cron("0,59 0,23 1,31 1,12 0,6")
        self.assertEqual(schedule.minutes, (0, 59))
        self.assertEqual(schedule.hours, (0, 23))
        self.assertEqual(schedule.days_of_month, (1, 31))
        self.assertEqual(schedule.months, (1, 12))
        self.assertEqual(schedule.days_of_week, (0, 6))

    def test_extra_whitespace_is_tolerated(self) -> None:
        self.assertEqual(parse_cron("  5\t4  *  *  * "), parse_cron("5 4 * * *"))

    def test_star_step_does_not_restrict_day_fields(self) -> None:
        schedule = parse_cron("0 0 */2 * */2")
        self.assertFalse(schedule.day_of_month_restricted)
        self.assertFalse(schedule.day_of_week_restricted)

    def test_returns_frozen_dataclass(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        with self.assertRaises(AttributeError):
            schedule.minutes = (1,)  # type: ignore[misc]


class TestParseCronErrors(unittest.TestCase):
    def test_empty_and_blank_expressions(self) -> None:
        for expression in ("", "   ", "\t\n"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "empty"):
                    parse_cron(expression)

    def test_wrong_field_count(self) -> None:
        for expression in ("* * * *", "* * * * * *", "0"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "5 fields"):
                    parse_cron(expression)

    def test_non_string_rejected(self) -> None:
        for value in (None, 5, ["*"] * 5, b"* * * * *"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_cron(value)  # type: ignore[arg-type]

    def test_out_of_range_values(self) -> None:
        for expression in (
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "0-60 * * * *",
        ):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "out of range"):
                    parse_cron(expression)

    def test_malformed_tokens(self) -> None:
        for expression in (
            "a * * * *",
            "1.5 * * * *",
            "-1 * * * *",
            "+1 * * * *",
            "1- * * * *",
            "1-2-3 * * * *",
            "*-5 * * * *",
            "/5 * * * *",
            "*/ * * * *",
            "*/x * * * *",
            "1,,2 * * * *",
            "1, * * * *",
            ", * * * *",
            "* * * JANUARY *",
            "* * * * MON/SUN",
            "* JAN * * *",
            "* * * * ١",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(CronError):
                    parse_cron(expression)

    def test_zero_step_rejected(self) -> None:
        with self.assertRaisesRegex(CronError, "step"):
            parse_cron("*/0 * * * *")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaisesRegex(CronError, "range start exceeds end"):
            parse_cron("* 10-5 * * *")

    def test_impossible_date_rejected(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "never fire"):
                    parse_cron(expression)

    def test_impossible_date_allowed_when_weekday_restricted(self) -> None:
        # Day-of-month OR day-of-week: Mondays in February still fire.
        self.assertEqual(
            next_fire("0 0 30 2 1", utc(2024, 1, 1)),
            utc(2024, 2, 5),
        )

    def test_cron_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CronError, ValueError))


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", utc(2024, 1, 1, 12, 0)), utc(2024, 1, 1, 12, 1))

    def test_seconds_are_truncated(self) -> None:
        after = datetime(2024, 1, 1, 12, 0, 59, 999999, tzinfo=timezone.utc)
        result = next_fire("* * * * *", after)
        self.assertEqual(result, utc(2024, 1, 1, 12, 1))
        self.assertEqual((result.second, result.microsecond), (0, 0))

    def test_result_is_utc(self) -> None:
        self.assertIs(next_fire("* * * * *", utc(2024, 1, 1)).tzinfo, timezone.utc)

    def test_non_utc_input_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2024, 1, 1, 1, 30, tzinfo=plus_two)  # 2023-12-31 23:30 UTC
        self.assertEqual(next_fire("0 0 * * *", after), utc(2024, 1, 1))

    def test_daily_rolls_to_next_day(self) -> None:
        self.assertEqual(next_fire("30 9 * * *", utc(2024, 3, 10, 9, 30)), utc(2024, 3, 11, 9, 30))
        self.assertEqual(next_fire("30 9 * * *", utc(2024, 3, 10, 9, 29)), utc(2024, 3, 10, 9, 30))

    def test_year_rollover(self) -> None:
        self.assertEqual(next_fire("0 0 1 1 *", utc(2024, 12, 31, 23, 59)), utc(2025, 1, 1))

    def test_month_end_skips_short_months(self) -> None:
        self.assertEqual(next_fire("0 0 31 * *", utc(2024, 1, 31)), utc(2024, 3, 31))
        self.assertEqual(next_fire("0 0 31 * *", utc(2024, 4, 1)), utc(2024, 5, 31))

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29))
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_weekday_only(self) -> None:
        # 2024-01-05 is a Friday.
        self.assertEqual(next_fire("0 9 * * MON-FRI", utc(2024, 1, 5, 10)), utc(2024, 1, 8, 9))

    def test_sunday_as_zero_and_seven(self) -> None:
        # 2024-01-07 is a Sunday.
        for expression in ("0 0 * * 0", "0 0 * * 7", "0 0 * * SUN"):
            with self.subTest(expression=expression):
                self.assertEqual(next_fire(expression, utc(2024, 1, 1)), utc(2024, 1, 7))

    def test_day_of_month_or_day_of_week_when_both_restricted(self) -> None:
        # 2024-01-01 is a Monday; fires on the 15th or any Friday.
        self.assertEqual(next_fire("0 0 15 * FRI", utc(2024, 1, 1)), utc(2024, 1, 5))
        self.assertEqual(next_fire("0 0 15 * FRI", utc(2024, 1, 12)), utc(2024, 1, 15))

    def test_day_of_month_and_star_step_weekday_intersect(self) -> None:
        # */5 weekday (Sunday, Friday) starts with '*', so both fields must match (AND).
        # The first Friday the 13th after 2024-01-01 is 2024-09-13.
        self.assertEqual(next_fire("0 0 13 * */5", utc(2024, 1, 1)), utc(2024, 9, 13))

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/15 * * * *")
        self.assertEqual(next_fire(schedule, utc(2024, 1, 1, 0, 7)), utc(2024, 1, 1, 0, 15))

    def test_last_minute_of_year(self) -> None:
        self.assertEqual(
            next_fire("59 23 31 12 *", utc(2024, 1, 1)),
            utc(2024, 12, 31, 23, 59),
        )

    def test_matches_agrees_with_result(self) -> None:
        schedule = parse_cron("5,35 */4 * * 1-5")
        result = next_fire(schedule, utc(2024, 6, 1))
        self.assertTrue(schedule.matches(result))
        self.assertFalse(schedule.matches(result - timedelta(minutes=1)))


class TestNextFireErrors(unittest.TestCase):
    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaisesRegex(CronError, "timezone-aware"):
            next_fire("* * * * *", datetime(2024, 1, 1))

    def test_non_datetime_rejected(self) -> None:
        for value in ("2024-01-01", 0, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    next_fire("* * * * *", value)  # type: ignore[arg-type]

    def test_bad_schedule_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_fire(42, utc(2024, 1, 1))  # type: ignore[arg-type]

    def test_beyond_datetime_range(self) -> None:
        with self.assertRaisesRegex(CronError, "datetime range"):
            next_fire("0 0 1 1 *", utc(9999, 6, 1))

    def test_malformed_expression_propagates(self) -> None:
        with self.assertRaises(CronError):
            next_fire("bad", utc(2024, 1, 1))


class TestNextFires(unittest.TestCase):
    def test_sequence_is_ascending_and_deterministic(self) -> None:
        after = utc(2024, 1, 1, 0, 0, 30)
        expected = [
            utc(2024, 1, 1, 0, 15),
            utc(2024, 1, 1, 0, 30),
            utc(2024, 1, 1, 0, 45),
            utc(2024, 1, 1, 1, 0),
        ]
        self.assertEqual(next_fires("*/15 * * * *", after, 4), expected)
        self.assertEqual(next_fires("*/15 * * * *", after, 4), expected)

    def test_zero_count_returns_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2024, 1, 1), 0), [])

    def test_invalid_count(self) -> None:
        with self.assertRaises(CronError):
            next_fires("* * * * *", utc(2024, 1, 1), -1)
        for count in (1.0, "3", True, None):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    next_fires("* * * * *", utc(2024, 1, 1), count)  # type: ignore[arg-type]

    def test_zero_count_still_validates_expression(self) -> None:
        with self.assertRaises(CronError):
            next_fires("", utc(2024, 1, 1), 0)

    def test_zero_count_still_validates_schedule_and_after(self) -> None:
        with self.assertRaises(TypeError):
            next_fires(42, utc(2024, 1, 1), 0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(CronError, "timezone-aware"):
            next_fires("* * * * *", datetime(2024, 1, 1), 0)


if __name__ == "__main__":
    unittest.main()
