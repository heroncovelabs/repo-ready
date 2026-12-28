import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_109 import (
    MAX_FIRES,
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
        self.assertEqual(schedule.minutes, tuple(range(60)))
        self.assertEqual(schedule.hours, tuple(range(24)))
        self.assertEqual(schedule.days_of_month, tuple(range(1, 32)))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.days_of_week, tuple(range(7)))
        self.assertFalse(schedule.dom_restricted)
        self.assertFalse(schedule.dow_restricted)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self) -> None:
        schedule = parse_cron("30,5,5,10-12 */6 1-10/3 * *")
        self.assertEqual(schedule.minutes, (5, 10, 11, 12, 30))
        self.assertEqual(schedule.hours, (0, 6, 12, 18))
        self.assertEqual(schedule.days_of_month, (1, 4, 7, 10))

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/3 * * * *").minutes, (50, 53, 56, 59))

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
        self.assertEqual(schedule.months, (1, 3, 4, 5))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))

    def test_sunday_as_seven_is_normalised(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 0,7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_boundary_values_accepted(self) -> None:
        schedule = parse_cron("0,59 0,23 1,31 1,12 0,7")
        self.assertEqual(schedule.minutes, (0, 59))
        self.assertEqual(schedule.hours, (0, 23))
        self.assertEqual(schedule.days_of_month, (1, 31))
        self.assertEqual(schedule.months, (1, 12))

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_cron("  0\t12  *  * *\n"), parse_cron("0 12 * * *"))

    def test_restriction_flags(self) -> None:
        schedule = parse_cron("0 0 1 * MON")
        self.assertTrue(schedule.dom_restricted)
        self.assertTrue(schedule.dow_restricted)
        self.assertFalse(parse_cron("0 0 */2 * *").dom_restricted)

    def test_rejects_wrong_field_count(self) -> None:
        for expression in ("", "   ", "* * * *", "* * * * * *"):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_cron(expression)

    def test_rejects_out_of_range_values(self) -> None:
        for expression in (
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_cron(expression)

    def test_rejects_malformed_fields(self) -> None:
        for expression in (
            "a * * * *",
            "-1 * * * *",
            "1- * * * *",
            "1-2-3 * * * *",
            "5-1 * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "*/x * * * *",
            "1/2/3 * * * *",
            "1,,2 * * * *",
            ", * * * *",
            "** * * * *",
            "١ * * * *",
            "* * * FOO *",
            "* * * * JAN",
            "* * * MON *",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_cron(expression)

    def test_rejects_impossible_dates(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *"):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_cron(expression)

    def test_impossible_date_allowed_when_weekday_restricted(self) -> None:
        schedule = parse_cron("0 0 30 2 MON")
        # First Monday of February 2024.
        self.assertEqual(next_fire(schedule, utc(2024, 1, 1)), utc(2024, 2, 5))

    def test_rejects_non_string(self) -> None:
        for value in (None, 5, ["*"] * 5):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_cron(value)  # type: ignore[arg-type]


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", utc(2024, 5, 1, 12, 0)), utc(2024, 5, 1, 12, 1))

    def test_seconds_are_truncated(self) -> None:
        after = datetime(2024, 5, 1, 12, 0, 59, 999999, tzinfo=UTC)
        self.assertEqual(next_fire("* * * * *", after), utc(2024, 5, 1, 12, 1))

    def test_hourly_and_daily(self) -> None:
        self.assertEqual(next_fire("15 * * * *", utc(2024, 5, 1, 12, 15)), utc(2024, 5, 1, 13, 15))
        self.assertEqual(next_fire("0 9 * * *", utc(2024, 5, 1, 9, 0)), utc(2024, 5, 2, 9, 0))

    def test_rolls_over_year_end(self) -> None:
        self.assertEqual(next_fire("0 0 1 1 *", utc(2024, 12, 31, 23, 59)), utc(2025, 1, 1))
        self.assertEqual(next_fire("* * * * *", utc(2024, 12, 31, 23, 59)), utc(2025, 1, 1))

    def test_skips_months_without_day(self) -> None:
        self.assertEqual(next_fire("0 0 31 * *", utc(2024, 4, 1)), utc(2024, 5, 31))

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29))
        # 2100 is not a leap year, so the gap is eight years.
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_weekday_only(self) -> None:
        # 2024-06-01 is a Saturday.
        self.assertEqual(next_fire("30 8 * * MON-FRI", utc(2024, 6, 1)), utc(2024, 6, 3, 8, 30))
        self.assertEqual(next_fire("0 0 * * 7", utc(2024, 6, 1)), utc(2024, 6, 2))

    def test_day_fields_combine_with_or_when_both_restricted(self) -> None:
        # The 15th or any Friday; 2024-06-07 is a Friday.
        self.assertEqual(next_fire("0 0 15 * FRI", utc(2024, 6, 1)), utc(2024, 6, 7))
        self.assertEqual(next_fire("0 0 15 * FRI", utc(2024, 6, 14)), utc(2024, 6, 15))

    def test_day_fields_combine_with_and_when_one_is_wildcard(self) -> None:
        # Odd days that are Mondays: 2024-06-03 is the first such day in June.
        self.assertEqual(next_fire("0 0 */2 * MON", utc(2024, 6, 1)), utc(2024, 6, 3))
        self.assertEqual(next_fire("0 0 */2 * MON", utc(2024, 6, 3)), utc(2024, 6, 17))

    def test_converts_aware_input_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2024, 5, 1, 1, 30, tzinfo=plus_two)
        result = next_fire("0 0 * * *", after)
        self.assertEqual(result, utc(2024, 5, 1))
        self.assertIs(result.tzinfo, UTC)

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/10 * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(next_fire(schedule, utc(2024, 1, 1, 0, 5)), utc(2024, 1, 1, 0, 10))

    def test_matches_agrees_with_result(self) -> None:
        schedule = parse_cron("7 3 * * TUE")
        result = next_fire(schedule, utc(2024, 1, 1))
        self.assertTrue(schedule.matches(result))
        self.assertFalse(schedule.matches(result + timedelta(minutes=1)))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * * * *", datetime(2024, 1, 1))

    def test_rejects_non_datetime(self) -> None:
        for value in (None, "2024-01-01", 0):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    next_fire("* * * * *", value)  # type: ignore[arg-type]

    def test_rejects_invalid_expression(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("bad", utc(2024, 1, 1))

    def test_end_of_representable_range(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * * * *", utc(9999, 12, 31, 23, 59))


class TestNextFires(unittest.TestCase):
    def test_returns_ascending_sequence(self) -> None:
        fires = next_fires("0 */8 * * *", utc(2024, 1, 1), 4)
        self.assertEqual(
            fires,
            [utc(2024, 1, 1, 8), utc(2024, 1, 1, 16), utc(2024, 1, 2, 0), utc(2024, 1, 2, 8)],
        )

    def test_is_deterministic(self) -> None:
        after = utc(2024, 2, 27, 23, 0)
        self.assertEqual(
            next_fires("*/20 22-23,0 * * *", after, 10),
            next_fires("*/20 22-23,0 * * *", after, 10),
        )

    def test_zero_count_returns_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2024, 1, 1), 0), [])

    def test_maximum_count(self) -> None:
        fires = next_fires("* * * * *", utc(2024, 1, 1), MAX_FIRES)
        self.assertEqual(len(fires), MAX_FIRES)
        self.assertEqual(fires[-1], utc(2024, 1, 1) + timedelta(minutes=MAX_FIRES))

    def test_rejects_invalid_count(self) -> None:
        for count in (-1, MAX_FIRES + 1):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    next_fires("* * * * *", utc(2024, 1, 1), count)
        for count in (True, 1.0, "3", None):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    next_fires("* * * * *", utc(2024, 1, 1), count)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
