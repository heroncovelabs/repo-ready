import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.d28b_cron_next_129 import CronSchedule, next_fire, next_fires, parse_cron

UTC = timezone.utc


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_all_wildcards(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, tuple(range(60)))
        self.assertEqual(schedule.hours, tuple(range(24)))
        self.assertEqual(schedule.days, tuple(range(1, 32)))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.weekdays, tuple(range(7)))
        self.assertFalse(schedule.day_restricted)
        self.assertFalse(schedule.weekday_restricted)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self) -> None:
        schedule = parse_cron("30,5,5,10-12 */6 1-10/3 6/2 1-5")
        self.assertEqual(schedule.minutes, (5, 10, 11, 12, 30))
        self.assertEqual(schedule.hours, (0, 6, 12, 18))
        self.assertEqual(schedule.days, (1, 4, 7, 10))
        self.assertEqual(schedule.months, (6, 8, 10, 12))
        self.assertEqual(schedule.weekdays, (1, 2, 3, 4, 5))
        self.assertTrue(schedule.day_restricted)
        self.assertTrue(schedule.weekday_restricted)

    def test_boundary_values(self) -> None:
        schedule = parse_cron("0,59 0,23 1,31 1,12 0,6")
        self.assertEqual(schedule.minutes, (0, 59))
        self.assertEqual(schedule.hours, (0, 23))
        self.assertEqual(schedule.days, (1, 31))
        self.assertEqual(schedule.months, (1, 12))
        self.assertEqual(schedule.weekdays, (0, 6))

    def test_sunday_as_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").weekdays, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").weekdays, (0, 5, 6))

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan-Mar,dec MON,fri")
        self.assertEqual(schedule.months, (1, 2, 3, 12))
        self.assertEqual(schedule.weekdays, (1, 5))

    def test_surrounding_and_inner_whitespace(self) -> None:
        self.assertEqual(parse_cron("  0\t0  * *   *\n"), parse_cron("0 0 * * *"))

    def test_star_step_does_not_restrict_day(self) -> None:
        schedule = parse_cron("0 0 */2 * 1")
        self.assertFalse(schedule.day_restricted)
        self.assertTrue(schedule.weekday_restricted)

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(AttributeError):
            schedule.minutes = (1,)  # type: ignore[misc]

    def test_empty_expression(self) -> None:
        for expression in ("", "   ", "\t\n"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "empty"):
                    parse_cron(expression)

    def test_wrong_field_count(self) -> None:
        for expression in ("* * * *", "* * * * * *", "0"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "5 fields"):
                    parse_cron(expression)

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
                with self.assertRaisesRegex(ValueError, "outside"):
                    parse_cron(expression)

    def test_malformed_items(self) -> None:
        for expression in (
            "1,,2 * * * *",
            ", * * * *",
            "1- * * * *",
            "-1 * * * *",
            "1-2-3 * * * *",
            "*/ * * * *",
            "*-5 * * * *",
            "1/2/3 * * * *",
            "? * * * *",
        ):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "malformed"):
                    parse_cron(expression)

    def test_invalid_values(self) -> None:
        for expression in ("a * * * *", "* * * FOO *", "* * * * JAN", "* * * MON *", "١ * * * *"):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_cron(expression)

    def test_reversed_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "reversed"):
            parse_cron("10-5 * * * *")

    def test_zero_step(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 1"):
            parse_cron("*/0 * * * *")

    def test_impossible_date(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *", "0 0 30-31 2 *"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "never fire"):
                    parse_cron(expression)

    def test_impossible_date_rescued_by_weekday(self) -> None:
        schedule = parse_cron("0 0 30 2 MON")
        self.assertEqual(next_fire(schedule, utc(2024, 1, 1)), utc(2024, 2, 5))

    def test_non_string_expression(self) -> None:
        for value in (None, 5, b"* * * * *", ["*"] * 5):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_cron(value)  # type: ignore[arg-type]


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", utc(2024, 1, 1, 12, 0)), utc(2024, 1, 1, 12, 1))

    def test_seconds_are_truncated(self) -> None:
        after = utc(2024, 1, 1, 12, 0, 59, 999999)
        self.assertEqual(next_fire("* * * * *", after), utc(2024, 1, 1, 12, 1))

    def test_daily_rolls_to_next_day(self) -> None:
        self.assertEqual(next_fire("30 9 * * *", utc(2024, 3, 10, 9, 30)), utc(2024, 3, 11, 9, 30))
        self.assertEqual(next_fire("30 9 * * *", utc(2024, 3, 10, 9, 29)), utc(2024, 3, 10, 9, 30))

    def test_year_rollover(self) -> None:
        self.assertEqual(next_fire("0 0 1 1 *", utc(2024, 12, 31, 23, 59)), utc(2025, 1, 1))

    def test_month_end_rollover(self) -> None:
        self.assertEqual(next_fire("59 23 31 * *", utc(2024, 4, 1)), utc(2024, 5, 31, 23, 59))

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29))
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_weekday_only(self) -> None:
        # 2024-01-01 is a Monday.
        self.assertEqual(next_fire("0 8 * * SUN", utc(2024, 1, 1)), utc(2024, 1, 7, 8, 0))
        self.assertEqual(next_fire("0 8 * * 7", utc(2024, 1, 1)), utc(2024, 1, 7, 8, 0))

    def test_day_and_weekday_restricted_match_either(self) -> None:
        # The 15th or any Friday, starting Monday 2024-01-01.
        fires = next_fires("0 0 15 * FRI", utc(2024, 1, 1), 4)
        self.assertEqual(
            fires, [utc(2024, 1, 5), utc(2024, 1, 12), utc(2024, 1, 15), utc(2024, 1, 19)]
        )

    def test_star_step_day_and_weekday_match_both(self) -> None:
        # Odd days that are also Mondays.
        fires = next_fires("0 0 */2 * MON", utc(2024, 1, 1), 3)
        self.assertEqual(fires, [utc(2024, 1, 15), utc(2024, 1, 29), utc(2024, 2, 5)])

    def test_non_utc_input_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2024, 6, 1, 1, 30, tzinfo=plus_two)
        result = next_fire("0 * * * *", after)
        self.assertEqual(result, utc(2024, 6, 1, 0, 0))
        self.assertIs(result.tzinfo, UTC)

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/15 * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(next_fire(schedule, utc(2024, 1, 1, 0, 7)), utc(2024, 1, 1, 0, 15))

    def test_deterministic(self) -> None:
        after = utc(2024, 5, 17, 13, 42, 7)
        results = {next_fire("7,3 */5 * * 2-4", after) for _ in range(5)}
        self.assertEqual(len(results), 1)

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            next_fire("* * * * *", datetime(2024, 1, 1))

    def test_non_datetime_rejected(self) -> None:
        for value in (date(2024, 1, 1), "2024-01-01T00:00Z", 0, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    next_fire("* * * * *", value)  # type: ignore[arg-type]

    def test_invalid_expression_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("bad", utc(2024, 1, 1))

    def test_no_fire_before_max_datetime(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * * * *", datetime.max.replace(tzinfo=UTC))
        with self.assertRaisesRegex(ValueError, "supported date range"):
            next_fire("0 0 1 1 *", utc(9999, 6, 1))

    def test_latest_possible_fire(self) -> None:
        self.assertEqual(
            next_fire("59 23 31 12 *", utc(9999, 12, 31, 23, 58)), utc(9999, 12, 31, 23, 59)
        )


class TestNextFires(unittest.TestCase):
    def test_ascending_sequence(self) -> None:
        fires = next_fires("0 */8 * * *", utc(2024, 1, 1, 1), 4)
        self.assertEqual(
            fires, [utc(2024, 1, 1, 8), utc(2024, 1, 1, 16), utc(2024, 1, 2, 0), utc(2024, 1, 2, 8)]
        )
        self.assertEqual(fires, sorted(fires))

    def test_zero_count_is_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2024, 1, 1), 0), [])

    def test_negative_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "negative"):
            next_fires("* * * * *", utc(2024, 1, 1), -1)

    def test_non_integer_count(self) -> None:
        for value in (1.0, "2", True, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    next_fires("* * * * *", utc(2024, 1, 1), value)  # type: ignore[arg-type]

    def test_validates_expression_even_for_zero_count(self) -> None:
        with self.assertRaises(ValueError):
            next_fires("", utc(2024, 1, 1), 0)


if __name__ == "__main__":
    unittest.main()
