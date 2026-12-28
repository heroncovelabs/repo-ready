import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_069 import (
    MAX_COUNT,
    CronError,
    CronExpression,
    next_fire,
    next_fires,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_expand_full_ranges(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, tuple(range(60)))
        self.assertEqual(cron.hours, tuple(range(24)))
        self.assertEqual(cron.days_of_month, tuple(range(1, 32)))
        self.assertEqual(cron.months, tuple(range(1, 13)))
        self.assertEqual(cron.days_of_week, tuple(range(7)))
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self) -> None:
        cron = parse_cron("30,5,5,10-12 */6 1-10/3 6/2 1-5")
        self.assertEqual(cron.minutes, (5, 10, 11, 12, 30))
        self.assertEqual(cron.hours, (0, 6, 12, 18))
        self.assertEqual(cron.days_of_month, (1, 4, 7, 10))
        self.assertEqual(cron.months, (6, 8, 10, 12))
        self.assertEqual(cron.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(cron.dom_restricted)
        self.assertTrue(cron.dow_restricted)

    def test_names_are_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan-Mar,DEC sun,FRI-sat")
        self.assertEqual(cron.months, (1, 2, 3, 12))
        self.assertEqual(cron.days_of_week, (0, 5, 6))

    def test_sunday_seven_folds_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_boundary_values_accepted(self) -> None:
        cron = parse_cron("0,59 0,23 1,31 1,12 0,6")
        self.assertEqual(cron.minutes, (0, 59))
        self.assertEqual(cron.hours, (0, 23))
        self.assertEqual(cron.days_of_month, (1, 31))
        self.assertEqual(cron.months, (1, 12))
        self.assertEqual(cron.days_of_week, (0, 6))

    def test_extra_whitespace_is_tolerated(self) -> None:
        self.assertEqual(parse_cron("  0\t12  * *\n* "), parse_cron("0 12 * * *"))

    def test_star_step_is_not_restricted(self) -> None:
        cron = parse_cron("0 0 */2 * */2")
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_rejects_non_string(self) -> None:
        for value in (None, 5, b"* * * * *", ["*"] * 5):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_cron(value)  # type: ignore[arg-type]

    def test_rejects_malformed_expressions(self) -> None:
        cases = [
            "",
            "   ",
            "* * * *",
            "* * * * * *",
            "@daily",
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "-1 * * * *",
            "5-1 * * * *",
            "*/0 * * * *",
            "*/61 * * * *",
            "*/ * * * *",
            "1/x * * * *",
            "1,,2 * * * *",
            ", * * * *",
            "1-2-3 * * * *",
            "*-5 * * * *",
            "a * * * *",
            "jan * * * *",
            "* * * foo *",
            "* * * * MON-FOO",
            "* * L * *",
            "* * ? * *",
            "* * * * 1#2",
            "١ * * * *",
            "1.5 * * * *",
        ]
        for expression in cases:
            with self.subTest(expression=expression):
                with self.assertRaises(CronError):
                    parse_cron(expression)

    def test_cron_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CronError, ValueError))

    def test_expression_is_frozen(self) -> None:
        cron = parse_cron("* * * * *")
        with self.assertRaises(AttributeError):
            cron.minutes = (1,)  # type: ignore[misc]


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(
            next_fire("* * * * *", utc(2024, 1, 1, 0, 0)), utc(2024, 1, 1, 0, 1)
        )

    def test_seconds_are_truncated(self) -> None:
        after = datetime(2024, 1, 1, 0, 0, 59, 999999, tzinfo=UTC)
        self.assertEqual(next_fire("* * * * *", after), utc(2024, 1, 1, 0, 1))

    def test_daily_at_noon(self) -> None:
        self.assertEqual(
            next_fire("0 12 * * *", utc(2024, 3, 10, 12, 0)), utc(2024, 3, 11, 12, 0)
        )
        self.assertEqual(
            next_fire("0 12 * * *", utc(2024, 3, 10, 11, 59)), utc(2024, 3, 10, 12, 0)
        )

    def test_rolls_over_year_end(self) -> None:
        self.assertEqual(
            next_fire("0 0 1 1 *", utc(2024, 12, 31, 23, 59)), utc(2025, 1, 1, 0, 0)
        )

    def test_skips_months_without_day(self) -> None:
        self.assertEqual(
            next_fire("0 0 31 * *", utc(2024, 4, 1)), utc(2024, 5, 31, 0, 0)
        )

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29))

    def test_leap_day_across_non_leap_century(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_day_of_week(self) -> None:
        # 2024-01-01 is a Monday.
        self.assertEqual(next_fire("30 9 * * FRI", utc(2024, 1, 1)), utc(2024, 1, 5, 9, 30))
        self.assertEqual(next_fire("0 0 * * 7", utc(2024, 1, 1)), utc(2024, 1, 7))
        self.assertEqual(next_fire("0 0 * * 0", utc(2024, 1, 1)), utc(2024, 1, 7))

    def test_dom_and_dow_restricted_match_either(self) -> None:
        # Day 15 or any Monday; the next Monday after 2024-01-01 is the 8th.
        self.assertEqual(next_fire("0 0 15 * MON", utc(2024, 1, 1)), utc(2024, 1, 8))
        self.assertEqual(next_fire("0 0 15 * MON", utc(2024, 1, 9)), utc(2024, 1, 15))

    def test_dom_restricted_with_star_dow_requires_dom(self) -> None:
        self.assertEqual(next_fire("0 0 15 * *", utc(2024, 1, 1)), utc(2024, 1, 15))

    def test_star_step_dow_combines_with_dom_conjunctively(self) -> None:
        # dow "*/2" -> Sun, Tue, Thu, Sat; day 13 must also match.
        # 2024-01-13 is a Saturday.
        self.assertEqual(next_fire("0 0 13 * */2", utc(2024, 1, 1)), utc(2024, 1, 13))
        # 2024-02-13 is a Tuesday, 2024-03-13 a Wednesday (excluded).
        self.assertEqual(next_fire("0 0 13 * */2", utc(2024, 1, 14)), utc(2024, 2, 13))
        self.assertEqual(next_fire("0 0 13 * */2", utc(2024, 2, 14)), utc(2024, 4, 13))

    def test_non_utc_input_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2024, 1, 1, 1, 0, tzinfo=plus_two)  # 2023-12-31 23:00 UTC
        result = next_fire("0 0 * * *", after)
        self.assertEqual(result, utc(2024, 1, 1, 0, 0))
        self.assertIs(result.tzinfo, UTC)

    def test_accepts_parsed_expression(self) -> None:
        cron = parse_cron("15 * * * *")
        self.assertIsInstance(cron, CronExpression)
        self.assertEqual(next_fire(cron, utc(2024, 1, 1, 0, 20)), utc(2024, 1, 1, 1, 15))

    def test_result_matches_expression(self) -> None:
        cron = parse_cron("*/7 3-5 1,15 * *")
        result = next_fire(cron, utc(2024, 6, 2))
        self.assertTrue(cron.matches(result))
        self.assertEqual(result, utc(2024, 6, 15, 3, 0))

    def test_impossible_expression_raises(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *"):
            with self.subTest(expression=expression):
                with self.assertRaises(CronError):
                    next_fire(expression, utc(2024, 1, 1))

    def test_near_datetime_max_raises(self) -> None:
        with self.assertRaises(CronError):
            next_fire("0 0 1 1 *", utc(9999, 12, 31, 23, 59))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(CronError):
            next_fire("* * * * *", datetime(2024, 1, 1))

    def test_rejects_non_datetime(self) -> None:
        for value in (None, "2024-01-01", 1704067200):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    next_fire("* * * * *", value)  # type: ignore[arg-type]


class TestNextFires(unittest.TestCase):
    def test_sequence_is_ascending_and_deterministic(self) -> None:
        after = utc(2024, 1, 1, 0, 0)
        expected = [
            utc(2024, 1, 1, 0, 15),
            utc(2024, 1, 1, 0, 45),
            utc(2024, 1, 1, 1, 15),
            utc(2024, 1, 1, 1, 45),
        ]
        first = next_fires("45,15 * * * *", after, 4)
        self.assertEqual(first, expected)
        self.assertEqual(next_fires("45,15 * * * *", after, 4), first)

    def test_weekdays_across_weekend(self) -> None:
        # 2024-01-05 is a Friday.
        self.assertEqual(
            next_fires("0 9 * * MON-FRI", utc(2024, 1, 5, 9, 0), 2),
            [utc(2024, 1, 8, 9, 0), utc(2024, 1, 9, 9, 0)],
        )

    def test_zero_count_returns_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2024, 1, 1), 0), [])

    def test_rejects_invalid_count(self) -> None:
        for count in (-1, MAX_COUNT + 1):
            with self.subTest(count=count):
                with self.assertRaises(CronError):
                    next_fires("* * * * *", utc(2024, 1, 1), count)
        for count in (1.0, True, "3", None):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    next_fires("* * * * *", utc(2024, 1, 1), count)  # type: ignore[arg-type]

    def test_validates_expression_even_for_zero_count(self) -> None:
        with self.assertRaises(CronError):
            next_fires("bad", utc(2024, 1, 1), 0)

    def test_validates_after_even_for_zero_count(self) -> None:
        with self.assertRaises(CronError):
            next_fires("* * * * *", datetime(2024, 1, 1), 0)


if __name__ == "__main__":
    unittest.main()
