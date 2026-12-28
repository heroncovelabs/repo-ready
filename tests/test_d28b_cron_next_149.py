import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.d28b_cron_next_149 import (
    CronError,
    CronSchedule,
    next_fire,
    next_fires,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class ParseCronTests(unittest.TestCase):
    def test_wildcards_expand_to_full_ranges(self):
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, tuple(range(60)))
        self.assertEqual(cron.hours, tuple(range(24)))
        self.assertEqual(cron.days_of_month, tuple(range(1, 32)))
        self.assertEqual(cron.months, tuple(range(1, 13)))
        self.assertEqual(cron.days_of_week, tuple(range(7)))
        self.assertFalse(cron.day_of_month_restricted)
        self.assertFalse(cron.day_of_week_restricted)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self):
        cron = parse_cron("30,0,15,0 */6 1-10/3 2/5 *")
        self.assertEqual(cron.minutes, (0, 15, 30))
        self.assertEqual(cron.hours, (0, 6, 12, 18))
        self.assertEqual(cron.days_of_month, (1, 4, 7, 10))
        self.assertEqual(cron.months, (2, 7, 12))

    def test_names_are_case_insensitive(self):
        cron = parse_cron("0 0 * jan-Mar,DEC mon-FRI")
        self.assertEqual(cron.months, (1, 2, 3, 12))
        self.assertEqual(cron.days_of_week, (1, 2, 3, 4, 5))

    def test_weekday_seven_is_sunday(self):
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_boundary_values_accepted(self):
        cron = parse_cron("59 23 31 12 0")
        self.assertEqual(
            (cron.minutes, cron.hours, cron.days_of_month, cron.months, cron.days_of_week),
            ((59,), (23,), (31,), (12,), (0,)),
        )

    def test_whitespace_is_normalised_in_expression(self):
        self.assertEqual(parse_cron("  0\t12  *  * *\n").expression, "0 12 * * *")

    def test_restriction_flags(self):
        cron = parse_cron("0 0 1 * MON")
        self.assertTrue(cron.day_of_month_restricted)
        self.assertTrue(cron.day_of_week_restricted)
        self.assertFalse(parse_cron("0 0 */2 * *").day_of_month_restricted)

    def test_schedule_is_frozen(self):
        cron = parse_cron("* * * * *")
        with self.assertRaises(AttributeError):
            cron.minutes = (1,)  # type: ignore[misc]

    def test_empty_expression_rejected(self):
        for expression in ("", "   ", "\n\t"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "empty"):
                    parse_cron(expression)

    def test_non_string_rejected(self):
        for value in (None, 5, ["*"] * 5, b"* * * * *"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_cron(value)  # type: ignore[arg-type]

    def test_malformed_expressions_rejected(self):
        cases = [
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
            "1, * * * *",
            ",1 * * * *",
            "5-1 * * * *",
            "1-2-3 * * * *",
            "1- * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "*/x * * * *",
            "*/-1 * * * *",
            "1/2/3 * * * *",
            "*-5 * * * *",
            "** * * * *",
            "١ * * * *",
            "* * * JANUARY *",
            "* * * * SUNDAY",
            "* * * MON *",
        ]
        for expression in cases:
            with self.subTest(expression=expression):
                with self.assertRaises(CronError):
                    parse_cron(expression)

    def test_cron_error_is_value_error(self):
        self.assertTrue(issubclass(CronError, ValueError))


class MatchesTests(unittest.TestCase):
    def test_matches_minute(self):
        cron = parse_cron("30 9 * * *")
        self.assertTrue(cron.matches(utc(2024, 5, 1, 9, 30, 59)))
        self.assertFalse(cron.matches(utc(2024, 5, 1, 9, 31)))

    def test_matches_converts_to_utc(self):
        cron = parse_cron("30 9 * * *")
        plus_two = timezone(timedelta(hours=2))
        self.assertTrue(cron.matches(datetime(2024, 5, 1, 11, 30, tzinfo=plus_two)))

    def test_day_fields_and_semantics_when_one_is_wildcard(self):
        cron = parse_cron("0 0 */2 * MON")
        # 2024-01-01 is a Monday; Jan 3 is odd-day but a Wednesday.
        self.assertTrue(cron.matches_day(date(2024, 1, 1)))
        self.assertFalse(cron.matches_day(date(2024, 1, 3)))
        self.assertFalse(cron.matches_day(date(2024, 1, 8)))

    def test_day_fields_or_semantics_when_both_restricted(self):
        cron = parse_cron("0 0 13 * FRI")
        self.assertTrue(cron.matches_day(date(2024, 1, 13)))  # Saturday the 13th
        self.assertTrue(cron.matches_day(date(2024, 1, 5)))  # Friday
        self.assertFalse(cron.matches_day(date(2024, 1, 6)))

    def test_matches_rejects_naive(self):
        with self.assertRaises(ValueError):
            parse_cron("* * * * *").matches(datetime(2024, 1, 1))


class NextFireTests(unittest.TestCase):
    def test_every_minute_is_strictly_after(self):
        self.assertEqual(next_fire("* * * * *", utc(2024, 1, 1, 0, 0)), utc(2024, 1, 1, 0, 1))

    def test_seconds_truncated(self):
        self.assertEqual(
            next_fire("* * * * *", utc(2024, 1, 1, 0, 0, 59, 999999)), utc(2024, 1, 1, 0, 1)
        )

    def test_result_is_utc_with_zero_seconds(self):
        result = next_fire("*/15 * * * *", utc(2024, 1, 1, 0, 7, 30))
        self.assertEqual(result, utc(2024, 1, 1, 0, 15))
        self.assertIs(result.tzinfo, UTC)
        self.assertEqual((result.second, result.microsecond), (0, 0))

    def test_accepts_parsed_schedule(self):
        cron = parse_cron("0 12 * * *")
        self.assertIsInstance(cron, CronSchedule)
        self.assertEqual(next_fire(cron, utc(2024, 1, 1, 12, 0)), utc(2024, 1, 2, 12, 0))

    def test_daily_later_same_day(self):
        self.assertEqual(next_fire("0 12 * * *", utc(2024, 1, 1, 11, 59)), utc(2024, 1, 1, 12, 0))

    def test_rolls_over_hour_day_month_and_year(self):
        self.assertEqual(next_fire("0 * * * *", utc(2024, 1, 1, 23, 30)), utc(2024, 1, 2, 0, 0))
        self.assertEqual(next_fire("0 0 1 * *", utc(2024, 1, 31, 12, 0)), utc(2024, 2, 1, 0, 0))
        self.assertEqual(
            next_fire("59 23 31 12 *", utc(2024, 12, 31, 23, 59)), utc(2025, 12, 31, 23, 59)
        )

    def test_hour_earlier_than_start_skipped_to_next_day(self):
        self.assertEqual(next_fire("45 10 * * *", utc(2024, 1, 1, 11, 0)), utc(2024, 1, 2, 10, 45))

    def test_later_hour_uses_smallest_minute(self):
        self.assertEqual(next_fire("5,50 10,11 * * *", utc(2024, 1, 1, 10, 55)), utc(2024, 1, 1, 11, 5))

    def test_weekday(self):
        # 2024-01-01 is a Monday.
        self.assertEqual(next_fire("0 9 * * FRI", utc(2024, 1, 1)), utc(2024, 1, 5, 9, 0))
        self.assertEqual(next_fire("0 9 * * 0", utc(2024, 1, 1)), utc(2024, 1, 7, 9, 0))
        self.assertEqual(next_fire("0 9 * * 7", utc(2024, 1, 1)), utc(2024, 1, 7, 9, 0))

    def test_or_semantics(self):
        self.assertEqual(next_fire("0 0 13 * FRI", utc(2024, 1, 6)), utc(2024, 1, 12, 0, 0))
        self.assertEqual(next_fire("0 0 13 * FRI", utc(2024, 1, 12, 0, 0)), utc(2024, 1, 13, 0, 0))

    def test_skips_short_months(self):
        self.assertEqual(next_fire("0 0 31 * *", utc(2024, 4, 1)), utc(2024, 5, 31, 0, 0))

    def test_leap_day(self):
        self.assertEqual(next_fire("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29, 0, 0))

    def test_leap_day_across_skipped_century(self):
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29, 0, 0))

    def test_converts_aware_input_to_utc(self):
        minus_five = timezone(timedelta(hours=-5))
        after = datetime(2024, 1, 1, 20, 0, tzinfo=minus_five)  # 2024-01-02 01:00 UTC
        self.assertEqual(next_fire("0 0 * * *", after), utc(2024, 1, 3, 0, 0))

    def test_unsatisfiable_schedule_raises(self):
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "no fire time"):
                    next_fire(expression, utc(2024, 1, 1))

    def test_near_datetime_max_raises(self):
        with self.assertRaises(CronError):
            next_fire("0 0 1 1 *", datetime.max.replace(tzinfo=UTC) - timedelta(days=2))
        with self.assertRaises(CronError):
            next_fire("* * * * *", datetime.max.replace(tzinfo=UTC))

    def test_naive_datetime_rejected(self):
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            next_fire("* * * * *", datetime(2024, 1, 1))

    def test_non_datetime_rejected(self):
        for value in (date(2024, 1, 1), "2024-01-01T00:00:00Z", 0, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    next_fire("* * * * *", value)  # type: ignore[arg-type]

    def test_invalid_expression_propagates(self):
        with self.assertRaises(CronError):
            next_fire("bad", utc(2024, 1, 1))

    def test_deterministic(self):
        after = utc(2024, 6, 15, 8, 30)
        results = [next_fire("*/7 3-5 * * MON-FRI", after) for _ in range(5)]
        self.assertEqual(results, [utc(2024, 6, 17, 3, 0)] * 5)


class NextFiresTests(unittest.TestCase):
    def test_sequence_ascending(self):
        self.assertEqual(
            next_fires("0 */8 * * *", utc(2024, 1, 1, 0, 0), 4),
            (utc(2024, 1, 1, 8), utc(2024, 1, 1, 16), utc(2024, 1, 2, 0), utc(2024, 1, 2, 8)),
        )

    def test_sequence_is_strictly_increasing(self):
        fires = next_fires("*/13 * * * 1,3,5", utc(2024, 2, 28, 23, 0), 50)
        self.assertEqual(len(fires), 50)
        self.assertTrue(all(a < b for a, b in zip(fires, fires[1:])))

    def test_zero_count_returns_empty(self):
        self.assertEqual(next_fires("* * * * *", utc(2024, 1, 1), 0), ())

    def test_invalid_count(self):
        with self.assertRaises(ValueError):
            next_fires("* * * * *", utc(2024, 1, 1), -1)
        for count in (1.0, "3", True, None):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    next_fires("* * * * *", utc(2024, 1, 1), count)  # type: ignore[arg-type]

    def test_validates_inputs_even_for_zero_count(self):
        with self.assertRaises(CronError):
            next_fires("", utc(2024, 1, 1), 0)
        with self.assertRaises(ValueError):
            next_fires("* * * * *", datetime(2024, 1, 1), 0)


if __name__ == "__main__":
    unittest.main()
