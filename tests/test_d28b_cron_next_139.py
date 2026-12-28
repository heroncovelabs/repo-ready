import dataclasses
import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.d28b_cron_next_139 import (
    MAX_COUNT,
    MAX_EXPRESSION_LENGTH,
    CronError,
    CronSpec,
    cron_next,
    parse_cron,
)

UTC = timezone.utc
EAST = timezone(timedelta(hours=5, minutes=30))


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_star_fields_cover_full_ranges(self) -> None:
        spec = parse_cron("* * * * *")
        self.assertEqual(spec.minutes, tuple(range(60)))
        self.assertEqual(spec.hours, tuple(range(24)))
        self.assertEqual(spec.days_of_month, tuple(range(1, 32)))
        self.assertEqual(spec.months, tuple(range(1, 13)))
        self.assertEqual(spec.days_of_week, tuple(range(7)))
        self.assertFalse(spec.dom_restricted)
        self.assertFalse(spec.dow_restricted)

    def test_returns_frozen_cron_spec(self) -> None:
        spec = parse_cron("0 12 * * 1")
        self.assertIsInstance(spec, CronSpec)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.minutes = (1,)  # type: ignore[misc]

    def test_list_range_and_step(self) -> None:
        spec = parse_cron("1,5,10-12 */8 1-31/10 1-12/5 0")
        self.assertEqual(spec.minutes, (1, 5, 10, 11, 12))
        self.assertEqual(spec.hours, (0, 8, 16))
        self.assertEqual(spec.days_of_month, (1, 11, 21, 31))
        self.assertEqual(spec.months, (1, 6, 11))

    def test_single_value_with_step_runs_to_field_maximum(self) -> None:
        spec = parse_cron("5/20 3/10 * * *")
        self.assertEqual(spec.minutes, (5, 25, 45))
        self.assertEqual(spec.hours, (3, 13, 23))

    def test_names_are_case_insensitive(self) -> None:
        spec = parse_cron("0 0 * JAN-mar,Dec MON-fri")
        self.assertEqual(spec.months, (1, 2, 3, 12))
        self.assertEqual(spec.days_of_week, (1, 2, 3, 4, 5))

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 0,7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * SUN").days_of_week, (0,))

    def test_restriction_flags_follow_leading_star(self) -> None:
        self.assertTrue(parse_cron("0 0 1 * *").dom_restricted)
        self.assertFalse(parse_cron("0 0 */2 * *").dom_restricted)
        self.assertTrue(parse_cron("0 0 * * 1").dow_restricted)
        self.assertFalse(parse_cron("0 0 * * */2").dow_restricted)

    def test_surrounding_and_repeated_whitespace_is_allowed(self) -> None:
        self.assertEqual(parse_cron("  0\t 12  * * 1 ").minutes, (0,))

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"* * * * *", ["* * * * *"], 5):
            with self.subTest(bad=bad):
                with self.assertRaises(CronError):
                    parse_cron(bad)  # type: ignore[arg-type]

    def test_rejects_wrong_field_count(self) -> None:
        for bad in ("", "* * * *", "* * * * * *", "@daily"):
            with self.subTest(bad=bad):
                with self.assertRaises(CronError):
                    parse_cron(bad)

    def test_rejects_over_long_expression(self) -> None:
        with self.assertRaises(CronError):
            parse_cron("1," * (MAX_EXPRESSION_LENGTH // 2) + "1 * * * *")

    def test_rejects_out_of_range_values(self) -> None:
        bad = [
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "0-60 * * * *",
        ]
        for expr in bad:
            with self.subTest(expr=expr):
                with self.assertRaises(CronError):
                    parse_cron(expr)

    def test_rejects_malformed_fields(self) -> None:
        bad = [
            "x * * * *",
            "-1 * * * *",
            "+1 * * * *",
            "1.5 * * * *",
            "1- * * * *",
            "-5 * * * *",
            "1-2-3 * * * *",
            "5-1 * * * *",
            "*/0 * * * *",
            "*/x * * * *",
            "1,,2 * * * *",
            ", * * * *",
            "1, * * * *",
            "jan * * * *",
            "* * * jxx *",
            "* * * * monday",
            "* * * * mo",
            "*5 * * * *",
        ]
        for expr in bad:
            with self.subTest(expr=expr):
                with self.assertRaises(CronError):
                    parse_cron(expr)

    def test_names_rejected_where_not_defined(self) -> None:
        with self.assertRaises(CronError):
            parse_cron("mon * * * *")


class TestCronNextBasics(unittest.TestCase):
    def test_every_minute_is_next_minute(self) -> None:
        self.assertEqual(
            cron_next("* * * * *", utc(2024, 1, 1, 10, 0)), (utc(2024, 1, 1, 10, 1),)
        )

    def test_strictly_after_when_on_a_matching_minute(self) -> None:
        self.assertEqual(
            cron_next("0 12 * * *", utc(2024, 3, 1, 12, 0)),
            (utc(2024, 3, 2, 12, 0),),
        )

    def test_seconds_and_microseconds_are_ignored(self) -> None:
        start = datetime(2024, 3, 1, 11, 59, 59, 999999, tzinfo=UTC)
        self.assertEqual(cron_next("0 12 * * *", start), (utc(2024, 3, 1, 12, 0),))
        start = datetime(2024, 3, 1, 12, 0, 30, tzinfo=UTC)
        self.assertEqual(cron_next("0 12 * * *", start), (utc(2024, 3, 2, 12, 0),))

    def test_daily_and_hourly(self) -> None:
        self.assertEqual(
            cron_next("30 6 * * *", utc(2024, 5, 5, 0, 0)), (utc(2024, 5, 5, 6, 30),)
        )
        self.assertEqual(
            cron_next("0 */6 * * *", utc(2024, 5, 5, 7, 0), count=3),
            (utc(2024, 5, 5, 12, 0), utc(2024, 5, 5, 18, 0), utc(2024, 5, 6, 0, 0)),
        )

    def test_count_returns_ascending_unique_times(self) -> None:
        result = cron_next("*/15 * * * *", utc(2024, 1, 1, 0, 0), count=5)
        self.assertEqual(
            result,
            (
                utc(2024, 1, 1, 0, 15),
                utc(2024, 1, 1, 0, 30),
                utc(2024, 1, 1, 0, 45),
                utc(2024, 1, 1, 1, 0),
                utc(2024, 1, 1, 1, 15),
            ),
        )
        self.assertEqual(list(result), sorted(set(result)))

    def test_default_count_is_one(self) -> None:
        self.assertEqual(len(cron_next("* * * * *", utc(2024, 1, 1))), 1)

    def test_multiple_hours_and_minutes_in_one_day(self) -> None:
        self.assertEqual(
            cron_next("15,45 8,20 * * *", utc(2024, 1, 1, 0, 0), count=4),
            (
                utc(2024, 1, 1, 8, 15),
                utc(2024, 1, 1, 8, 45),
                utc(2024, 1, 1, 20, 15),
                utc(2024, 1, 1, 20, 45),
            ),
        )

    def test_is_deterministic(self) -> None:
        start = utc(2023, 7, 4, 3, 3)
        self.assertEqual(
            cron_next("7 */5 * 2-9 1-5", start, count=20),
            cron_next("7 */5 * 2-9 1-5", start, count=20),
        )


class TestCronNextCalendar(unittest.TestCase):
    def test_month_end_rolls_over(self) -> None:
        self.assertEqual(
            cron_next("0 0 1 * *", utc(2024, 1, 31, 23, 59)), (utc(2024, 2, 1, 0, 0),)
        )

    def test_leap_day_next_occurrence(self) -> None:
        self.assertEqual(
            cron_next("0 0 29 2 *", utc(2024, 3, 1)), (utc(2028, 2, 29, 0, 0),)
        )

    def test_century_non_leap_skipped(self) -> None:
        self.assertEqual(
            cron_next("0 0 29 2 *", utc(2096, 3, 1)), (utc(2104, 2, 29, 0, 0),)
        )

    def test_impossible_date_raises(self) -> None:
        with self.assertRaises(CronError):
            cron_next("0 0 31 2 *", utc(2024, 1, 1))

    def test_dom_and_dow_both_restricted_match_either(self) -> None:
        # 2024-01-01 is a Monday; the 1st OR a Friday.
        result = cron_next("0 9 1 * 5", utc(2024, 1, 1, 10, 0), count=3)
        self.assertEqual(
            result,
            (utc(2024, 1, 5, 9, 0), utc(2024, 1, 12, 9, 0), utc(2024, 1, 19, 9, 0)),
        )

    def test_dom_star_step_with_dow_is_not_or(self) -> None:
        # "*/2" counts as a star, so only the weekday restriction applies.
        result = cron_next("0 9 */2 * 1", utc(2024, 1, 1, 10, 0), count=2)
        self.assertEqual(result, (utc(2024, 1, 8, 9, 0), utc(2024, 1, 15, 9, 0)))

    def test_only_dow_restricted(self) -> None:
        # 2024-01-07 is a Sunday.
        self.assertEqual(
            cron_next("0 0 * * 0", utc(2024, 1, 1)), (utc(2024, 1, 7, 0, 0),)
        )
        self.assertEqual(
            cron_next("0 0 * * 7", utc(2024, 1, 1)), (utc(2024, 1, 7, 0, 0),)
        )

    def test_only_dom_restricted_ignores_weekday(self) -> None:
        self.assertEqual(
            cron_next("0 0 15 * *", utc(2024, 1, 1)), (utc(2024, 1, 15, 0, 0),)
        )

    def test_month_restriction(self) -> None:
        self.assertEqual(
            cron_next("0 0 1 jul *", utc(2024, 1, 1)), (utc(2024, 7, 1, 0, 0),)
        )

    def test_year_boundary(self) -> None:
        self.assertEqual(
            cron_next("0 0 1 1 *", utc(2024, 12, 31, 23, 59)), (utc(2025, 1, 1, 0, 0),)
        )


class TestCronNextTimezones(unittest.TestCase):
    def test_aware_non_utc_input_is_evaluated_in_utc(self) -> None:
        # 2024-01-01 09:30 at +05:30 is 04:00 UTC.
        start = datetime(2024, 1, 1, 9, 30, tzinfo=EAST)
        self.assertEqual(cron_next("0 5 * * *", start), (utc(2024, 1, 1, 5, 0),))

    def test_results_are_utc(self) -> None:
        result = cron_next("0 0 * * *", datetime(2024, 1, 1, tzinfo=EAST))
        self.assertEqual(result[0].utcoffset(), timedelta(0))

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(CronError):
            cron_next("* * * * *", datetime(2024, 1, 1))

    def test_non_datetime_rejected(self) -> None:
        for bad in (None, "2024-01-01", date(2024, 1, 1), 0, 1.5):
            with self.subTest(bad=bad):
                with self.assertRaises(CronError):
                    cron_next("* * * * *", bad)  # type: ignore[arg-type]


class TestCronNextArguments(unittest.TestCase):
    def test_count_bounds(self) -> None:
        start = utc(2024, 1, 1)
        self.assertEqual(len(cron_next("* * * * *", start, count=MAX_COUNT)), MAX_COUNT)
        for bad in (0, -1, MAX_COUNT + 1):
            with self.subTest(count=bad):
                with self.assertRaises(CronError):
                    cron_next("* * * * *", start, count=bad)

    def test_count_must_be_int_not_bool_or_float(self) -> None:
        start = utc(2024, 1, 1)
        for bad in (True, False, 1.0, "1", None, [1]):
            with self.subTest(count=bad):
                with self.assertRaises(CronError):
                    cron_next("* * * * *", start, count=bad)  # type: ignore[arg-type]

    def test_huge_integer_count_is_rejected_cleanly(self) -> None:
        with self.assertRaises(CronError):
            cron_next("* * * * *", utc(2024, 1, 1), count=10**30)

    def test_invalid_expression_raises_cron_error(self) -> None:
        with self.assertRaises(CronError):
            cron_next("not cron", utc(2024, 1, 1))

    def test_too_few_results_in_horizon_raises(self) -> None:
        # Only one fire time per 4 years, so 10 requested cannot exist within ~9 years.
        with self.assertRaises(CronError):
            cron_next("0 0 29 2 *", utc(2024, 3, 1), count=10)

    def test_end_of_representable_range_raises_cron_error(self) -> None:
        with self.assertRaises(CronError):
            cron_next("* * * * *", datetime(9999, 12, 31, 23, 59, 30, tzinfo=UTC))

    def test_last_representable_minute_is_still_returned(self) -> None:
        self.assertEqual(
            cron_next("* * * * *", datetime(9999, 12, 31, 23, 58, tzinfo=UTC)),
            (utc(9999, 12, 31, 23, 59),),
        )

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(CronError, ValueError))


if __name__ == "__main__":
    unittest.main()
