import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_189 import (
    CronExpression,
    CronParseError,
    cron_next,
    cron_next_many,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_returns_frozen_expression(self) -> None:
        spec = parse_cron("0 12 * * *")
        self.assertIsInstance(spec, CronExpression)
        self.assertEqual(spec.minutes, frozenset({0}))
        self.assertEqual(spec.hours, frozenset({12}))
        self.assertEqual(len(spec.days_of_month), 31)
        with self.assertRaises(FrozenInstanceError):
            spec.minutes = frozenset()  # type: ignore[misc]

    def test_star_steps_and_ranges(self) -> None:
        spec = parse_cron("*/15 0-6/2 1,15 */3 1-5")
        self.assertEqual(spec.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(spec.hours, frozenset({0, 2, 4, 6}))
        self.assertEqual(spec.days_of_month, frozenset({1, 15}))
        self.assertEqual(spec.months, frozenset({1, 4, 7, 10}))
        self.assertEqual(spec.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_value_step_runs_to_field_end(self) -> None:
        spec = parse_cron("5/20 * * * *")
        self.assertEqual(spec.minutes, frozenset({5, 25, 45}))

    def test_names_are_case_insensitive(self) -> None:
        spec = parse_cron("0 0 * JAN-Mar MON,fri")
        self.assertEqual(spec.months, frozenset({1, 2, 3}))
        self.assertEqual(spec.days_of_week, frozenset({1, 5}))

    def test_dow_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_restriction_flags(self) -> None:
        spec = parse_cron("0 0 * * 1")
        self.assertFalse(spec.dom_restricted)
        self.assertTrue(spec.dow_restricted)
        spec = parse_cron("0 0 */2 * *")
        self.assertFalse(spec.dom_restricted)
        spec = parse_cron("0 0 3 * *")
        self.assertTrue(spec.dom_restricted)

    def test_rejects_non_string(self) -> None:
        for value in (None, b"0 0 * * *", 0, ["0", "0", "*", "*", "*"]):
            with self.subTest(value=value):
                with self.assertRaises(CronParseError):
                    parse_cron(value)

    def test_rejects_wrong_field_count(self) -> None:
        for value in ("", "   ", "* * * *", "* * * * * *", "0 0 * * * *"):
            with self.subTest(value=value):
                with self.assertRaises(CronParseError):
                    parse_cron(value)

    def test_rejects_out_of_range(self) -> None:
        bad = (
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
        )
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(CronParseError):
                    parse_cron(value)

    def test_rejects_bad_steps(self) -> None:
        for value in ("*/0 * * * *", "*/-1 * * * *", "*/x * * * *", "*/ * * * *"):
            with self.subTest(value=value):
                with self.assertRaises(CronParseError):
                    parse_cron(value)

    def test_rejects_bad_ranges_and_lists(self) -> None:
        bad = (
            "5-1 * * * *",
            "1-2-3 * * * *",
            "1- * * * *",
            "-5 * * * *",
            "1,,2 * * * *",
            "1, * * * *",
            ",1 * * * *",
            "/5 * * * *",
        )
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(CronParseError):
                    parse_cron(value)

    def test_rejects_unknown_names_and_signs(self) -> None:
        bad = (
            "+5 * * * *",
            "x * * * *",
            "0 0 * foo *",
            "0 0 * * funday",
            "0 0 * jan-foo *",
            "0 0 * * sun-fri-sat",
        )
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(CronParseError):
                    parse_cron(value)

    def test_rejects_non_ascii_digits(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron("\u0661 * * * *")

    def test_names_not_allowed_in_minute_or_hour(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron("mon * * * *")
        with self.assertRaises(CronParseError):
            parse_cron("0 jan * * *")

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CronParseError, ValueError))


class TestCronNext(unittest.TestCase):
    def test_next_minute_strictly_after(self) -> None:
        self.assertEqual(cron_next("* * * * *", utc(2024, 1, 1, 0, 0)), utc(2024, 1, 1, 0, 1))

    def test_seconds_are_dropped_and_result_is_utc(self) -> None:
        after = datetime(2024, 1, 1, 0, 0, 30, 500, tzinfo=UTC)
        result = cron_next("* * * * *", after)
        self.assertEqual(result, utc(2024, 1, 1, 0, 1))
        self.assertEqual(result.utcoffset(), timedelta(0))

    def test_exact_match_is_not_returned(self) -> None:
        self.assertEqual(cron_next("30 12 * * *", utc(2024, 3, 5, 12, 30)), utc(2024, 3, 6, 12, 30))

    def test_before_match_same_day(self) -> None:
        self.assertEqual(cron_next("30 12 * * *", utc(2024, 3, 5, 12, 29, 59)), utc(2024, 3, 5, 12, 30))

    def test_hour_rollover(self) -> None:
        self.assertEqual(cron_next("15 * * * *", utc(2024, 3, 5, 12, 16)), utc(2024, 3, 5, 13, 15))

    def test_day_rollover(self) -> None:
        self.assertEqual(cron_next("0 6 * * *", utc(2024, 3, 5, 23, 0)), utc(2024, 3, 6, 6, 0))

    def test_month_and_year_rollover(self) -> None:
        self.assertEqual(cron_next("0 0 1 1 *", utc(2024, 1, 1, 0, 0)), utc(2025, 1, 1, 0, 0))
        self.assertEqual(cron_next("0 0 1 * *", utc(2024, 12, 15, 0, 0)), utc(2025, 1, 1, 0, 0))

    def test_leap_day(self) -> None:
        self.assertEqual(cron_next("0 0 29 2 *", utc(2023, 1, 1)), utc(2024, 2, 29))
        self.assertEqual(cron_next("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_day_of_week_only(self) -> None:
        # 2024-03-05 is a Tuesday; the next Monday is 2024-03-11.
        self.assertEqual(cron_next("0 9 * * 1", utc(2024, 3, 5, 0, 0)), utc(2024, 3, 11, 9, 0))

    def test_sunday_as_zero_and_seven(self) -> None:
        after = utc(2024, 3, 5, 0, 0)
        self.assertEqual(cron_next("0 0 * * 0", after), utc(2024, 3, 10))
        self.assertEqual(cron_next("0 0 * * 7", after), utc(2024, 3, 10))

    def test_dom_and_dow_both_restricted_use_or(self) -> None:
        # 13th OR Friday. After 2024-03-05, Friday 2024-03-08 comes before the 13th.
        self.assertEqual(cron_next("0 0 13 * 5", utc(2024, 3, 5)), utc(2024, 3, 8))
        # After 2024-03-09, the 13th (Wednesday) comes before the next Friday.
        self.assertEqual(cron_next("0 0 13 * 5", utc(2024, 3, 9)), utc(2024, 3, 13))

    def test_dom_star_uses_and_with_dow(self) -> None:
        # "*" in day-of-month means only Fridays count.
        self.assertEqual(cron_next("0 0 * * 5", utc(2024, 3, 9)), utc(2024, 3, 15))

    def test_dow_star_uses_dom_only(self) -> None:
        self.assertEqual(cron_next("0 0 20 * *", utc(2024, 3, 9)), utc(2024, 3, 20))

    def test_step_fields(self) -> None:
        self.assertEqual(cron_next("*/20 * * * *", utc(2024, 1, 1, 0, 25)), utc(2024, 1, 1, 0, 40))

    def test_list_and_range_fields(self) -> None:
        self.assertEqual(cron_next("5,10-12 8 * * *", utc(2024, 1, 1, 8, 11)), utc(2024, 1, 1, 8, 12))

    def test_end_of_datetime_range_raises(self) -> None:
        with self.assertRaises(CronParseError):
            cron_next("0 0 1 1 *", datetime(9999, 6, 1, tzinfo=UTC))

    def test_never_firing_schedule_raises(self) -> None:
        with self.assertRaises(CronParseError):
            cron_next("0 0 31 2 *", utc(2024, 1, 1))

    def test_non_utc_aware_input_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2024, 3, 5, 14, 0, tzinfo=plus_two)  # 12:00 UTC
        self.assertEqual(cron_next("0 13 * * *", after), utc(2024, 3, 5, 13, 0))

    def test_accepts_parsed_expression(self) -> None:
        spec = parse_cron("0 0 * * *")
        self.assertEqual(cron_next(spec, utc(2024, 1, 1)), utc(2024, 1, 2))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("* * * * *", datetime(2024, 1, 1))

    def test_rejects_non_datetime(self) -> None:
        for value in ("2024-01-01", 0, None, 1704067200.0):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    cron_next("* * * * *", value)

    def test_rejects_bad_expression(self) -> None:
        with self.assertRaises(CronParseError):
            cron_next("not cron", utc(2024, 1, 1))
        with self.assertRaises(CronParseError):
            cron_next(None, utc(2024, 1, 1))


class TestCronNextMany(unittest.TestCase):
    def test_ascending_sequence(self) -> None:
        result = cron_next_many("0 */6 * * *", utc(2024, 1, 1, 0, 0), 4)
        self.assertEqual(
            result,
            (utc(2024, 1, 1, 6), utc(2024, 1, 1, 12), utc(2024, 1, 1, 18), utc(2024, 1, 2, 0)),
        )
        self.assertEqual(list(result), sorted(result))

    def test_single_item_matches_cron_next(self) -> None:
        after = utc(2024, 5, 5, 5, 5)
        self.assertEqual(cron_next_many("*/7 * * * *", after, 1), (cron_next("*/7 * * * *", after),))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(cron_next_many("* * * * *", utc(2024, 1, 1), 2), tuple)

    def test_rejects_bool_and_non_int_count(self) -> None:
        for value in (True, False, 1.0, "3", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    cron_next_many("* * * * *", utc(2024, 1, 1), value)

    def test_rejects_count_out_of_range(self) -> None:
        for value in (0, -1, 10001):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    cron_next_many("* * * * *", utc(2024, 1, 1), value)

    def test_validates_after_and_expression(self) -> None:
        with self.assertRaises(ValueError):
            cron_next_many("* * * * *", datetime(2024, 1, 1), 1)
        with self.assertRaises(CronParseError):
            cron_next_many("bad", utc(2024, 1, 1), 1)


if __name__ == "__main__":
    unittest.main()
