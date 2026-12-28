import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_179 import CronSpec, cron_next, cron_next_many, parse_cron

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_star_fields_cover_full_ranges(self) -> None:
        spec = parse_cron("* * * * *")
        self.assertEqual(spec.minutes, frozenset(range(60)))
        self.assertEqual(spec.hours, frozenset(range(24)))
        self.assertEqual(spec.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(spec.months, frozenset(range(1, 13)))
        self.assertEqual(spec.days_of_week, frozenset(range(7)))
        self.assertTrue(spec.day_of_month_star)
        self.assertTrue(spec.day_of_week_star)

    def test_returns_frozen_spec(self) -> None:
        spec = parse_cron("0 12 * * 1")
        self.assertIsInstance(spec, CronSpec)
        with self.assertRaises(FrozenInstanceError):
            spec.minutes = frozenset()  # type: ignore[misc]

    def test_lists_ranges_and_steps(self) -> None:
        spec = parse_cron("1-10/3,59 */12 1-31/15 */4 0-6/2")
        self.assertEqual(spec.minutes, frozenset({1, 4, 7, 10, 59}))
        self.assertEqual(spec.hours, frozenset({0, 12}))
        self.assertEqual(spec.days_of_month, frozenset({1, 16, 31}))
        self.assertEqual(spec.months, frozenset({1, 5, 9}))
        self.assertEqual(spec.days_of_week, frozenset({0, 2, 4, 6}))
        self.assertFalse(spec.day_of_month_star)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("5/20 * * * *").minutes, frozenset({5, 25, 45}))

    def test_day_of_week_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_names_are_case_insensitive(self) -> None:
        spec = parse_cron("0 9 * JAN-Mar MON,fri")
        self.assertEqual(spec.months, frozenset({1, 2, 3}))
        self.assertEqual(spec.days_of_week, frozenset({1, 5}))

    def test_whitespace_is_flexible(self) -> None:
        self.assertEqual(parse_cron("  0\t12  * *   1 ").hours, frozenset({12}))

    def test_star_flags_follow_field_text(self) -> None:
        self.assertTrue(parse_cron("0 0 */2 * *").day_of_month_star)
        self.assertFalse(parse_cron("0 0 1 * 1").day_of_week_star)
        self.assertTrue(parse_cron("0 0 1 * */2").day_of_week_star)

    def test_wrong_field_count(self) -> None:
        for bad in ("", "   ", "* * * *", "* * * * * *", "@daily", "0 0 * * * *"):
            with self.subTest(expression=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_non_string_expression(self) -> None:
        for bad in (None, 5, ["*", "*", "*", "*", "*"], b"* * * * *"):
            with self.subTest(expression=bad), self.assertRaises(ValueError):
                parse_cron(bad)  # type: ignore[arg-type]

    def test_out_of_range_values(self) -> None:
        for bad in (
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "0-60 * * * *",
            "* * * * 0-8",
        ):
            with self.subTest(expression=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_descending_range(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("5-1 * * * *")

    def test_bad_steps(self) -> None:
        for bad in ("*/0 * * * *", "*/-1 * * * *", "*/x * * * *", "*/ * * * *", "*/1.5 * * * *"):
            with self.subTest(expression=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_malformed_items(self) -> None:
        for bad in (
            "1,,2 * * * *",
            ",1 * * * *",
            "1, * * * *",
            "- * * * *",
            "1- * * * *",
            "-5 * * * *",
            "+5 * * * *",
            "x * * * *",
            "* * * jan-foo *",
            "* * * * funday",
            "\u00b2 * * * *",
            "1-2-3 * * * *",
        ):
            with self.subTest(expression=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_name_not_valid_for_field(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("* * * mon *")
        with self.assertRaises(ValueError):
            parse_cron("* * * * jan")


class TestCronNext(unittest.TestCase):
    def test_every_minute_moves_to_next_whole_minute(self) -> None:
        self.assertEqual(cron_next("* * * * *", utc(2026, 1, 1, 10, 0, 30)), utc(2026, 1, 1, 10, 1))

    def test_result_is_strictly_after_exact_fire_time(self) -> None:
        self.assertEqual(cron_next("0 12 * * *", utc(2026, 3, 4, 12, 0)), utc(2026, 3, 5, 12, 0))

    def test_sub_minute_before_fire_time(self) -> None:
        self.assertEqual(cron_next("0 12 * * *", utc(2026, 3, 4, 11, 59, 59, 999999)), utc(2026, 3, 4, 12, 0))

    def test_microseconds_are_dropped_from_result(self) -> None:
        result = cron_next("*/15 * * * *", utc(2026, 3, 4, 12, 7, 0, 1))
        self.assertEqual(result, utc(2026, 3, 4, 12, 15))
        self.assertEqual(result.microsecond, 0)
        self.assertIs(result.tzinfo, UTC)

    def test_step_minutes(self) -> None:
        self.assertEqual(cron_next("*/15 * * * *", utc(2026, 1, 1, 0, 46)), utc(2026, 1, 1, 1, 0))

    def test_daily_and_hour_rollover(self) -> None:
        self.assertEqual(cron_next("30 6 * * *", utc(2026, 1, 1, 6, 30)), utc(2026, 1, 2, 6, 30))
        self.assertEqual(cron_next("30 6 * * *", utc(2026, 1, 1, 7, 0)), utc(2026, 1, 2, 6, 30))

    def test_year_boundary(self) -> None:
        self.assertEqual(cron_next("0 0 1 1 *", utc(2026, 12, 31, 23, 59)), utc(2027, 1, 1, 0, 0))

    def test_month_rollover_from_last_day(self) -> None:
        self.assertEqual(cron_next("0 0 1 * *", utc(2026, 1, 31, 12, 0)), utc(2026, 2, 1, 0, 0))

    def test_leap_day(self) -> None:
        self.assertEqual(cron_next("0 0 29 2 *", utc(2027, 1, 1)), utc(2028, 2, 29, 0, 0))
        self.assertEqual(cron_next("0 0 29 2 *", utc(2028, 2, 29, 0, 0)), utc(2032, 2, 29, 0, 0))

    def test_impossible_expression_raises(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("0 0 30 2 *", utc(2026, 1, 1))
        with self.assertRaises(ValueError):
            cron_next("0 0 31 4 *", utc(2026, 1, 1))

    def test_day_fields_combine_with_or_when_both_restricted(self) -> None:
        # 2026-03-13 is a Friday and the 13th of the month.
        self.assertEqual(cron_next("0 0 13 * 5", utc(2026, 3, 1)), utc(2026, 3, 6, 0, 0))
        self.assertEqual(cron_next("0 0 13 * 5", utc(2026, 3, 6)), utc(2026, 3, 13, 0, 0))

    def test_day_fields_combine_with_and_when_one_is_star(self) -> None:
        self.assertEqual(cron_next("0 0 13 * *", utc(2026, 3, 1)), utc(2026, 3, 13, 0, 0))
        self.assertEqual(cron_next("0 0 * * 5", utc(2026, 3, 1)), utc(2026, 3, 6, 0, 0))
        self.assertEqual(cron_next("0 0 13 * */5", utc(2026, 3, 1)), utc(2026, 3, 13, 0, 0))

    def test_weekday_sunday_zero_and_seven(self) -> None:
        # 2026-03-01 is a Sunday; 2026-03-08 is the next one.
        self.assertEqual(cron_next("0 0 * * 0", utc(2026, 2, 28)), utc(2026, 3, 1, 0, 0))
        self.assertEqual(cron_next("0 0 * * 7", utc(2026, 2, 28)), utc(2026, 3, 1, 0, 0))
        self.assertEqual(cron_next("0 0 * * 0", utc(2026, 3, 1, 0, 0)), utc(2026, 3, 8, 0, 0))

    def test_names_match_numbers(self) -> None:
        after = utc(2026, 1, 1)
        self.assertEqual(cron_next("0 9 * JAN MON", after), cron_next("0 9 * 1 1", after))

    def test_timezone_is_converted_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2026, 1, 1, 10, 0, tzinfo=plus_two)  # 08:00 UTC
        result = cron_next("0 9 * * *", after)
        self.assertEqual(result, utc(2026, 1, 1, 9, 0))
        self.assertIs(result.tzinfo, UTC)

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("* * * * *", datetime(2026, 1, 1))

    def test_non_datetime_rejected(self) -> None:
        for bad in (None, "2026-01-01T00:00:00Z", 1767225600, datetime(2026, 1, 1).date()):
            with self.subTest(after=bad), self.assertRaises(ValueError):
                cron_next("* * * * *", bad)  # type: ignore[arg-type]

    def test_result_at_maximum_datetime_raises(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("* * * * *", datetime(9999, 12, 31, 23, 59, 30, tzinfo=UTC))

    def test_deterministic_repeat(self) -> None:
        after = utc(2026, 5, 17, 3, 3)
        self.assertEqual(cron_next("*/7 1-5 * * 1-5", after), cron_next("*/7 1-5 * * 1-5", after))


class TestCronNextMany(unittest.TestCase):
    def test_sequence_is_ordered_and_strictly_increasing(self) -> None:
        results = cron_next_many("0 */6 * * *", utc(2026, 1, 1, 0, 0), 4)
        self.assertEqual(
            results,
            [utc(2026, 1, 1, 6, 0), utc(2026, 1, 1, 12, 0), utc(2026, 1, 1, 18, 0), utc(2026, 1, 2, 0, 0)],
        )
        self.assertEqual(results, sorted(set(results)))

    def test_zero_count_returns_empty_list(self) -> None:
        self.assertEqual(cron_next_many("* * * * *", utc(2026, 1, 1), 0), [])

    def test_matches_repeated_cron_next(self) -> None:
        after = utc(2026, 2, 27, 23, 58)
        expected = []
        moment = after
        for _ in range(5):
            moment = cron_next("15 23 * * *", moment)
            expected.append(moment)
        self.assertEqual(cron_next_many("15 23 * * *", after, 5), expected)

    def test_invalid_count(self) -> None:
        for bad in (-1, True, False, 1.0, "3", None):
            with self.subTest(count=bad), self.assertRaises(ValueError):
                cron_next_many("* * * * *", utc(2026, 1, 1), bad)  # type: ignore[arg-type]

    def test_invalid_expression_and_after(self) -> None:
        with self.assertRaises(ValueError):
            cron_next_many("bogus", utc(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            cron_next_many("* * * * *", datetime(2026, 1, 1), 1)


if __name__ == "__main__":
    unittest.main()
