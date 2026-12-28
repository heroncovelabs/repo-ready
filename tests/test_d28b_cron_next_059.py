import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_059 import (
    CronExpressionError,
    CronSpec,
    next_fire,
    next_fires,
    parse_cron,
)

UTC = timezone.utc


def dt(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_star_fields_cover_full_ranges(self) -> None:
        spec = parse_cron("* * * * *")
        self.assertEqual(spec.minutes, tuple(range(60)))
        self.assertEqual(spec.hours, tuple(range(24)))
        self.assertEqual(spec.days_of_month, tuple(range(1, 32)))
        self.assertEqual(spec.months, tuple(range(1, 13)))
        self.assertEqual(spec.days_of_week, tuple(range(7)))
        self.assertTrue(spec.dom_star)
        self.assertTrue(spec.dow_star)

    def test_list_range_and_step(self) -> None:
        spec = parse_cron("0,15,30-32/2 1-3/1 */10 */4 1-5")
        self.assertEqual(spec.minutes, (0, 15, 30, 32))
        self.assertEqual(spec.hours, (1, 2, 3))
        self.assertEqual(spec.days_of_month, (1, 11, 21, 31))
        self.assertEqual(spec.months, (1, 5, 9))
        self.assertEqual(spec.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(spec.dom_star)  # "*/10" begins with "*"
        self.assertFalse(spec.dow_star)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("5/20 * * * *").minutes, (5, 25, 45))

    def test_names_are_case_insensitive(self) -> None:
        spec = parse_cron("0 9 * jan-MAR mon-Fri")
        self.assertEqual(spec.months, (1, 2, 3))
        self.assertEqual(spec.days_of_week, (1, 2, 3, 4, 5))

    def test_sunday_is_zero_or_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * SUN,7,0").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_source_is_stripped_and_spec_is_frozen(self) -> None:
        spec = parse_cron("  0 0 * * *  ")
        self.assertEqual(spec.source, "0 0 * * *")
        with self.assertRaises(FrozenInstanceError):
            spec.minutes = ()  # type: ignore[misc]

    def test_is_cron_spec_instance(self) -> None:
        self.assertIsInstance(parse_cron("1 2 3 4 5"), CronSpec)

    def test_tabs_and_multiple_spaces_are_separators(self) -> None:
        self.assertEqual(parse_cron("0\t0  *   *  *").hours, (0,))


class TestParseCronErrors(unittest.TestCase):
    def test_non_string_is_type_error(self) -> None:
        for bad in (None, 5, ["0", "0", "*", "*", "*"], b"0 0 * * *"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_cron(bad)  # type: ignore[arg-type]

    def test_empty_and_wrong_field_count(self) -> None:
        for bad in ("", "   ", "* * * *", "* * * * * *", "@daily", "0 0 * * * *"):
            with self.subTest(bad=bad), self.assertRaises(CronExpressionError):
                parse_cron(bad)

    def test_out_of_range_values(self) -> None:
        for bad in (
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
        ):
            with self.subTest(bad=bad), self.assertRaises(CronExpressionError):
                parse_cron(bad)

    def test_malformed_items(self) -> None:
        for bad in (
            "1,,2 * * * *",
            "1, * * * *",
            "x * * * *",
            "-1 * * * *",
            "1- * * * *",
            "1-2-3 * * * *",
            "1/2/3 * * * *",
            "*/0 * * * *",
            "*/x * * * *",
            "*/61 * * * *",
            "5-3 * * * *",
            "1000 * * * *",
            "* * * FOO *",
            "* * * * MONDAY",
            "* * * * 1.5",
        ):
            with self.subTest(bad=bad), self.assertRaises(CronExpressionError):
                parse_cron(bad)

    def test_non_ascii_digits_are_rejected(self) -> None:
        with self.assertRaises(CronExpressionError):
            parse_cron("\u0663 * * * *")

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("bad")


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", dt(2024, 1, 1, 10, 0)), dt(2024, 1, 1, 10, 1))

    def test_seconds_are_ignored_and_result_is_whole_minute(self) -> None:
        after = datetime(2024, 1, 1, 10, 0, 45, 999, tzinfo=UTC)
        self.assertEqual(next_fire("* * * * *", after), dt(2024, 1, 1, 10, 1))

    def test_daily_rolls_to_next_day_when_passed(self) -> None:
        self.assertEqual(next_fire("30 2 * * *", dt(2024, 3, 5, 2, 30)), dt(2024, 3, 6, 2, 30))
        self.assertEqual(next_fire("30 2 * * *", dt(2024, 3, 5, 1, 0)), dt(2024, 3, 5, 2, 30))

    def test_rolls_over_month_and_year(self) -> None:
        self.assertEqual(next_fire("0 0 1 1 *", dt(2024, 6, 1)), dt(2025, 1, 1))

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 12 29 2 *", dt(2024, 3, 1)), dt(2028, 2, 29, 12, 0))

    def test_day_of_week_only(self) -> None:
        # 2024-01-01 is a Monday; next Sunday is 2024-01-07.
        self.assertEqual(next_fire("0 9 * * 0", dt(2024, 1, 1)), dt(2024, 1, 7, 9, 0))
        self.assertEqual(next_fire("0 9 * * SAT", dt(2024, 1, 1)), dt(2024, 1, 6, 9, 0))

    def test_dom_and_dow_restricted_use_or(self) -> None:
        # Both day fields restricted: 15th OR Monday.  From Mon 2024-01-01
        # 00:00 the next match is Monday Jan 8 (Jan 2-7 are not Mondays).
        self.assertEqual(next_fire("0 0 15 * 1", dt(2024, 1, 1)), dt(2024, 1, 8))
        self.assertEqual(next_fire("0 0 15 * 1", dt(2024, 1, 9)), dt(2024, 1, 15))

    def test_dom_star_with_dow_means_and(self) -> None:
        # A bare "*" day-of-month makes both fields required: Fridays only.
        # Under OR semantics the next match would be Jan 2.
        self.assertEqual(next_fire("0 0 * * FRI", dt(2024, 1, 1)), dt(2024, 1, 5))

    def test_dow_star_with_dom_means_and(self) -> None:
        # A bare "*" day-of-week makes both fields required: only the 13th.
        # Under OR semantics the next match would be Jan 2.
        self.assertEqual(next_fire("0 0 13 * *", dt(2024, 1, 1)), dt(2024, 1, 13))

    def test_step_and_list(self) -> None:
        self.assertEqual(next_fire("*/15 * * * *", dt(2024, 1, 1, 10, 16)), dt(2024, 1, 1, 10, 30))
        self.assertEqual(next_fire("0,30 8,20 * * *", dt(2024, 1, 1, 8, 30)), dt(2024, 1, 1, 20, 0))

    def test_aware_non_utc_input_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2024, 1, 1, 12, 0, tzinfo=plus_two)  # 10:00 UTC
        result = next_fire("30 10 * * *", after)
        self.assertEqual(result, dt(2024, 1, 1, 10, 30))
        self.assertEqual(result.utcoffset(), timedelta(0))

    def test_result_is_utc_aware(self) -> None:
        result = next_fire("0 0 * * *", dt(2024, 1, 1))
        self.assertIs(result.tzinfo, UTC)

    def test_never_firing_expression_raises(self) -> None:
        with self.assertRaises(CronExpressionError):
            next_fire("0 0 31 2 *", dt(2024, 1, 1))

    def test_naive_datetime_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * * * *", datetime(2024, 1, 1))

    def test_non_datetime_is_type_error(self) -> None:
        for bad in ("2024-01-01", 0, None, dt(2024, 1, 1).date()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_fire("* * * * *", bad)  # type: ignore[arg-type]

    def test_expression_type_is_checked(self) -> None:
        with self.assertRaises(TypeError):
            next_fire(None, dt(2024, 1, 1))  # type: ignore[arg-type]

    def test_accepts_precompiled_spec(self) -> None:
        spec = parse_cron("0 5 * * *")
        self.assertEqual(next_fire(spec, dt(2024, 1, 1)), dt(2024, 1, 1, 5, 0))

    def test_end_of_representable_range_is_value_error(self) -> None:
        with self.assertRaises(CronExpressionError):
            next_fire("* * * * *", datetime(9999, 12, 31, 23, 59, tzinfo=UTC))


class TestNextFires(unittest.TestCase):
    def test_sequence_is_strictly_increasing(self) -> None:
        fires = next_fires("0 */6 * * *", dt(2024, 1, 1), 4)
        self.assertEqual(
            fires,
            (dt(2024, 1, 1, 6), dt(2024, 1, 1, 12), dt(2024, 1, 1, 18), dt(2024, 1, 2)),
        )
        self.assertTrue(all(a < b for a, b in zip(fires, fires[1:])))

    def test_zero_count_is_empty_tuple(self) -> None:
        self.assertEqual(next_fires("* * * * *", dt(2024, 1, 1), 0), ())

    def test_negative_count_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            next_fires("* * * * *", dt(2024, 1, 1), -1)

    def test_count_type_is_checked(self) -> None:
        for bad in (True, 1.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_fires("* * * * *", dt(2024, 1, 1), bad)  # type: ignore[arg-type]

    def test_invalid_expression_propagates(self) -> None:
        with self.assertRaises(CronExpressionError):
            next_fires("nope", dt(2024, 1, 1), 1)

    def test_returns_tuple_of_aware_datetimes(self) -> None:
        fires = next_fires("0 0 * * *", dt(2024, 1, 1), 2)
        self.assertIsInstance(fires, tuple)
        self.assertTrue(all(f.tzinfo is UTC for f in fires))


if __name__ == "__main__":
    unittest.main()
