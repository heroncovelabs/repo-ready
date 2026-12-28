import unittest
from dataclasses import FrozenInstanceError
from datetime import UTC, date, datetime, timedelta, timezone

from repo_ready.d28b_cron_next_159 import CronSchedule, next_fire, next_fires, parse_cron


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_expand_to_full_ranges(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, tuple(range(60)))
        self.assertEqual(schedule.hours, tuple(range(24)))
        self.assertEqual(schedule.days_of_month, tuple(range(1, 32)))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.days_of_week, tuple(range(7)))
        self.assertFalse(schedule.day_of_month_restricted)
        self.assertFalse(schedule.day_of_week_restricted)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self) -> None:
        schedule = parse_cron("30,0-10/5,5 */6 1,15 3-5 1-5")
        self.assertEqual(schedule.minutes, (0, 5, 10, 30))
        self.assertEqual(schedule.hours, (0, 6, 12, 18))
        self.assertEqual(schedule.days_of_month, (1, 15))
        self.assertEqual(schedule.months, (3, 4, 5))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(schedule.day_of_month_restricted)
        self.assertTrue(schedule.day_of_week_restricted)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/3 * * * *").minutes, (50, 53, 56, 59))

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
        self.assertEqual(schedule.months, (1, 3, 4, 5))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))

    def test_sunday_alias_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_boundary_values_accepted(self) -> None:
        schedule = parse_cron("0,59 0,23 1,31 1,12 0,6")
        self.assertEqual(schedule.minutes, (0, 59))
        self.assertEqual(schedule.hours, (0, 23))
        self.assertEqual(schedule.days_of_month, (1, 31))
        self.assertEqual(schedule.months, (1, 12))
        self.assertEqual(schedule.days_of_week, (0, 6))

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_cron("  0\t12  * *\n*  "), parse_cron("0 12 * * *"))

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(FrozenInstanceError):
            schedule.minutes = (1,)  # type: ignore[misc]

    def test_empty_expression_raises(self) -> None:
        for bad in ("", "   ", "\n\t"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_wrong_field_count_raises(self) -> None:
        for bad in ("* * * *", "* * * * * *", "@daily"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_out_of_range_values_raise(self) -> None:
        for bad in ("60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *", "* * * 0 *", "* * * 13 *", "* * * * 8"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_malformed_fields_raise(self) -> None:
        for bad in (
            "a * * * *",
            "1,,2 * * * *",
            ", * * * *",
            "5- * * * *",
            "-5 * * * *",
            "1-2-3 * * * *",
            "10-5 * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "*/x * * * *",
            "+5 * * * *",
            "1.5 * * * *",
            "١ * * * *",
            "* * * FOO *",
            "* * * * SAT-SUN",
            "* * * * MONDAY",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_impossible_dates_raise(self) -> None:
        for bad in ("0 0 30 2 *", "0 0 31 4,6,9,11 *", "0 0 30-31 FEB *"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_non_string_expression_raises_type_error(self) -> None:
        for bad in (None, 5, ["*"] * 5, b"* * * * *"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_cron(bad)  # type: ignore[arg-type]


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", utc(2026, 12, 28, 10, 15)), utc(2026, 12, 28, 10, 16))
        self.assertEqual(
            next_fire("* * * * *", utc(2026, 12, 28, 10, 15, 59, 999999)), utc(2026, 12, 28, 10, 16)
        )

    def test_same_day_later_time(self) -> None:
        self.assertEqual(next_fire("30 14 * * *", utc(2026, 12, 28, 9, 0)), utc(2026, 12, 28, 14, 30))

    def test_rolls_to_next_day_month_and_year(self) -> None:
        self.assertEqual(next_fire("0 9 * * *", utc(2026, 12, 28, 9, 0)), utc(2026, 12, 29, 9, 0))
        self.assertEqual(next_fire("0 0 1 * *", utc(2026, 11, 15)), utc(2026, 12, 1))
        self.assertEqual(next_fire("59 23 31 12 *", utc(2026, 12, 31, 23, 59)), utc(2027, 12, 31, 23, 59))

    def test_skips_months_without_the_day(self) -> None:
        self.assertEqual(next_fire("0 0 31 * *", utc(2027, 1, 31, 12)), utc(2027, 3, 31))

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2025, 1, 1)), utc(2028, 2, 29))
        # 2100 is not a leap year, so the next Feb 29 is in 2104.
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_day_of_week(self) -> None:
        # 2026-12-28 is a Monday.
        self.assertEqual(next_fire("0 8 * * MON-FRI", utc(2026, 12, 25, 9)), utc(2026, 12, 28, 8))
        self.assertEqual(next_fire("0 0 * * 0", utc(2026, 12, 28)), utc(2027, 1, 3))
        self.assertEqual(next_fire("0 0 * * 7", utc(2026, 12, 28)), utc(2027, 1, 3))

    def test_restricted_day_fields_match_either(self) -> None:
        # The 15th or any Friday, whichever comes first.
        self.assertEqual(next_fire("0 0 15 * 5", utc(2027, 1, 1, 1)), utc(2027, 1, 8))
        self.assertEqual(next_fire("0 0 15 * 5", utc(2027, 1, 22, 1)), utc(2027, 1, 29))
        self.assertEqual(next_fire("0 0 2 * 5", utc(2027, 1, 1, 1)), utc(2027, 1, 2))

    def test_stepped_day_of_month_still_requires_both(self) -> None:
        # A field starting with "*" counts as unrestricted, so both must match.
        self.assertEqual(next_fire("0 0 */2 * 1", utc(2026, 12, 28)), utc(2027, 1, 11))

    def test_non_utc_input_is_converted(self) -> None:
        tokyo = timezone(timedelta(hours=9))
        result = next_fire("0 0 * * *", datetime(2026, 12, 28, 8, 0, tzinfo=tokyo))
        self.assertEqual(result, utc(2026, 12, 28))
        self.assertIs(result.tzinfo, UTC)

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/15 * * * *")
        self.assertEqual(next_fire(schedule, utc(2026, 12, 28, 10, 7)), utc(2026, 12, 28, 10, 15))

    def test_no_fire_time_before_maximum_date_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("0 0 * * *", utc(9999, 12, 31, 0, 0))

    def test_invalid_after_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * * * *", datetime(2026, 12, 28))
        for bad in (date(2026, 12, 28), "2026-12-28T00:00:00Z", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_fire("* * * * *", bad)  # type: ignore[arg-type]

    def test_invalid_schedule_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * *", utc(2026, 12, 28))
        with self.assertRaises(TypeError):
            next_fire(42, utc(2026, 12, 28))  # type: ignore[arg-type]


class TestNextFires(unittest.TestCase):
    def test_returns_ascending_sequence(self) -> None:
        self.assertEqual(
            next_fires("0 */8 * * *", utc(2026, 12, 31, 12), 4),
            [utc(2026, 12, 31, 16), utc(2027, 1, 1, 0), utc(2027, 1, 1, 8), utc(2027, 1, 1, 16)],
        )

    def test_zero_count_is_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2026, 12, 28), 0), [])

    def test_deterministic_and_consistent_with_matches(self) -> None:
        schedule = parse_cron("5,35 1-3 * JAN,JUL SUN")
        first = next_fires(schedule, utc(2026, 12, 28), 10)
        self.assertEqual(first, next_fires("5,35 1-3 * jan,jul 0", utc(2026, 12, 28), 10))
        self.assertEqual(first, sorted(set(first)))
        self.assertTrue(all(schedule.matches(moment) for moment in first))
        self.assertFalse(schedule.matches(utc(2027, 1, 3, 1, 6)))

    def test_invalid_count_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fires("* * * * *", utc(2026, 12, 28), -1)
        for bad in (1.0, "2", True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_fires("* * * * *", utc(2026, 12, 28), bad)  # type: ignore[arg-type]


class TestCronSchedule(unittest.TestCase):
    def test_matches_day(self) -> None:
        schedule = parse_cron("0 0 13 * FRI")
        self.assertTrue(schedule.matches_day(date(2026, 3, 13)))
        self.assertTrue(schedule.matches_day(date(2026, 3, 6)))
        self.assertFalse(schedule.matches_day(date(2026, 3, 7)))

    def test_is_dataclass_with_value_equality(self) -> None:
        self.assertIsInstance(parse_cron("0 0 * * *"), CronSchedule)
        self.assertEqual(parse_cron("0 0 * * 0"), parse_cron("0 0 * * sun"))


if __name__ == "__main__":
    unittest.main()
