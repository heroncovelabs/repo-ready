import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_199 import CronSchedule, next_fire, next_fires, parse_cron

UTC = timezone.utc


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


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
        schedule = parse_cron("30,5,5,10-12 */6 1-10/3 2/5 1-5")
        self.assertEqual(schedule.minutes, (5, 10, 11, 12, 30))
        self.assertEqual(schedule.hours, (0, 6, 12, 18))
        self.assertEqual(schedule.days_of_month, (1, 4, 7, 10))
        self.assertEqual(schedule.months, (2, 7, 12))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(schedule.day_of_month_restricted)
        self.assertTrue(schedule.day_of_week_restricted)

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan-Mar,DEC mon-fri")
        self.assertEqual(schedule.months, (1, 2, 3, 12))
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

    def test_whitespace_is_normalised(self) -> None:
        self.assertEqual(parse_cron("  0\t12  *  * *\n").expression, "0 12 * * *")

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(FrozenInstanceError):
            schedule.minutes = (0,)  # type: ignore[misc]

    def test_wrong_field_count_raises(self) -> None:
        for bad in ("", "   ", "* * * *", "* * * * * *"):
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
            "1, * * * *",
            "*/0 * * * *",
            "*/x * * * *",
            "*/ * * * *",
            "5-1 * * * *",
            "-5 * * * *",
            "1-2-3 * * * *",
            "1-/2 * * * *",
            "+1 * * * *",
            "１ * * * *",
            "* * * FOO *",
            "* * * * MONDAY",
            "* * * JAN-SUN *",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_never_firing_expression_raises(self) -> None:
        for bad in ("0 0 30 2 *", "0 0 31 4,6,9,11 *"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_impossible_day_rescued_by_day_of_week(self) -> None:
        parse_cron("0 0 30 2 1")

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 5, b"* * * * *", ["*"] * 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_cron(bad)  # type: ignore[arg-type]


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", utc(2026, 1, 1, 10, 0)), utc(2026, 1, 1, 10, 1))
        self.assertEqual(next_fire("* * * * *", utc(2026, 1, 1, 10, 0, 59)), utc(2026, 1, 1, 10, 1))

    def test_daily_at_fixed_time(self) -> None:
        self.assertEqual(next_fire("30 9 * * *", utc(2026, 3, 4, 8, 0)), utc(2026, 3, 4, 9, 30))
        self.assertEqual(next_fire("30 9 * * *", utc(2026, 3, 4, 9, 30)), utc(2026, 3, 5, 9, 30))

    def test_rolls_over_year_end(self) -> None:
        self.assertEqual(next_fire("0 0 1 1 *", utc(2026, 12, 31, 23, 59)), utc(2027, 1, 1))
        self.assertEqual(next_fire("59 23 31 12 *", utc(2026, 12, 31, 23, 59)), utc(2027, 12, 31, 23, 59))

    def test_skips_months_without_day(self) -> None:
        self.assertEqual(next_fire("0 0 31 * *", utc(2026, 4, 1)), utc(2026, 5, 31))

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2026, 1, 1)), utc(2028, 2, 29))
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_day_of_week(self) -> None:
        # 2026-12-28 is a Monday.
        self.assertEqual(next_fire("0 9 * * 1", utc(2026, 12, 28, 9, 0)), utc(2027, 1, 4, 9, 0))
        self.assertEqual(next_fire("0 9 * * SUN", utc(2026, 12, 28)), utc(2027, 1, 3, 9, 0))
        self.assertEqual(next_fire("0 9 * * 7", utc(2026, 12, 28)), utc(2027, 1, 3, 9, 0))

    def test_day_of_month_or_day_of_week(self) -> None:
        # Restricting both fires on the 15th or any Friday, whichever comes first.
        self.assertEqual(next_fire("0 0 15 * 5", utc(2027, 1, 1)), utc(2027, 1, 8))
        self.assertEqual(next_fire("0 0 15 * 5", utc(2027, 1, 13)), utc(2027, 1, 15))

    def test_day_of_month_with_wildcard_day_of_week(self) -> None:
        self.assertEqual(next_fire("0 0 15 * *", utc(2027, 1, 1)), utc(2027, 1, 15))

    def test_converts_aware_input_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        result = next_fire("0 * * * *", datetime(2026, 6, 1, 1, 30, tzinfo=plus_two))
        # 01:30+02:00 is 23:30 UTC on the previous day.
        self.assertEqual(result, utc(2026, 6, 1, 0, 0))
        self.assertIs(result.tzinfo, UTC)

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/15 * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(next_fire(schedule, utc(2026, 1, 1, 0, 7)), utc(2026, 1, 1, 0, 15))

    def test_result_matches_schedule(self) -> None:
        schedule = parse_cron("5 4 * 2 MON,WED")
        result = next_fire(schedule, utc(2026, 7, 1))
        self.assertTrue(schedule.matches(result))
        self.assertEqual(result, utc(2027, 2, 1, 4, 5))

    def test_naive_datetime_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * * * *", datetime(2026, 1, 1))

    def test_non_datetime_raises(self) -> None:
        for bad in ("2026-01-01T00:00:00Z", 0, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_fire("* * * * *", bad)  # type: ignore[arg-type]

    def test_invalid_expression_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * *", utc(2026, 1, 1))


class TestNextFires(unittest.TestCase):
    def test_returns_ascending_sequence(self) -> None:
        self.assertEqual(
            next_fires("0 */8 * * *", utc(2026, 1, 1, 5), 4),
            [utc(2026, 1, 1, 8), utc(2026, 1, 1, 16), utc(2026, 1, 2, 0), utc(2026, 1, 2, 8)],
        )

    def test_zero_count_is_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2026, 1, 1), 0), [])

    def test_deterministic(self) -> None:
        after = utc(2026, 12, 28, 12, 34, 56)
        self.assertEqual(next_fires("*/7 1-3 * * *", after, 10), next_fires("*/7 1-3 * * *", after, 10))

    def test_first_item_equals_next_fire(self) -> None:
        after = utc(2026, 2, 27, 23, 59)
        self.assertEqual(next_fires("0 0 * * *", after, 1), [next_fire("0 0 * * *", after)])

    def test_invalid_count_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fires("* * * * *", utc(2026, 1, 1), -1)
        for bad in (True, 1.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_fires("* * * * *", utc(2026, 1, 1), bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
