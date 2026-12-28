import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_039 import (
    CronSchedule,
    next_fire,
    next_fires,
    parse_cron,
)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_wildcards_expand_to_full_ranges(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, tuple(range(60)))
        self.assertEqual(schedule.hours, tuple(range(24)))
        self.assertEqual(schedule.days, tuple(range(1, 32)))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.weekdays, tuple(range(7)))
        self.assertFalse(schedule.day_restricted)
        self.assertFalse(schedule.weekday_restricted)

    def test_lists_ranges_and_steps_are_sorted_and_unique(self) -> None:
        schedule = parse_cron("30,0,15,0 9-17/4 1,15 */3 1-5")
        self.assertEqual(schedule.minutes, (0, 15, 30))
        self.assertEqual(schedule.hours, (9, 13, 17))
        self.assertEqual(schedule.days, (1, 15))
        self.assertEqual(schedule.months, (1, 4, 7, 10))
        self.assertEqual(schedule.weekdays, (1, 2, 3, 4, 5))
        self.assertTrue(schedule.day_restricted)
        self.assertTrue(schedule.weekday_restricted)

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan-MAR,Dec mon-Fri")
        self.assertEqual(schedule.months, (1, 2, 3, 12))
        self.assertEqual(schedule.weekdays, (1, 2, 3, 4, 5))

    def test_sunday_as_seven_folds_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").weekdays, (0,))
        self.assertEqual(parse_cron("0 0 * * 0,7").weekdays, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").weekdays, (0, 5, 6))

    def test_boundary_values_accepted(self) -> None:
        schedule = parse_cron("0,59 0,23 1,31 1,12 0,7")
        self.assertEqual(schedule.minutes, (0, 59))
        self.assertEqual(schedule.hours, (0, 23))
        self.assertEqual(schedule.days, (1, 31))
        self.assertEqual(schedule.months, (1, 12))

    def test_whitespace_is_normalised(self) -> None:
        schedule = parse_cron("  5\t4  *  * *\n")
        self.assertEqual(schedule.expression, "5 4 * * *")

    def test_star_step_does_not_restrict_day_fields(self) -> None:
        schedule = parse_cron("0 0 */2 * */2")
        self.assertFalse(schedule.day_restricted)
        self.assertFalse(schedule.weekday_restricted)

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(FrozenInstanceError):
            schedule.minutes = (1,)  # type: ignore[misc]

    def test_empty_expression_rejected(self) -> None:
        for expression in ("", "   ", "\n"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "empty"):
                    parse_cron(expression)

    def test_wrong_field_count_rejected(self) -> None:
        for expression in ("* * * *", "* * * * * *", "@daily"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "5 fields"):
                    parse_cron(expression)

    def test_out_of_range_values_rejected(self) -> None:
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

    def test_malformed_items_rejected(self) -> None:
        for expression in (
            "a * * * *",
            "-1 * * * *",
            "+1 * * * *",
            "1, * * * *",
            ",1 * * * *",
            "1-2-3 * * * *",
            "1- * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "*/x * * * *",
            "5/10 * * * *",
            "10-5 * * * *",
            "* * * JANUARY *",
            "* * * * SUNDAY",
            "* * JAN * *",
            "١ * * * *",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_cron(expression)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cron(None)  # type: ignore[arg-type]


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(
            next_fire("* * * * *", utc(2026, 1, 1, 12, 0)), utc(2026, 1, 1, 12, 1)
        )

    def test_seconds_are_truncated(self) -> None:
        after = utc(2026, 1, 1, 12, 0, 59, 999999)
        self.assertEqual(next_fire("* * * * *", after), utc(2026, 1, 1, 12, 1))

    def test_daily_rolls_to_next_day(self) -> None:
        self.assertEqual(
            next_fire("30 4 * * *", utc(2026, 1, 1, 4, 30)), utc(2026, 1, 2, 4, 30)
        )
        self.assertEqual(
            next_fire("30 4 * * *", utc(2026, 1, 1, 4, 29)), utc(2026, 1, 1, 4, 30)
        )

    def test_hour_rollover_uses_first_minute(self) -> None:
        self.assertEqual(
            next_fire("15,45 9,10 * * *", utc(2026, 3, 3, 9, 50)),
            utc(2026, 3, 3, 10, 15),
        )

    def test_year_rollover(self) -> None:
        self.assertEqual(
            next_fire("0 0 1 1 *", utc(2026, 12, 31, 23, 59)), utc(2027, 1, 1, 0, 0)
        )

    def test_month_skip(self) -> None:
        self.assertEqual(
            next_fire("0 12 * JUN *", utc(2026, 1, 15)), utc(2026, 6, 1, 12, 0)
        )

    def test_day_31_skips_short_months(self) -> None:
        self.assertEqual(
            next_fire("0 0 31 * *", utc(2026, 3, 31, 0, 0)), utc(2026, 5, 31, 0, 0)
        )

    def test_leap_day(self) -> None:
        self.assertEqual(
            next_fire("0 0 29 2 *", utc(2024, 2, 29, 0, 0)), utc(2028, 2, 29, 0, 0)
        )

    def test_leap_day_across_century_gap(self) -> None:
        self.assertEqual(
            next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29, 0, 0)
        )

    def test_weekday_only(self) -> None:
        # 2026-01-02 is a Friday; next weekday-1 (Monday) is 2026-01-05.
        self.assertEqual(
            next_fire("0 9 * * MON", utc(2026, 1, 2, 10)), utc(2026, 1, 5, 9, 0)
        )

    def test_sunday_as_seven(self) -> None:
        # 2026-01-04 is a Sunday.
        self.assertEqual(
            next_fire("0 0 * * 7", utc(2026, 1, 1)), utc(2026, 1, 4, 0, 0)
        )

    def test_day_and_weekday_restricted_match_either(self) -> None:
        # The 13th or any Friday: 2026-01-02 (Fri) comes first.
        self.assertEqual(
            next_fire("0 0 13 * 5", utc(2026, 1, 1)), utc(2026, 1, 2, 0, 0)
        )
        # From 2026-01-10 (Sat) the 13th (Tue) comes before Friday the 16th.
        self.assertEqual(
            next_fire("0 0 13 * 5", utc(2026, 1, 10)), utc(2026, 1, 13, 0, 0)
        )

    def test_star_step_weekday_requires_both(self) -> None:
        # Day 1 but weekday in */2 (Sun, Tue, Thu, Sat): 2026-01-01 is a
        # Thursday and 2026-02-01 a Sunday.
        self.assertEqual(
            next_fire("0 0 1 * */2", utc(2026, 1, 1, 0, 0)), utc(2026, 2, 1, 0, 0)
        )

    def test_non_utc_input_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2026, 1, 1, 1, 30, tzinfo=plus_two)
        result = next_fire("0 0 * * *", after)
        self.assertEqual(result, utc(2026, 1, 1, 0, 0))
        self.assertIs(result.tzinfo, timezone.utc)

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/15 * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(
            next_fire(schedule, utc(2026, 1, 1, 0, 7)), utc(2026, 1, 1, 0, 15)
        )

    def test_impossible_schedule_raises(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "never fires"):
                    next_fire(expression, utc(2026, 1, 1))

    def test_end_of_datetime_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * * * *", utc(9999, 12, 31, 23, 59))
        with self.assertRaises(ValueError):
            next_fire("0 0 1 1 *", utc(9999, 6, 1))

    def test_last_minute_of_range_is_reachable(self) -> None:
        self.assertEqual(
            next_fire("59 23 31 12 *", utc(9999, 12, 31, 23, 58)),
            utc(9999, 12, 31, 23, 59),
        )

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            next_fire("* * * * *", datetime(2026, 1, 1))

    def test_non_datetime_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_fire("* * * * *", "2026-01-01")  # type: ignore[arg-type]

    def test_invalid_expression_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("", utc(2026, 1, 1))


class TestNextFires(unittest.TestCase):
    def test_returns_ascending_sequence(self) -> None:
        self.assertEqual(
            next_fires("0 */6 * * *", utc(2026, 1, 1, 5), 4),
            [
                utc(2026, 1, 1, 6),
                utc(2026, 1, 1, 12),
                utc(2026, 1, 1, 18),
                utc(2026, 1, 2, 0),
            ],
        )

    def test_is_deterministic(self) -> None:
        after = utc(2026, 7, 4, 13, 37)
        first = next_fires("5,35 8-18 * * 1-5", after, 25)
        self.assertEqual(first, next_fires("5,35 8-18 * * 1-5", after, 25))
        self.assertEqual(first, sorted(set(first)))

    def test_zero_count_returns_empty_list(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2026, 1, 1), 0), [])

    def test_invalid_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_fires("* * * * *", utc(2026, 1, 1), -1)
        for count in (1.5, True, "3"):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    next_fires("* * * * *", utc(2026, 1, 1), count)  # type: ignore[arg-type]

    def test_naive_datetime_rejected_even_for_zero_count(self) -> None:
        with self.assertRaises(ValueError):
            next_fires("* * * * *", datetime(2026, 1, 1), 0)


if __name__ == "__main__":
    unittest.main()
