import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_019 import (
    CronSchedule,
    next_fire,
    next_fires,
    parse_cron,
)

UTC = timezone.utc


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_all_wildcards(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(schedule.minutes, tuple(range(60)))
        self.assertEqual(schedule.hours, tuple(range(24)))
        self.assertEqual(schedule.days_of_month, tuple(range(1, 32)))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.days_of_week, tuple(range(7)))
        self.assertFalse(schedule.dom_restricted)
        self.assertFalse(schedule.dow_restricted)

    def test_lists_ranges_and_steps_are_sorted_and_deduplicated(self) -> None:
        schedule = parse_cron("30,0,15,0 9-17/4 1-10/3 */6 1-5")
        self.assertEqual(schedule.minutes, (0, 15, 30))
        self.assertEqual(schedule.hours, (9, 13, 17))
        self.assertEqual(schedule.days_of_month, (1, 4, 7, 10))
        self.assertEqual(schedule.months, (1, 7))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(schedule.dom_restricted)
        self.assertTrue(schedule.dow_restricted)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, (50, 55))

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
        self.assertEqual(schedule.months, (1, 3, 4, 5))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_boundary_values(self) -> None:
        schedule = parse_cron("0,59 0,23 1,31 1,12 0,6")
        self.assertEqual(schedule.minutes, (0, 59))
        self.assertEqual(schedule.hours, (0, 23))
        self.assertEqual(schedule.days_of_month, (1, 31))
        self.assertEqual(schedule.months, (1, 12))
        self.assertEqual(schedule.days_of_week, (0, 6))

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_cron("  5  4\t* * *\n"), parse_cron("5 4 * * *"))

    def test_starred_step_is_unrestricted(self) -> None:
        schedule = parse_cron("0 0 */2 * */2")
        self.assertFalse(schedule.dom_restricted)
        self.assertFalse(schedule.dow_restricted)

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("* * * * *")
        with self.assertRaises(FrozenInstanceError):
            schedule.minutes = (1,)  # type: ignore[misc]


class TestParseCronErrors(unittest.TestCase):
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

    def test_non_string_expression(self) -> None:
        for value in (None, 5, ["*"] * 5, b"* * * * *"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_cron(value)  # type: ignore[arg-type]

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
                with self.assertRaisesRegex(ValueError, "out of range"):
                    parse_cron(expression)

    def test_malformed_fields(self) -> None:
        for expression in (
            "a * * * *",
            "-1 * * * *",
            "1- * * * *",
            "1-2-3 * * * *",
            "1,,2 * * * *",
            ",1 * * * *",
            "1, * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "*/x * * * *",
            "*/-1 * * * *",
            "1/2/3 * * * *",
            "+1 * * * *",
            "1.5 * * * *",
            "١ * * * *",
            "* * * JANUARY *",
            "* * * * SUNDAY",
            "* * * MON *",
            "* * * * JAN",
            "** * * * *",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_cron(expression)

    def test_reversed_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "range"):
            parse_cron("30-10 * * * *")


class TestNextFire(unittest.TestCase):
    def test_every_minute_advances_to_next_minute(self) -> None:
        self.assertEqual(
            next_fire("* * * * *", utc(2026, 1, 1, 12, 0)), utc(2026, 1, 1, 12, 1)
        )

    def test_result_is_strictly_after_even_on_exact_match(self) -> None:
        self.assertEqual(
            next_fire("0 12 * * *", utc(2026, 1, 1, 12, 0)), utc(2026, 1, 2, 12, 0)
        )

    def test_seconds_and_microseconds_are_dropped(self) -> None:
        after = utc(2026, 1, 1, 11, 59, 59, 999999)
        self.assertEqual(next_fire("0 12 * * *", after), utc(2026, 1, 1, 12, 0))

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/15 * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(
            next_fire(schedule, utc(2026, 1, 1, 0, 7)), utc(2026, 1, 1, 0, 15)
        )

    def test_rolls_over_hour_day_month_and_year(self) -> None:
        self.assertEqual(
            next_fire("0 0 1 1 *", utc(2026, 12, 31, 23, 59)), utc(2027, 1, 1, 0, 0)
        )
        self.assertEqual(
            next_fire("59 23 31 12 *", utc(2026, 6, 1)), utc(2026, 12, 31, 23, 59)
        )

    def test_skips_months_without_day(self) -> None:
        self.assertEqual(
            next_fire("0 0 31 * *", utc(2026, 1, 31, 0, 0)), utc(2026, 3, 31, 0, 0)
        )

    def test_leap_day(self) -> None:
        self.assertEqual(
            next_fire("0 0 29 2 *", utc(2026, 1, 1)), utc(2028, 2, 29, 0, 0)
        )
        self.assertEqual(
            next_fire("0 0 29 2 *", utc(2097, 1, 1)), utc(2104, 2, 29, 0, 0)
        )

    def test_weekday_only(self) -> None:
        # 2026-01-01 is a Thursday; the next Monday is 2026-01-05.
        self.assertEqual(
            next_fire("30 8 * * MON", utc(2026, 1, 1)), utc(2026, 1, 5, 8, 30)
        )
        self.assertEqual(next_fire("0 0 * * 0", utc(2026, 1, 1)), utc(2026, 1, 4))
        self.assertEqual(next_fire("0 0 * * 7", utc(2026, 1, 1)), utc(2026, 1, 4))

    def test_restricted_dom_and_dow_match_either(self) -> None:
        # Fires on the 15th or on any Monday, whichever comes first.
        self.assertEqual(next_fire("0 0 15 * 1", utc(2026, 1, 1)), utc(2026, 1, 5))
        self.assertEqual(
            next_fire("0 0 15 * 1", utc(2026, 1, 12, 0, 0)), utc(2026, 1, 15)
        )

    def test_starred_dow_step_requires_both_fields(self) -> None:
        # Day 15 that is also a Sun/Tue/Thu/Sat: 2026-01-15 is a Thursday.
        self.assertEqual(next_fire("0 0 15 * */2", utc(2026, 1, 1)), utc(2026, 1, 15))
        # 2026-02-15 is a Sunday, so it matches too.
        self.assertEqual(
            next_fire("0 0 15 * */2", utc(2026, 1, 15)), utc(2026, 2, 15)
        )

    def test_converts_aware_input_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2026, 1, 1, 1, 30, tzinfo=plus_two)  # 2025-12-31 23:30Z
        result = next_fire("0 0 * * *", after)
        self.assertEqual(result, utc(2026, 1, 1, 0, 0))
        self.assertIs(result.tzinfo, UTC)

    def test_never_firing_schedule(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, "never fires"):
                    next_fire(expression, utc(2026, 1, 1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            next_fire("* * * * *", datetime(2026, 1, 1))

    def test_rejects_non_datetime(self) -> None:
        for value in ("2026-01-01T00:00:00Z", 0, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    next_fire("* * * * *", value)  # type: ignore[arg-type]

    def test_rejects_invalid_expression(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("", utc(2026, 1, 1))


class TestNextFires(unittest.TestCase):
    def test_returns_ascending_sequence(self) -> None:
        self.assertEqual(
            next_fires("0 9,17 * * MON-FRI", utc(2026, 1, 1, 10), 5),
            [
                utc(2026, 1, 1, 17),
                utc(2026, 1, 2, 9),
                utc(2026, 1, 2, 17),
                utc(2026, 1, 5, 9),
                utc(2026, 1, 5, 17),
            ],
        )

    def test_is_deterministic(self) -> None:
        after = utc(2026, 3, 14, 15, 9)
        first = next_fires("*/7 */5 * * *", after, 20)
        self.assertEqual(first, next_fires("*/7 */5 * * *", after, 20))
        self.assertEqual(first, sorted(first))
        self.assertEqual(len(set(first)), 20)

    def test_zero_count_is_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2026, 1, 1), 0), [])

    def test_invalid_count(self) -> None:
        with self.assertRaises(ValueError):
            next_fires("* * * * *", utc(2026, 1, 1), -1)
        for count in (1.0, "3", None, True):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    next_fires("* * * * *", utc(2026, 1, 1), count)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
