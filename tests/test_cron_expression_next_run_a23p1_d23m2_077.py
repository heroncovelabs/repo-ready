import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_expression_next_run_a23p1_d23m2_077 import (
    CronSchedule,
    next_run,
    parse_cron,
)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


class TestParsing(unittest.TestCase):
    def test_wildcards_cover_full_ranges(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(schedule.minutes, frozenset(range(60)))
        self.assertEqual(schedule.hours, frozenset(range(24)))
        self.assertEqual(schedule.days, frozenset(range(1, 32)))
        self.assertEqual(schedule.months, frozenset(range(1, 13)))
        self.assertEqual(schedule.weekdays, frozenset(range(7)))
        self.assertFalse(schedule.either_day)

    def test_lists_ranges_and_steps(self) -> None:
        schedule = parse_cron("1,5-7,*/20 8-18/5 */10 2-12/3 1-5")
        self.assertEqual(schedule.minutes, {0, 1, 5, 6, 7, 20, 40})
        self.assertEqual(schedule.hours, {8, 13, 18})
        self.assertEqual(schedule.days, {1, 11, 21, 31})
        self.assertEqual(schedule.months, {2, 5, 8, 11})
        self.assertEqual(schedule.weekdays, {1, 2, 3, 4, 5})

    def test_names_are_case_insensitive(self) -> None:
        self.assertEqual(
            parse_cron("0 0 * jan,Mar-MAY mon-Fri"), parse_cron("0 0 * 1,3-5 1-5")
        )

    def test_zero_and_seven_are_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7"), parse_cron("0 0 * * 0"))
        self.assertEqual(parse_cron("0 0 * * 5-7").weekdays, {5, 6, 0})

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_cron("  0\t0  * * *\n"), parse_cron("0 0 * * *"))

    def test_schedule_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_cron("* * * * *").either_day = True  # type: ignore[misc]

    def test_malformed_expressions_raise(self) -> None:
        bad = [
            "",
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
            "* * * * FRI-SUN",
            "*/0 * * * *",
            "5/15 * * * *",
            "*/x * * * *",
            "1, * * * *",
            "1--2 * * * *",
            "1-2-3 * * * *",
            "JAN * * * *",
            "* * * MON *",
            "* * * * JAN",
            "* * L * *",
            "* * ? * *",
            "* * * * 1#2",
            "\u0661 * * * *",
            "* * * * \u017fun",
            "9" * 5000 + " * * * *",
            "*/" + "9" * 5000 + " * * * *",
        ]
        for expression in bad:
            with self.subTest(expression=expression[:40]):
                with self.assertRaises(ValueError):
                    parse_cron(expression)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 5, b"* * * * *"):
            with self.assertRaises(TypeError):
                parse_cron(bad)  # type: ignore[arg-type]

    def test_errors_name_field_without_echoing_input(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_cron("* SECRET * * *")
        self.assertIn("hour", str(ctx.exception))
        self.assertNotIn("SECRET", str(ctx.exception))


class TestNextRun(unittest.TestCase):
    def check(self, expression: str, after: datetime, expected: datetime) -> None:
        self.assertEqual(next_run(expression, after), expected)

    def test_result_is_strictly_later(self) -> None:
        self.check("* * * * *", utc(2026, 1, 1), utc(2026, 1, 1, 0, 1))
        self.check("0 0 * * *", utc(2026, 1, 1), utc(2026, 1, 2))

    def test_seconds_are_truncated(self) -> None:
        self.check("30 12 * * *", utc(2026, 1, 1, 12, 29, 59, 999999), utc(2026, 1, 1, 12, 30))
        self.check("30 12 * * *", utc(2026, 1, 1, 12, 30, 0, 1), utc(2026, 1, 2, 12, 30))

    def test_rollover_of_hour_day_month_and_year(self) -> None:
        self.check("15 * * * *", utc(2026, 3, 5, 10, 16), utc(2026, 3, 5, 11, 15))
        self.check("0 9 * * *", utc(2026, 3, 5, 10), utc(2026, 3, 6, 9))
        self.check("0 0 1 * *", utc(2026, 4, 30, 23, 59), utc(2026, 5, 1))
        self.check("0 0 1 1 *", utc(2026, 12, 31, 23, 59), utc(2027, 1, 1))
        self.check("59 23 31 12 *", utc(2026, 12, 31, 23, 59), utc(2027, 12, 31, 23, 59))

    def test_short_months_are_skipped(self) -> None:
        self.check("0 0 31 * *", utc(2026, 1, 31), utc(2026, 3, 31))

    def test_leap_day(self) -> None:
        self.check("0 0 29 2 *", utc(2026, 1, 1), utc(2028, 2, 29))
        # 2100 is not a leap year.
        self.check("0 0 29 2 *", utc(2096, 2, 29), utc(2104, 2, 29))

    def test_weekday(self) -> None:
        # 2026-01-01 is a Thursday.
        self.check("0 0 * * MON", utc(2026, 1, 1), utc(2026, 1, 5))
        self.check("0 0 * * 7", utc(2026, 1, 1), utc(2026, 1, 4))

    def test_restricted_day_fields_match_either(self) -> None:
        self.check("0 0 13 * FRI", utc(2026, 1, 1), utc(2026, 1, 2))
        self.check("0 0 13 * FRI", utc(2026, 1, 9), utc(2026, 1, 13))
        # An impossible day-of-month still leaves the weekday alternative.
        self.check("0 0 30 2 MON", utc(2026, 1, 1), utc(2026, 2, 2))

    def test_star_prefixed_day_field_requires_both(self) -> None:
        # Odd day of month AND Monday: Jan 5 2026 qualifies, Jan 12 does not.
        self.check("0 0 */2 * MON", utc(2026, 1, 1), utc(2026, 1, 5))
        self.check("0 0 */2 * MON", utc(2026, 1, 5), utc(2026, 1, 19))

    def test_rare_combination_spanning_decades(self) -> None:
        # February 29 falling on a Sunday.
        self.check("0 0 29 2 */7", utc(2032, 2, 29), utc(2060, 2, 29))

    def test_offsets_are_converted_to_utc(self) -> None:
        east = timezone(timedelta(hours=5, minutes=30))
        result = next_run("0 0 * * *", datetime(2026, 1, 2, 4, 0, tzinfo=east))
        self.assertEqual(result, utc(2026, 1, 2))
        self.assertIs(result.tzinfo, timezone.utc)

    def test_repeated_calls_are_equal(self) -> None:
        after = utc(2026, 7, 4, 3, 21)
        self.assertEqual(next_run("*/7 3 * * *", after), next_run("*/7 3 * * *", after))

    def test_unsatisfiable_expression_raises(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *"):
            with self.assertRaises(ValueError):
                next_run(expression, utc(2026, 1, 1))

    def test_end_of_datetime_range(self) -> None:
        self.check("59 23 31 12 *", utc(9999, 1, 1), utc(9999, 12, 31, 23, 59))
        for after in (utc(9999, 12, 31, 23, 59), utc(9999, 6, 1)):
            with self.assertRaises(ValueError):
                next_run("0 0 1 1 *", after)

    def test_offset_outside_utc_range_raises(self) -> None:
        west = timezone(timedelta(hours=-1))
        with self.assertRaises(ValueError):
            next_run("* * * * *", datetime(9999, 12, 31, 23, 30, tzinfo=west))

    def test_naive_or_non_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_run("* * * * *", datetime(2026, 1, 1))
        with self.assertRaises(TypeError):
            next_run("* * * * *", "2026-01-01")  # type: ignore[arg-type]


class TestAgainstBruteForce(unittest.TestCase):
    def test_next_after_agrees_with_minute_scan(self) -> None:
        expressions = [
            "*/13 */5 * * *",
            "7,37 22-23 * * *",
            "0 */6 28-31 * *",
            "30 1 1,15 * WED",
            "*/45 0 * MAR SUN",
        ]
        for expression in expressions:
            with self.subTest(expression=expression):
                schedule = parse_cron(expression)
                current = utc(2028, 2, 26, 21, 50)
                for _ in range(5):
                    expected = current + timedelta(minutes=1)
                    while not schedule.matches(expected):
                        expected += timedelta(minutes=1)
                    current = schedule.next_after(current)
                    self.assertEqual(current, expected)


if __name__ == "__main__":
    unittest.main()
