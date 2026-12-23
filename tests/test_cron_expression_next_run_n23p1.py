from datetime import datetime, timedelta, timezone
import unittest

from repo_ready.cron_expression_next_run_n23p1 import (
    CronParseError,
    next_run,
    parse_cron,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class ParseTests(unittest.TestCase):
    def test_star(self) -> None:
        e = parse_cron("* * * * *")
        self.assertEqual(len(e.minutes), 60)
        self.assertEqual(len(e.hours), 24)
        self.assertEqual(len(e.days_of_month), 31)
        self.assertEqual(len(e.months), 12)
        self.assertEqual(e.days_of_week, tuple(range(7)))
        self.assertFalse(e.dom_restricted or e.dow_restricted)

    def test_lists_ranges_steps(self) -> None:
        e = parse_cron("0,30 8-10 */10 1-3 1-5/2")
        self.assertEqual(e.minutes, (0, 30))
        self.assertEqual(e.hours, (8, 9, 10))
        self.assertEqual(e.days_of_month, (1, 11, 21, 31))
        self.assertEqual(e.months, (1, 2, 3))
        self.assertEqual(e.days_of_week, (1, 3, 5))

    def test_start_with_step(self) -> None:
        self.assertEqual(parse_cron("5/20 * * * *").minutes, (5, 25, 45))

    def test_names_case_insensitive(self) -> None:
        e = parse_cron("0 0 * jan,Mar mon-wed")
        self.assertEqual(e.months, (1, 3))
        self.assertEqual(e.days_of_week, (1, 2, 3))

    def test_sunday_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 0,7").days_of_week, (0,))

    def test_extra_whitespace(self) -> None:
        self.assertEqual(parse_cron("  5   4 * * *  ").minutes, (5,))

    def test_invalid(self) -> None:
        bad = [
            "", "* * * *", "* * * * * *", "60 * * * *", "* 24 * * *",
            "* * 0 * *", "* * 32 * *", "* * * 13 *", "* * * 0 *", "* * * * 8",
            "a * * * *", "5-1 * * * *", "*/0 * * * *", "*/x * * * *",
            "1,,2 * * * *", ", * * * *", "-1 * * * *", "1- * * * *",
            "* * * foo *", "* * * * xyz", "0 0 31 2 *", "0 0 30-31 2 *",
            "\u0663 * * * *",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(CronParseError):
                parse_cron(text)

    def test_non_string(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CronParseError, ValueError))


class NextRunTests(unittest.TestCase):
    def test_every_minute(self) -> None:
        self.assertEqual(next_run("* * * * *", utc(2024, 1, 1, 0, 0)), utc(2024, 1, 1, 0, 1))

    def test_strictly_after_and_truncates_seconds(self) -> None:
        self.assertEqual(
            next_run("30 12 * * *", utc(2024, 1, 1, 12, 30, 0)), utc(2024, 1, 2, 12, 30)
        )
        self.assertEqual(
            next_run("30 12 * * *", utc(2024, 1, 1, 12, 29, 59, 999)), utc(2024, 1, 1, 12, 30)
        )

    def test_same_day_later(self) -> None:
        self.assertEqual(next_run("15 18 * * *", utc(2024, 3, 5, 9, 0)), utc(2024, 3, 5, 18, 15))

    def test_next_hour(self) -> None:
        self.assertEqual(next_run("10 * * * *", utc(2024, 3, 5, 9, 10)), utc(2024, 3, 5, 10, 10))

    def test_year_rollover(self) -> None:
        self.assertEqual(next_run("0 0 1 1 *", utc(2024, 6, 1)), utc(2025, 1, 1))
        self.assertEqual(
            next_run("59 23 31 12 *", utc(2024, 12, 31, 23, 59)), utc(2025, 12, 31, 23, 59)
        )

    def test_month_end(self) -> None:
        self.assertEqual(next_run("0 0 31 * *", utc(2024, 4, 1)), utc(2024, 5, 31))

    def test_leap_day(self) -> None:
        self.assertEqual(next_run("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29))
        self.assertEqual(next_run("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_weekday(self) -> None:
        # 2024-01-01 is a Monday.
        self.assertEqual(next_run("0 9 * * 1", utc(2024, 1, 1, 9, 0)), utc(2024, 1, 8, 9, 0))
        self.assertEqual(next_run("0 9 * * sun", utc(2024, 1, 1)), utc(2024, 1, 7, 9, 0))
        self.assertEqual(next_run("0 9 * * 7", utc(2024, 1, 1)), utc(2024, 1, 7, 9, 0))
        self.assertEqual(next_run("0 9 * * 1-5", utc(2024, 1, 5, 10)), utc(2024, 1, 8, 9, 0))

    def test_dom_dow_or_semantics(self) -> None:
        # 15th OR Friday: Jan 5 2024 is a Friday, before the 15th.
        self.assertEqual(next_run("0 0 15 * 5", utc(2024, 1, 1)), utc(2024, 1, 5))
        self.assertEqual(next_run("0 0 15 * 5", utc(2024, 1, 6)), utc(2024, 1, 12))
        self.assertEqual(next_run("0 0 15 * 5", utc(2024, 1, 13)), utc(2024, 1, 15))

    def test_single_day_field(self) -> None:
        self.assertEqual(next_run("0 0 13 * *", utc(2024, 1, 14)), utc(2024, 2, 13))
        self.assertEqual(next_run("0 0 * 2 *", utc(2024, 1, 14)), utc(2024, 2, 1))

    def test_month_names(self) -> None:
        self.assertEqual(next_run("0 0 1 jun *", utc(2024, 1, 1)), utc(2024, 6, 1))

    def test_steps(self) -> None:
        self.assertEqual(next_run("*/15 * * * *", utc(2024, 1, 1, 0, 14)), utc(2024, 1, 1, 0, 15))
        self.assertEqual(next_run("*/15 * * * *", utc(2024, 1, 1, 0, 45)), utc(2024, 1, 1, 1, 0))

    def test_timezone_conversion(self) -> None:
        tz = timezone(timedelta(hours=5))
        after = datetime(2024, 1, 1, 5, 0, tzinfo=tz)  # 00:00 UTC
        self.assertEqual(next_run("30 0 * * *", after), utc(2024, 1, 1, 0, 30))

    def test_naive_treated_as_utc(self) -> None:
        result = next_run("0 12 * * *", datetime(2024, 1, 1, 0, 0))
        self.assertEqual(result, utc(2024, 1, 1, 12, 0))
        self.assertEqual(result.utcoffset(), timedelta(0))

    def test_accepts_parsed_expression(self) -> None:
        e = parse_cron("0 0 * * *")
        self.assertEqual(next_run(e, utc(2024, 1, 1)), utc(2024, 1, 2))

    def test_deterministic_sequence(self) -> None:
        cur = utc(2024, 2, 26, 12)
        seen = []
        for _ in range(5):
            cur = next_run("0 12 * * *", cur)
            seen.append(cur)
        self.assertEqual(
            seen,
            [utc(2024, 2, 27, 12), utc(2024, 2, 28, 12), utc(2024, 2, 29, 12),
             utc(2024, 3, 1, 12), utc(2024, 3, 2, 12)],
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            next_run("bad", utc(2024, 1, 1))
        with self.assertRaises(TypeError):
            next_run("* * * * *", "2024-01-01")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
