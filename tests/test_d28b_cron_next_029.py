import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_029 import (
    MAX_FIRES,
    CronError,
    CronSchedule,
    next_fire,
    next_fires,
    parse_cron,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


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
        schedule = parse_cron("30,0,15,0 9-17/4 1,15 */3 1-5")
        self.assertEqual(schedule.minutes, (0, 15, 30))
        self.assertEqual(schedule.hours, (9, 13, 17))
        self.assertEqual(schedule.days_of_month, (1, 15))
        self.assertEqual(schedule.months, (1, 4, 7, 10))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(schedule.dom_restricted)
        self.assertTrue(schedule.dow_restricted)

    def test_start_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, (50, 55))

    def test_boundary_values(self) -> None:
        schedule = parse_cron("59 23 31 12 7")
        self.assertEqual(schedule.minutes, (59,))
        self.assertEqual(schedule.hours, (23,))
        self.assertEqual(schedule.days_of_month, (31,))
        self.assertEqual(schedule.months, (12,))
        self.assertEqual(schedule.days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 1 1 0").days_of_week, (0,))

    def test_sunday_as_zero_and_seven_collapse(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 0,7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * JAN-mar Mon-FRI")
        self.assertEqual(schedule.months, (1, 2, 3))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))

    def test_whitespace_is_normalised(self) -> None:
        schedule = parse_cron("  0\t12  *  * *\n")
        self.assertEqual(schedule.expression, "0 12 * * *")
        self.assertEqual(schedule, parse_cron("0 12 * * *"))

    def test_star_step_is_not_restricted(self) -> None:
        schedule = parse_cron("0 0 */2 * */2")
        self.assertFalse(schedule.dom_restricted)
        self.assertFalse(schedule.dow_restricted)

    def test_returns_frozen_dataclass(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        with self.assertRaises(AttributeError):
            schedule.minutes = (1,)  # type: ignore[misc]

    def test_cron_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CronError, ValueError))

    def test_empty_expression(self) -> None:
        for expression in ("", "   ", "\t\n"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "empty"):
                    parse_cron(expression)

    def test_wrong_field_count(self) -> None:
        for expression in ("* * * *", "* * * * * *", "*"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "expected 5 fields"):
                    parse_cron(expression)

    def test_non_string_expression(self) -> None:
        with self.assertRaises(CronError):
            parse_cron(None)  # type: ignore[arg-type]

    def test_out_of_range_values(self) -> None:
        for expression in (
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
        ):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "out of range"):
                    parse_cron(expression)

    def test_malformed_fields(self) -> None:
        for expression in (
            "a * * * *",
            "1, * * * *",
            ",1 * * * *",
            "1-* * * * *",
            "-1 * * * *",
            "1- * * * *",
            "1-2-3 * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "*/x * * * *",
            "1/2/3 * * * *",
            "+1 * * * *",
            "١ * * * *",
            "* * * jan-dex *",
            "* * * * mon-fry",
            "* * * mon * ",
            "* * * * jan",
            "5-1 * * * *",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(CronError):
                    parse_cron(expression)

    def test_impossible_date_is_rejected(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *", "0 0 30,31 feb *"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CronError, "never fire"):
                    parse_cron(expression)

    def test_impossible_dom_with_restricted_dow_is_allowed(self) -> None:
        # Day-of-month OR day-of-week semantics make this satisfiable.
        parse_cron("0 0 30 2 mon")


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", utc(2024, 1, 1, 0, 0)), utc(2024, 1, 1, 0, 1))

    def test_seconds_are_truncated(self) -> None:
        after = utc(2024, 1, 1, 0, 0, 59, 999999)
        self.assertEqual(next_fire("* * * * *", after), utc(2024, 1, 1, 0, 1))

    def test_result_is_utc_with_zero_seconds(self) -> None:
        result = next_fire("*/7 * * * *", utc(2024, 5, 5, 5, 5, 5))
        self.assertEqual(result.tzinfo, timezone.utc)
        self.assertEqual((result.second, result.microsecond), (0, 0))

    def test_hourly_and_daily(self) -> None:
        self.assertEqual(next_fire("0 * * * *", utc(2024, 1, 1, 10, 30)), utc(2024, 1, 1, 11, 0))
        self.assertEqual(next_fire("30 9 * * *", utc(2024, 1, 1, 9, 30)), utc(2024, 1, 2, 9, 30))
        self.assertEqual(next_fire("30 9 * * *", utc(2024, 1, 1, 9, 29)), utc(2024, 1, 1, 9, 30))

    def test_rollover_to_next_year(self) -> None:
        self.assertEqual(next_fire("0 0 1 1 *", utc(2024, 12, 31, 23, 59)), utc(2025, 1, 1, 0, 0))
        self.assertEqual(next_fire("59 23 31 12 *", utc(2024, 12, 31, 23, 59)), utc(2025, 12, 31, 23, 59))

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29))

    def test_leap_day_across_skipped_century(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_day_31_skips_short_months(self) -> None:
        self.assertEqual(next_fire("0 0 31 * *", utc(2024, 4, 1)), utc(2024, 5, 31))

    def test_day_of_week(self) -> None:
        # 2024-01-01 is a Monday.
        self.assertEqual(next_fire("0 12 * * fri", utc(2024, 1, 1)), utc(2024, 1, 5, 12, 0))
        self.assertEqual(next_fire("0 0 * * 0", utc(2024, 1, 1)), utc(2024, 1, 7))
        self.assertEqual(next_fire("0 0 * * 7", utc(2024, 1, 1)), utc(2024, 1, 7))

    def test_dom_or_dow_when_both_restricted(self) -> None:
        # The 13th or any Friday: Friday 2024-01-05 comes first.
        self.assertEqual(next_fire("0 0 13 * 5", utc(2024, 1, 1)), utc(2024, 1, 5))
        # After Friday Jan 12 comes the 13th (a Saturday), then Friday Jan 19.
        self.assertEqual(next_fire("0 0 13 * 5", utc(2024, 1, 6)), utc(2024, 1, 12))
        self.assertEqual(next_fire("0 0 13 * 5", utc(2024, 1, 12)), utc(2024, 1, 13))

    def test_dom_and_dow_when_one_is_wildcard_step(self) -> None:
        # dow "*/2" is unrestricted-style, so both must match (AND semantics).
        # 2024-01-01 Monday (1) is odd; first even weekday on/after Jan 2 is Tue (2).
        self.assertEqual(next_fire("0 0 1-31 * */2", utc(2024, 1, 1)), utc(2024, 1, 2))

    def test_month_restriction(self) -> None:
        self.assertEqual(next_fire("15 6 * jun *", utc(2024, 1, 1)), utc(2024, 6, 1, 6, 15))

    def test_non_utc_input_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2024, 1, 1, 1, 30, tzinfo=plus_two)  # 2023-12-31 23:30 UTC
        self.assertEqual(next_fire("0 0 * * *", after), utc(2024, 1, 1, 0, 0))

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/15 * * * *")
        self.assertEqual(next_fire(schedule, utc(2024, 1, 1, 0, 14)), utc(2024, 1, 1, 0, 15))

    def test_result_matches_schedule(self) -> None:
        schedule = parse_cron("5,35 */6 1-7 * mon")
        result = next_fire(schedule, utc(2024, 2, 10))
        self.assertTrue(schedule.matches(result))

    def test_satisfiable_only_via_dow(self) -> None:
        # Feb 30 never exists; fires on Mondays in February instead.
        self.assertEqual(next_fire("0 0 30 2 mon", utc(2024, 1, 1)), utc(2024, 2, 5))

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaisesRegex(CronError, "timezone-aware"):
            next_fire("* * * * *", datetime(2024, 1, 1))

    def test_non_datetime_rejected(self) -> None:
        with self.assertRaises(CronError):
            next_fire("* * * * *", "2024-01-01")  # type: ignore[arg-type]

    def test_invalid_expression_rejected(self) -> None:
        with self.assertRaises(CronError):
            next_fire("bad", utc(2024, 1, 1))

    def test_end_of_representable_range(self) -> None:
        with self.assertRaises(CronError):
            next_fire("* * * * *", datetime.max.replace(tzinfo=timezone.utc))
        with self.assertRaises(CronError):
            next_fire("0 0 1 1 *", utc(9999, 6, 1))


class TestNextFires(unittest.TestCase):
    def test_sequence_is_ascending_and_deterministic(self) -> None:
        after = utc(2024, 1, 1, 23, 50)
        first = next_fires("*/20 * * * *", after, 4)
        self.assertEqual(
            first,
            [
                utc(2024, 1, 2, 0, 0),
                utc(2024, 1, 2, 0, 20),
                utc(2024, 1, 2, 0, 40),
                utc(2024, 1, 2, 1, 0),
            ],
        )
        self.assertEqual(first, sorted(first))
        self.assertEqual(first, next_fires("*/20 * * * *", after, 4))

    def test_weekdays_sequence(self) -> None:
        # Friday 2024-01-05 -> next weekdays skip the weekend.
        fires = next_fires("0 9 * * mon-fri", utc(2024, 1, 5, 9, 0), 3)
        self.assertEqual(fires, [utc(2024, 1, 8, 9), utc(2024, 1, 9, 9), utc(2024, 1, 10, 9)])

    def test_zero_count_returns_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", utc(2024, 1, 1), 0), [])

    def test_zero_count_still_validates_inputs(self) -> None:
        with self.assertRaises(CronError):
            next_fires("", utc(2024, 1, 1), 0)
        with self.assertRaises(CronError):
            next_fires("* * * * *", datetime(2024, 1, 1), 0)

    def test_invalid_count(self) -> None:
        for count in (-1, MAX_FIRES + 1, 1.5, True, "3"):
            with self.subTest(count=count):
                with self.assertRaises(CronError):
                    next_fires("* * * * *", utc(2024, 1, 1), count)  # type: ignore[arg-type]

    def test_max_count_allowed(self) -> None:
        fires = next_fires("* * * * *", utc(2024, 1, 1), MAX_FIRES)
        self.assertEqual(len(fires), MAX_FIRES)
        self.assertEqual(fires[-1], utc(2024, 1, 1) + timedelta(minutes=MAX_FIRES))


if __name__ == "__main__":
    unittest.main()
