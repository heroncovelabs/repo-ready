import unittest
from dataclasses import FrozenInstanceError
from datetime import UTC, date, datetime, timedelta, timezone

from repo_ready.d28b_cron_next_099 import CronSchedule, next_fire, next_fires, parse_cron

START = datetime(2026, 12, 19, 10, 30, tzinfo=UTC)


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

    def test_lists_ranges_and_steps(self) -> None:
        schedule = parse_cron("*/15 9-17/4 1,15,31 2-4 1-5")
        self.assertEqual(schedule.minutes, (0, 15, 30, 45))
        self.assertEqual(schedule.hours, (9, 13, 17))
        self.assertEqual(schedule.days_of_month, (1, 15, 31))
        self.assertEqual(schedule.months, (2, 3, 4))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(schedule.day_of_month_restricted)
        self.assertTrue(schedule.day_of_week_restricted)

    def test_start_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/3 * * * *").minutes, (50, 53, 56, 59))

    def test_values_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(parse_cron("30,5,5,0-10/5 * * * *").minutes, (0, 5, 10, 30))

    def test_names_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
        self.assertEqual(schedule.months, (1, 3, 4, 5))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))
        self.assertEqual(parse_cron("0 0 * OCT/2 *").months, (10, 12))

    def test_sunday_alias_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_boundary_values(self) -> None:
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

    def test_empty_and_wrong_field_count_raise(self) -> None:
        for bad in ("", "   ", "* * * *", "* * * * * *", "@daily"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_out_of_range_values_raise(self) -> None:
        for bad in ("60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *", "* * * 0 *", "* * * 13 *", "* * * * 8"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_malformed_tokens_raise(self) -> None:
        for bad in (
            "a * * * *",
            "-1 * * * *",
            "+1 * * * *",
            "1, * * * *",
            ",1 * * * *",
            "5-1 * * * *",
            "1- * * * *",
            "1-2-3 * * * *",
            "*/0 * * * *",
            "*/ * * * *",
            "/5 * * * *",
            "*-5 * * * *",
            "1.5 * * * *",
            "² * * * *",
            "* * * * MON/TUE",
            "* * * * JAN",
            "* * * MON * ",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_impossible_dates_raise(self) -> None:
        for bad in ("0 0 30 2 *", "0 0 31 4,6,9,11 *", "0 0 30,31 FEB *"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 5, ["*"] * 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_cron(bad)  # type: ignore[arg-type]


class TestMatches(unittest.TestCase):
    def test_matches_minute_and_day(self) -> None:
        schedule = parse_cron("30 10 19 12 *")
        self.assertTrue(schedule.matches(START))
        self.assertFalse(schedule.matches(START + timedelta(minutes=1)))

    def test_matches_converts_to_utc(self) -> None:
        schedule = parse_cron("30 10 * * *")
        self.assertTrue(schedule.matches(datetime(2026, 12, 19, 12, 30, tzinfo=timezone(timedelta(hours=2)))))

    def test_day_fields_or_when_both_restricted(self) -> None:
        schedule = parse_cron("0 0 1 * MON")
        self.assertTrue(schedule.matches_day(date(2026, 12, 1)))  # Tuesday, day 1
        self.assertTrue(schedule.matches_day(date(2026, 12, 7)))  # Monday
        self.assertFalse(schedule.matches_day(date(2026, 12, 8)))

    def test_day_fields_and_when_one_is_wildcard(self) -> None:
        self.assertFalse(parse_cron("0 0 */2 * MON").matches_day(date(2026, 12, 8)))
        self.assertTrue(parse_cron("0 0 */2 * MON").matches_day(date(2026, 12, 7)))


class TestNextFire(unittest.TestCase):
    def test_every_minute_is_strictly_after(self) -> None:
        self.assertEqual(next_fire("* * * * *", START), utc(2026, 12, 19, 10, 31))

    def test_seconds_are_truncated(self) -> None:
        after = START.replace(second=59, microsecond=999999)
        self.assertEqual(next_fire("* * * * *", after), utc(2026, 12, 19, 10, 31))

    def test_later_same_hour_and_day(self) -> None:
        self.assertEqual(next_fire("45 * * * *", START), utc(2026, 12, 19, 10, 45))
        self.assertEqual(next_fire("15 * * * *", START), utc(2026, 12, 19, 11, 15))
        self.assertEqual(next_fire("0 9 * * *", START), utc(2026, 12, 20, 9, 0))

    def test_rolls_over_month_and_year(self) -> None:
        self.assertEqual(next_fire("0 0 1 * *", START), utc(2027, 1, 1, 0, 0))
        self.assertEqual(next_fire("59 23 31 12 *", utc(2026, 12, 31, 23, 59)), utc(2027, 12, 31, 23, 59))

    def test_skips_months_without_the_day(self) -> None:
        self.assertEqual(next_fire("0 0 31 * *", utc(2027, 1, 31, 0, 0)), utc(2027, 3, 31, 0, 0))

    def test_leap_day(self) -> None:
        self.assertEqual(next_fire("0 0 29 2 *", START), utc(2028, 2, 29, 0, 0))
        self.assertEqual(next_fire("0 0 29 2 *", utc(2096, 3, 1)), utc(2104, 2, 29, 0, 0))

    def test_day_of_week(self) -> None:
        # 2026-12-19 is a Saturday.
        self.assertEqual(next_fire("0 9 * * MON-FRI", START), utc(2026, 12, 21, 9, 0))
        self.assertEqual(next_fire("0 9 * * 0", START), utc(2026, 12, 20, 9, 0))
        self.assertEqual(next_fire("0 9 * * 7", START), utc(2026, 12, 20, 9, 0))

    def test_day_of_month_or_day_of_week(self) -> None:
        self.assertEqual(next_fire("0 0 25 * SUN", START), utc(2026, 12, 20, 0, 0))
        self.assertEqual(next_fire("0 0 13 * FRI", utc(2027, 1, 1)), utc(2027, 1, 8, 0, 0))

    def test_non_utc_input_returns_utc(self) -> None:
        after = datetime(2026, 12, 19, 5, 30, tzinfo=timezone(timedelta(hours=-5)))
        fire = next_fire("0 11 * * *", after)
        self.assertEqual(fire, utc(2026, 12, 19, 11, 0))
        self.assertIs(fire.tzinfo, UTC)

    def test_accepts_parsed_schedule(self) -> None:
        schedule = parse_cron("*/10 * * * *")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(next_fire(schedule, START), utc(2026, 12, 19, 10, 40))

    def test_deterministic(self) -> None:
        self.assertEqual(next_fire("7 3 * * 2", START), next_fire("7 3 * * 2", START))

    def test_naive_datetime_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("* * * * *", datetime(2026, 12, 19))

    def test_non_datetime_raises(self) -> None:
        for bad in (date(2026, 12, 19), "2026-12-19T00:00:00Z", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_fire("* * * * *", bad)  # type: ignore[arg-type]

    def test_invalid_expression_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("61 * * * *", START)

    def test_past_maximum_datetime_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fire("0 0 1 1 *", utc(9999, 6, 1))


class TestNextFires(unittest.TestCase):
    def test_returns_ascending_sequence(self) -> None:
        self.assertEqual(
            next_fires("0 */6 * * *", START, 4),
            [utc(2026, 12, 19, 12), utc(2026, 12, 19, 18), utc(2026, 12, 20, 0), utc(2026, 12, 20, 6)],
        )

    def test_zero_count_is_empty(self) -> None:
        self.assertEqual(next_fires("* * * * *", START, 0), [])

    def test_invalid_count_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_fires("* * * * *", START, -1)
        for bad in (1.0, True, "2"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_fires("* * * * *", START, bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
