import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_cron_next_089 import (
    MAX_EXPRESSION_LENGTH,
    MAX_FIRE_TIMES,
    CronSchedule,
    cron_fire_times,
    cron_next,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_returns_frozen_schedule(self) -> None:
        sched = parse_cron("0 12 * * *")
        self.assertIsInstance(sched, CronSchedule)
        self.assertEqual(sched.minutes, frozenset({0}))
        self.assertEqual(sched.hours, frozenset({12}))
        self.assertEqual(len(sched.days_of_month), 31)
        self.assertEqual(len(sched.months), 12)
        self.assertEqual(sched.days_of_week, frozenset(range(7)))
        self.assertFalse(sched.dom_restricted)
        self.assertFalse(sched.dow_restricted)
        with self.assertRaises(AttributeError):
            sched.minutes = frozenset()  # type: ignore[misc]

    def test_list_and_range_and_step(self) -> None:
        sched = parse_cron("0,15,30 1-3 */10 2-4/2 1-5")
        self.assertEqual(sched.minutes, frozenset({0, 15, 30}))
        self.assertEqual(sched.hours, frozenset({1, 2, 3}))
        self.assertEqual(sched.days_of_month, frozenset({1, 11, 21, 31}))
        self.assertEqual(sched.months, frozenset({2, 4}))
        self.assertEqual(sched.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_value_with_step_runs_to_field_max(self) -> None:
        sched = parse_cron("5/20 * * * *")
        self.assertEqual(sched.minutes, frozenset({5, 25, 45}))

    def test_star_step(self) -> None:
        self.assertEqual(parse_cron("*/15 * * * *").minutes, frozenset({0, 15, 30, 45}))

    def test_names_case_insensitive(self) -> None:
        sched = parse_cron("0 0 * JAN-mar,Dec MON-fri")
        self.assertEqual(sched.months, frozenset({1, 2, 3, 12}))
        self.assertEqual(sched.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_dow_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * sun").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_restriction_flags(self) -> None:
        sched = parse_cron("0 0 1 * 1")
        self.assertTrue(sched.dom_restricted)
        self.assertTrue(sched.dow_restricted)
        self.assertTrue(parse_cron("0 0 */2 * *").dom_restricted is False)
        self.assertFalse(parse_cron("0 0 */2 * *").dom_restricted)
        self.assertTrue(parse_cron("0 0 * * 1-5").dow_restricted)

    def test_boundary_values_accepted(self) -> None:
        sched = parse_cron("59 23 31 12 6")
        self.assertEqual(sched.minutes, frozenset({59}))
        self.assertEqual(sched.hours, frozenset({23}))
        self.assertEqual(sched.days_of_month, frozenset({31}))
        self.assertEqual(sched.months, frozenset({12}))
        self.assertEqual(sched.days_of_week, frozenset({6}))
        self.assertEqual(parse_cron("0 0 1 1 0").days_of_week, frozenset({0}))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"0 0 * * *", 5, ["0", "0", "*", "*", "*"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_cron(value)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("")

    def test_rejects_wrong_field_count(self) -> None:
        for expr in ("* * * *", "* * * * * *", "0 0 * * * *"):
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    parse_cron(expr)

    def test_rejects_extra_whitespace(self) -> None:
        for expr in (" 0 0 * * *", "0 0 * * * ", "0  0 * * *", "0\t0 * * *", "0 0 * *\n*"):
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    parse_cron(expr)

    def test_rejects_too_long(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("*" * (MAX_EXPRESSION_LENGTH + 1))

    def test_rejects_out_of_range(self) -> None:
        bad = [
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "9999 * * * *",
            "* * * 1-13 *",
        ]
        for expr in bad:
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    parse_cron(expr)

    def test_rejects_reversed_range(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("5-1 * * * *")

    def test_rejects_bad_step(self) -> None:
        for expr in ("*/0 * * * *", "*/60 * * * *", "0-10/0 * * * *", "*/x * * * *"):
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    parse_cron(expr)

    def test_rejects_malformed_items(self) -> None:
        bad = [
            "*-5 * * * *",
            "1- * * * *",
            "-1 * * * *",
            "1,,2 * * * *",
            "1,2, * * * *",
            "a * * * *",
            "+1 * * * *",
            "1.5 * * * *",
            "0x1 * * * *",
            "00000 * * * *",
            "jan * * * *",
            "* * * foo *",
            "* * * * mond",
            "1/2/3 * * * *",
        ]
        for expr in bad:
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    parse_cron(expr)

    def test_rejects_non_ascii_digits(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("\u0661 * * * *")


class TestCronNext(unittest.TestCase):
    def test_strictly_after(self) -> None:
        # Exactly on a fire time -> next one, not the same one.
        self.assertEqual(cron_next("0 12 * * *", utc(2024, 1, 1, 12, 0)), utc(2024, 1, 2, 12, 0))

    def test_seconds_truncated_before_search(self) -> None:
        self.assertEqual(cron_next("0 12 * * *", utc(2024, 1, 1, 11, 59, 30)), utc(2024, 1, 1, 12, 0))

    def test_every_minute(self) -> None:
        self.assertEqual(cron_next("* * * * *", utc(2024, 1, 1, 0, 0, 1)), utc(2024, 1, 1, 0, 1))

    def test_result_is_utc_and_zeroed(self) -> None:
        result = cron_next("* * * * *", utc(2024, 1, 1, 0, 0, 33, 5))
        self.assertEqual(result, utc(2024, 1, 1, 0, 1))
        self.assertEqual(result.utcoffset(), timedelta(0))
        self.assertEqual(result.second, 0)
        self.assertEqual(result.microsecond, 0)

    def test_aware_non_utc_input_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        after = datetime(2024, 1, 1, 14, 0, tzinfo=plus_two)  # 12:00 UTC
        self.assertEqual(cron_next("0 13 * * *", after), utc(2024, 1, 1, 13, 0))

    def test_hour_rollover_to_next_day(self) -> None:
        self.assertEqual(cron_next("30 2 * * *", utc(2024, 1, 1, 3, 0)), utc(2024, 1, 2, 2, 30))

    def test_year_rollover(self) -> None:
        self.assertEqual(cron_next("0 0 1 1 *", utc(2024, 1, 1, 0, 0)), utc(2025, 1, 1, 0, 0))

    def test_month_skip(self) -> None:
        self.assertEqual(cron_next("0 0 1 6 *", utc(2024, 1, 15, 0, 0)), utc(2024, 6, 1, 0, 0))

    def test_leap_day(self) -> None:
        self.assertEqual(cron_next("0 0 29 2 *", utc(2024, 3, 1)), utc(2028, 2, 29))
        self.assertEqual(cron_next("0 0 29 2 *", utc(2095, 3, 1)), utc(2096, 2, 29))

    def test_impossible_date_raises(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("0 0 30 2 *", utc(2024, 1, 1))

    def test_dom_or_dow_when_both_restricted(self) -> None:
        # 13th of the month OR any Friday. 2024-03-01 is a Friday.
        self.assertEqual(cron_next("0 0 13 * 5", utc(2024, 3, 1)), utc(2024, 3, 8))
        self.assertEqual(cron_next("0 0 13 * 5", utc(2024, 3, 8)), utc(2024, 3, 13))

    def test_dom_only_when_dow_star(self) -> None:
        self.assertEqual(cron_next("0 0 13 * *", utc(2024, 3, 1)), utc(2024, 3, 13))

    def test_dow_only_when_dom_star(self) -> None:
        # 2024-03-03 is a Sunday.
        self.assertEqual(cron_next("0 0 * * 0", utc(2024, 3, 1)), utc(2024, 3, 3))
        self.assertEqual(cron_next("0 0 * * 7", utc(2024, 3, 1)), utc(2024, 3, 3))

    def test_dow_star_step_counts_as_unrestricted(self) -> None:
        # dow "*/2" starts with '*' so the OR rule does not apply; the day must
        # match dom AND the even-weekday step. 2024-03-15 is a Friday, so the
        # first match is 2024-06-15 (a Saturday).
        self.assertEqual(cron_next("0 0 15 * */2", utc(2024, 3, 1)), utc(2024, 6, 15))

    def test_star_dom_with_dow_names(self) -> None:
        self.assertEqual(cron_next("0 9 * * mon", utc(2024, 3, 1)), utc(2024, 3, 4, 9, 0))

    def test_weekend_range(self) -> None:
        # 2024-03-02 is a Saturday.
        self.assertEqual(cron_next("0 0 * * 6-7", utc(2024, 3, 1)), utc(2024, 3, 2))

    def test_minute_list(self) -> None:
        self.assertEqual(cron_next("10,40 * * * *", utc(2024, 1, 1, 0, 10)), utc(2024, 1, 1, 0, 40))

    def test_end_of_year_boundary(self) -> None:
        self.assertEqual(cron_next("59 23 31 12 *", utc(2024, 12, 31, 23, 58)), utc(2024, 12, 31, 23, 59))

    def test_accepts_precompiled_schedule(self) -> None:
        sched = parse_cron("0 6 * * *")
        self.assertEqual(cron_next(sched, utc(2024, 1, 1)), utc(2024, 1, 1, 6, 0))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("* * * * *", datetime(2024, 1, 1))

    def test_rejects_non_datetime(self) -> None:
        for value in ("2024-01-01", 0, None, timedelta(0)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    cron_next("* * * * *", value)  # type: ignore[arg-type]

    def test_rejects_bad_expression_type(self) -> None:
        with self.assertRaises(TypeError):
            cron_next(None, utc(2024, 1, 1))  # type: ignore[arg-type]

    def test_rejects_bad_expression_value(self) -> None:
        with self.assertRaises(ValueError):
            cron_next("61 * * * *", utc(2024, 1, 1))

    def test_max_datetime_overflow_is_value_error(self) -> None:
        after = datetime(9999, 12, 31, 23, 59, tzinfo=UTC)
        with self.assertRaises(ValueError):
            cron_next("0 0 1 1 *", after)


class TestCronFireTimes(unittest.TestCase):
    def test_sequence_strictly_increasing(self) -> None:
        times = cron_fire_times("0 */6 * * *", utc(2024, 1, 1), 5)
        self.assertEqual(
            times,
            [
                utc(2024, 1, 1, 6),
                utc(2024, 1, 1, 12),
                utc(2024, 1, 1, 18),
                utc(2024, 1, 2, 0),
                utc(2024, 1, 2, 6),
            ],
        )
        self.assertEqual(times, sorted(times))
        self.assertEqual(len(set(times)), len(times))

    def test_zero_count_is_empty(self) -> None:
        self.assertEqual(cron_fire_times("* * * * *", utc(2024, 1, 1), 0), [])

    def test_deterministic(self) -> None:
        a = cron_fire_times("15 3 */7 * 1", utc(2024, 1, 1), 20)
        b = cron_fire_times("15 3 */7 * 1", utc(2024, 1, 1), 20)
        self.assertEqual(a, b)

    def test_matches_repeated_cron_next(self) -> None:
        expr = "*/20 9-10 * * mon,wed"
        after = utc(2024, 2, 27, 10, 30)
        seq = cron_fire_times(expr, after, 6)
        prev = after
        for item in seq:
            self.assertEqual(cron_next(expr, prev), item)
            prev = item

    def test_count_bounds(self) -> None:
        self.assertEqual(len(cron_fire_times("* * * * *", utc(2024, 1, 1), MAX_FIRE_TIMES)), MAX_FIRE_TIMES)
        for count in (-1, MAX_FIRE_TIMES + 1):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    cron_fire_times("* * * * *", utc(2024, 1, 1), count)

    def test_count_must_be_plain_int(self) -> None:
        for count in (True, False, 1.0, "1", None):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    cron_fire_times("* * * * *", utc(2024, 1, 1), count)  # type: ignore[arg-type]

    def test_naive_and_bad_after_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cron_fire_times("* * * * *", datetime(2024, 1, 1), 1)
        with self.assertRaises(TypeError):
            cron_fire_times("* * * * *", "2024-01-01", 1)  # type: ignore[arg-type]

    def test_impossible_schedule_raises(self) -> None:
        with self.assertRaises(ValueError):
            cron_fire_times("0 0 31 2 *", utc(2024, 1, 1), 1)


if __name__ == "__main__":
    unittest.main()
