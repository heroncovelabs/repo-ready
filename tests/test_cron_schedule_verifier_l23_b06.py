import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    Job,
    MaintenanceWindow,
    Run,
    simulate_schedule,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParser(unittest.TestCase):
    def test_wildcard_expands_full_range(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.minutes, frozenset(range(60)))
        self.assertEqual(expr.hours, frozenset(range(24)))
        self.assertEqual(expr.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(expr.months, frozenset(range(1, 13)))
        self.assertEqual(expr.days_of_week, frozenset(range(7)))
        self.assertFalse(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 0-12/6 1,15,20-22 * *")
        self.assertEqual(expr.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(expr.hours, frozenset({0, 6, 12}))
        self.assertEqual(expr.days_of_month, frozenset({1, 15, 20, 21, 22}))
        self.assertTrue(expr.dom_restricted)

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan,Jul-SEP mon-fri")
        self.assertEqual(expr.months, frozenset({1, 7, 8, 9}))
        self.assertEqual(expr.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({5, 6, 0}))
        self.assertEqual(parse_cron("0 0 * * SUN").days_of_week, frozenset({0}))

    def test_extra_whitespace_is_allowed(self) -> None:
        self.assertEqual(parse_cron("  5   4 * * *  ").minutes, frozenset({5}))


class TestInvalidSyntax(unittest.TestCase):
    def assert_parse_error(self, expression: str, field: str, reason_fragment: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason_fragment, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_wrong_field_count(self) -> None:
        self.assert_parse_error("* * * *", "expression", "expected 5 fields")
        self.assert_parse_error("* * * * * *", "expression", "expected 5 fields")
        self.assert_parse_error("", "expression", "expected 5 fields")

    def test_out_of_bounds_values(self) -> None:
        self.assert_parse_error("60 * * * *", "minute", "outside 0-59")
        self.assert_parse_error("* 24 * * *", "hour", "outside 0-23")
        self.assert_parse_error("* * 0 * *", "day_of_month", "outside 1-31")
        self.assert_parse_error("* * * 13 *", "month", "outside 1-12")
        self.assert_parse_error("* * * * 8", "day_of_week", "outside 0-7")

    def test_reversed_range(self) -> None:
        self.assert_parse_error("30-10 * * * *", "minute", "reversed range")
        self.assert_parse_error("* * * * FRI-MON", "day_of_week", "reversed range")

    def test_zero_step(self) -> None:
        self.assert_parse_error("*/0 * * * *", "minute", "step must be positive")
        self.assert_parse_error("* 1-5/0 * * *", "hour", "step must be positive")

    def test_malformed_fields(self) -> None:
        self.assert_parse_error("a * * * *", "minute", "invalid value")
        self.assert_parse_error("1,,2 * * * *", "minute", "empty list item")
        self.assert_parse_error("*/x * * * *", "minute", "invalid step")
        self.assert_parse_error("5/2 * * * *", "minute", "step requires")
        self.assert_parse_error("* * * FOO *", "month", "invalid value")
        self.assert_parse_error("* * * * MONDAY", "day_of_week", "invalid value")
        self.assert_parse_error("-5 * * * *", "minute", "invalid value")
        self.assert_parse_error("* * JAN * *", "day_of_month", "invalid value")

    def test_non_string_expression(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)  # type: ignore[arg-type]


class TestFireTimes(unittest.TestCase):
    def test_leap_day_schedule(self) -> None:
        fires = next_fire_times("0 12 29 2 *", utc(2023, 1, 1), 3)
        self.assertEqual(fires, [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)])

    def test_leap_day_skips_non_leap_century(self) -> None:
        self.assertEqual(next_fire_times("0 0 29 2 *", utc(2097, 1, 1), 1), [utc(2104, 2, 29)])

    def test_month_lengths_skip_short_months(self) -> None:
        fires = next_fire_times("0 0 31 * *", utc(2025, 1, 1), 5)
        self.assertEqual(
            fires,
            [utc(2025, 1, 31), utc(2025, 3, 31), utc(2025, 5, 31), utc(2025, 7, 31), utc(2025, 8, 31)],
        )

    def test_impossible_date_never_fires(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("0 0 30 2 *", utc(2025, 1, 1), 1)

    def test_named_weekdays(self) -> None:
        # 2025-01-03 is a Friday.
        fires = next_fire_times("30 9 * * MON-FRI", utc(2025, 1, 3, 10), 3)
        self.assertEqual(fires, [utc(2025, 1, 6, 9, 30), utc(2025, 1, 7, 9, 30), utc(2025, 1, 8, 9, 30)])
        sundays = next_fire_times("0 0 * * sun", utc(2025, 1, 1), 2)
        self.assertEqual(sundays, [utc(2025, 1, 5), utc(2025, 1, 12)])
        self.assertEqual(next_fire_times("0 0 * * 7", utc(2025, 1, 1), 2), sundays)

    def test_dom_dow_union_when_both_restricted(self) -> None:
        fires = next_fire_times("0 0 13 * FRI", utc(2025, 1, 1), 4)
        self.assertEqual(fires, [utc(2025, 1, 3), utc(2025, 1, 10), utc(2025, 1, 13), utc(2025, 1, 17)])

    def test_dom_dow_intersection_when_one_is_wildcard(self) -> None:
        fires = next_fire_times("0 0 13 * */1", utc(2025, 1, 1), 2)
        self.assertEqual(fires, [utc(2025, 1, 13), utc(2025, 2, 13)])

    def test_named_months_cross_year(self) -> None:
        fires = next_fire_times("0 6 1 JAN,JUL *", utc(2025, 3, 1), 3)
        self.assertEqual(fires, [utc(2025, 7, 1, 6), utc(2026, 1, 1, 6), utc(2026, 7, 1, 6)])

    def test_strictly_after_and_minute_aligned(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2025, 1, 1, 0, 0, 30), 1), [utc(2025, 1, 1, 0, 1)])
        self.assertEqual(next_fire_times("0 * * * *", utc(2025, 1, 1, 0, 0), 1), [utc(2025, 1, 1, 1)])

    def test_year_rollover(self) -> None:
        self.assertEqual(next_fire_times("59 23 31 12 *", utc(2025, 12, 31, 23, 59), 1), [utc(2026, 12, 31, 23, 59)])

    def test_naive_and_offset_inputs_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        aware = next_fire_times("0 0 * * *", datetime(2025, 1, 1, 1, 0, tzinfo=plus_two), 1)
        self.assertEqual(aware, [utc(2025, 1, 1)])
        self.assertEqual(next_fire_times("0 0 * * *", datetime(2025, 1, 1, 1), 1), [utc(2025, 1, 2)])

    def test_deterministic_and_accepts_parsed_expression(self) -> None:
        expr = parse_cron("*/7 3 * * *")
        self.assertEqual(next_fire_times(expr, utc(2025, 1, 1), 20), next_fire_times(expr.source, utc(2025, 1, 1), 20))

    def test_zero_and_negative_counts(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2025, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2025, 1, 1), -1)

    def test_iter_fire_times_is_half_open(self) -> None:
        fires = list(iter_fire_times("0 * * * *", utc(2025, 1, 1, 0), utc(2025, 1, 1, 3)))
        self.assertEqual(fires, [utc(2025, 1, 1, 0), utc(2025, 1, 1, 1), utc(2025, 1, 1, 2)])

    def test_matches(self) -> None:
        expr = parse_cron("0 12 29 2 *")
        self.assertTrue(expr.matches(utc(2024, 2, 29, 12, 0, 45)))
        self.assertFalse(expr.matches(utc(2024, 2, 29, 12, 1)))


START = utc(2025, 1, 1)
END = utc(2025, 1, 1, 2)


class TestScheduleSimulator(unittest.TestCase):
    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 * * * *", 30),
            Job("reindex", "15 * * * *", 30),
            Job("report", "20 * * * *", 5),
        ]
        report = simulate_schedule(jobs, START, END, max_concurrency=2)
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(report.peak_at, utc(2025, 1, 1, 0, 20))
        self.assertEqual(report.peak_jobs, ("backup", "reindex", "report"))
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.runs), 6)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        report = simulate_schedule([Job("hourly", "0 * * * *", 60)], START, END, max_concurrency=1)
        self.assertEqual(report.peak_concurrency, 1)
        self.assertFalse(report.concurrency_exceeded)
        self.assertTrue(report.ok)

    def test_job_order_does_not_change_report(self) -> None:
        jobs = [Job("b", "*/20 * * * *", 25), Job("a", "*/30 * * * *", 10, min_gap_minutes=25)]
        self.assertEqual(simulate_schedule(jobs, START, END), simulate_schedule(jobs[::-1], START, END))

    def test_maintenance_window_collisions(self) -> None:
        window = MaintenanceWindow("patching", utc(2025, 1, 1, 1), utc(2025, 1, 1, 1, 30))
        jobs = [
            Job("overlapping", "45 0 * * *", 20),
            Job("adjacent", "40 0 * * *", 20),
            Job("after", "30 1 * * *", 10),
        ]
        report = simulate_schedule(jobs, START, END, windows=[window])
        self.assertEqual(len(report.collisions), 1)
        collision = report.collisions[0]
        self.assertEqual(collision.window, "patching")
        self.assertEqual(collision.run, Run(utc(2025, 1, 1, 0, 45), utc(2025, 1, 1, 1, 5), "overlapping"))
        self.assertFalse(report.ok)

    def test_run_inside_window_collides(self) -> None:
        window = MaintenanceWindow("freeze", utc(2025, 1, 1, 0), utc(2025, 1, 1, 2))
        report = simulate_schedule([Job("tick", "*/30 * * * *", 1)], START, END, windows=[window])
        self.assertEqual(len(report.collisions), 4)

    def test_minimum_gap_violations(self) -> None:
        report = simulate_schedule([Job("sync", "*/10 0 * * *", 8, min_gap_minutes=5)], START, END)
        self.assertEqual(len(report.gap_violations), 5)
        first = report.gap_violations[0]
        self.assertEqual(first.job, "sync")
        self.assertEqual(first.gap_minutes, 2)
        self.assertEqual(first.required_minutes, 5)
        self.assertEqual(first.previous.start, utc(2025, 1, 1, 0, 0))
        self.assertEqual(first.following.start, utc(2025, 1, 1, 0, 10))

    def test_self_overlap_is_negative_gap(self) -> None:
        report = simulate_schedule([Job("slow", "0 * * * *", 90)], START, END)
        self.assertEqual([v.gap_minutes for v in report.gap_violations], [-30])
        self.assertEqual(report.peak_concurrency, 2)

    def test_gap_satisfied(self) -> None:
        report = simulate_schedule([Job("sync", "*/10 * * * *", 5, min_gap_minutes=5)], START, END)
        self.assertEqual(report.gap_violations, ())

    def test_empty_schedule(self) -> None:
        report = simulate_schedule([Job("leap", "0 0 29 2 *", 5)], START, END)
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak_concurrency, 0)
        self.assertIsNone(report.peak_at)
        self.assertTrue(report.ok)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            simulate_schedule([Job("bad", "61 * * * *", 5)], START, END)
        with self.assertRaises(ValueError):
            simulate_schedule([Job("a", "* * * * *", 1), Job("a", "* * * * *", 1)], START, END)
        with self.assertRaises(ValueError):
            simulate_schedule([], END, START)
        with self.assertRaises(ValueError):
            simulate_schedule([], START, END, max_concurrency=0)
        with self.assertRaises(ValueError):
            Job("zero", "* * * * *", 0)
        with self.assertRaises(ValueError):
            Job("gap", "* * * * *", 1, min_gap_minutes=-1)
        with self.assertRaises(ValueError):
            MaintenanceWindow("backwards", END, START)


if __name__ == "__main__":
    unittest.main()
