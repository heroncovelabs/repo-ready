"""Tests for repo_ready.cron_parser_l23_c06 and repo_ready.schedule_verifier_l23_c06."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_c06 import (
    Job,
    MaintenanceWindow,
    simulate_schedule,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_star_fields_cover_full_ranges(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.minute, tuple(range(60)))
        self.assertEqual(expr.hour, tuple(range(24)))
        self.assertEqual(expr.dom, tuple(range(1, 32)))
        self.assertEqual(expr.month, tuple(range(1, 13)))
        self.assertEqual(expr.dow, (0, 1, 2, 3, 4, 5, 6))
        self.assertFalse(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_steps_and_ranges(self) -> None:
        expr = parse_cron("*/15 9-11 1-7/3 */4 *")
        self.assertEqual(expr.minute, (0, 15, 30, 45))
        self.assertEqual(expr.hour, (9, 10, 11))
        self.assertEqual(expr.dom, (1, 4, 7))
        self.assertEqual(expr.month, (1, 5, 9))

    def test_lists_and_single_value_with_step(self) -> None:
        expr = parse_cron("5,10-12,30/20 0 1 1 1")
        self.assertEqual(expr.minute, (5, 10, 11, 12, 30, 50))

    def test_named_months_and_weekdays(self) -> None:
        expr = parse_cron("0 0 * jan-mar,DEC mon,Fri")
        self.assertEqual(expr.month, (1, 2, 3, 12))
        self.assertEqual(expr.dow, (1, 5))
        self.assertTrue(expr.dow_restricted)
        self.assertFalse(expr.dom_restricted)

    def test_sunday_is_zero_or_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").dow, (0,))
        self.assertEqual(parse_cron("0 0 * * sun").dow, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").dow, (0, 5, 6))

    def test_dow_star_step(self) -> None:
        self.assertEqual(parse_cron("0 0 * * */2").dow, (0, 2, 4, 6))

    def test_extra_whitespace_is_tolerated(self) -> None:
        self.assertEqual(parse_cron("  0\t12 * *  mon ").hour, (12,))

    def test_invalid_field_count(self) -> None:
        for text in ("", "* * * *", "* * * * * *"):
            with self.assertRaises(CronParseError) as ctx:
                parse_cron(text)
            self.assertEqual(ctx.exception.field, "expression")

    def test_out_of_range_values(self) -> None:
        bad = ["60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *", "* * * 13 *",
               "* * * 0 *", "* * * * 8"]
        for text in bad:
            with self.assertRaises(CronParseError, msg=text) as ctx:
                parse_cron(text)
            self.assertIn("outside", ctx.exception.reason)

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("5-3 * * * *")
        self.assertEqual(ctx.exception.field, "minute")
        self.assertIn("start after end", ctx.exception.reason)

    def test_zero_step_rejected(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("*/0 * * * *")
        self.assertIn("greater than zero", ctx.exception.reason)

    def test_malformed_tokens_rejected(self) -> None:
        bad = ["1-2-3 * * * *", "-5 * * * *", "5- * * * *", "a * * * *",
               "*/x * * * *", "1,,2 * * * *", ", * * * *", "*/-1 * * * *",
               "jan * * * *", "* * * funday *"]
        for text in bad:
            with self.assertRaises(CronParseError, msg=text):
                parse_cron(text)

    def test_error_is_value_error_subclass(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("x * * * *")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cron(None)  # type: ignore[arg-type]


class TestNextFireTimes(unittest.TestCase):
    def test_every_minute_is_strictly_after_start(self) -> None:
        times = next_fire_times("* * * * *", utc(2024, 1, 1, 10, 0), 3)
        self.assertEqual(
            times,
            [utc(2024, 1, 1, 10, 1), utc(2024, 1, 1, 10, 2), utc(2024, 1, 1, 10, 3)],
        )

    def test_seconds_in_start_are_truncated(self) -> None:
        start = datetime(2024, 1, 1, 10, 0, 30, tzinfo=UTC)
        self.assertEqual(next_fire_times("0 * * * *", start, 1), [utc(2024, 1, 1, 11, 0)])

    def test_naive_start_treated_as_utc(self) -> None:
        times = next_fire_times("30 6 * * *", datetime(2024, 3, 1), 1)
        self.assertEqual(times, [utc(2024, 3, 1, 6, 30)])

    def test_leap_day_schedule(self) -> None:
        times = next_fire_times("0 12 29 2 *", utc(2024, 1, 1), 2)
        self.assertEqual(times, [utc(2024, 2, 29, 12, 0), utc(2028, 2, 29, 12, 0)])

    def test_feb_29_skips_non_leap_century(self) -> None:
        times = next_fire_times("0 0 29 2 *", utc(2096, 1, 1), 1)
        self.assertEqual(times, [utc(2096, 2, 29, 0, 0)])

    def test_month_length_end_of_month(self) -> None:
        times = next_fire_times("0 0 31 * *", utc(2024, 2, 1), 3)
        self.assertEqual(
            times,
            [utc(2024, 3, 31, 0, 0), utc(2024, 5, 31, 0, 0), utc(2024, 7, 31, 0, 0)],
        )

    def test_named_weekday_friday(self) -> None:
        # 2024-01-05 is a Friday.
        times = next_fire_times("0 9 * * FRI", utc(2024, 1, 1), 2)
        self.assertEqual(times, [utc(2024, 1, 5, 9, 0), utc(2024, 1, 12, 9, 0)])

    def test_sunday_zero_and_seven_agree(self) -> None:
        a = next_fire_times("0 0 * * 0", utc(2024, 1, 1), 3)
        b = next_fire_times("0 0 * * 7", utc(2024, 1, 1), 3)
        self.assertEqual(a, b)
        self.assertEqual(a[0], utc(2024, 1, 7, 0, 0))

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # Day 13 OR Friday: 2024-01-05 (Fri) comes before 2024-01-13.
        times = next_fire_times("0 0 13 * FRI", utc(2024, 1, 1), 3)
        self.assertEqual(
            times,
            [utc(2024, 1, 5, 0, 0), utc(2024, 1, 12, 0, 0), utc(2024, 1, 13, 0, 0)],
        )

    def test_dom_restricted_dow_star_uses_dom_only(self) -> None:
        times = next_fire_times("0 0 15 * *", utc(2024, 1, 1), 1)
        self.assertEqual(times, [utc(2024, 1, 15, 0, 0)])

    def test_zero_count_returns_empty(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])

    def test_negative_or_bad_count(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)
        with self.assertRaises(TypeError):
            next_fire_times("* * * * *", utc(2024, 1, 1), 1.0)  # type: ignore[arg-type]

    def test_non_utc_offset_rejected(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", datetime(2024, 1, 1, tzinfo=plus_two), 1)

    def test_impossible_expression_hits_horizon(self) -> None:
        # Feb 31 never exists; the search must fail rather than loop forever.
        with self.assertRaises(ValueError):
            next_fire_times("0 0 31 2 *", utc(2024, 1, 1), 1)


class TestScheduleSimulator(unittest.TestCase):
    def test_single_job_runs_listed_in_order(self) -> None:
        report = simulate_schedule(
            [Job("backup", "0 * * * *")], utc(2024, 1, 1), utc(2024, 1, 1, 3, 0)
        )
        self.assertEqual([run.start for run in report.runs],
                         [utc(2024, 1, 1, 0), utc(2024, 1, 1, 1), utc(2024, 1, 1, 2)])
        self.assertEqual(report.peak_concurrency, 1)
        self.assertEqual(report.peak_time, utc(2024, 1, 1, 0))
        self.assertFalse(report.has_conflicts)

    def test_window_is_half_open(self) -> None:
        report = simulate_schedule(
            [Job("tick", "* * * * *")], utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 3)
        )
        self.assertEqual(len(report.runs), 3)

    def test_empty_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_schedule([], utc(2024, 1, 1), utc(2024, 1, 1))

    def test_no_jobs_gives_empty_report(self) -> None:
        report = simulate_schedule([], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak_concurrency, 0)
        self.assertIsNone(report.peak_time)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("a", "0 10 * * *", duration=30),
            Job("b", "15 10 * * *", duration=30),
            Job("c", "20 10 * * *", duration=5),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(report.peak_time, utc(2024, 1, 1, 10, 20))

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job("a", "0 10 * * *", duration=15),
            Job("b", "15 10 * * *", duration=15),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak_concurrency, 1)

    def test_maintenance_collision_detected(self) -> None:
        jobs = [Job("nightly", "30 1 * * *", duration=20)]
        window = MaintenanceWindow("db-upgrade", utc(2024, 1, 1, 1, 45), utc(2024, 1, 1, 3))
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2), [window])
        self.assertEqual(len(report.maintenance_collisions), 1)
        collision = report.maintenance_collisions[0]
        self.assertEqual(collision.job, "nightly")
        self.assertEqual(collision.run_start, utc(2024, 1, 1, 1, 30))
        self.assertEqual(collision.window, "db-upgrade")
        self.assertTrue(report.has_conflicts)

    def test_run_ending_exactly_at_window_start_is_clear(self) -> None:
        jobs = [Job("j", "0 1 * * *", duration=30)]
        window = MaintenanceWindow("m", utc(2024, 1, 1, 1, 30), utc(2024, 1, 1, 2))
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2), [window])
        self.assertEqual(report.maintenance_collisions, ())

    def test_gap_violation_detected(self) -> None:
        jobs = [Job("poll", "0,5,30 * * * *")]
        report = simulate_schedule(
            jobs, utc(2024, 1, 1, 0), utc(2024, 1, 1, 1), min_gap=10
        )
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "poll")
        self.assertEqual(violation.first, utc(2024, 1, 1, 0, 0))
        self.assertEqual(violation.second, utc(2024, 1, 1, 0, 5))
        self.assertEqual(violation.gap_minutes, 5)

    def test_gap_equal_to_minimum_is_fine(self) -> None:
        report = simulate_schedule(
            [Job("p", "0,10 * * * *")], utc(2024, 1, 1, 0), utc(2024, 1, 1, 1), min_gap=10
        )
        self.assertEqual(report.gap_violations, ())

    def test_gaps_are_per_job(self) -> None:
        jobs = [Job("x", "0 * * * *"), Job("y", "5 * * * *")]
        report = simulate_schedule(jobs, utc(2024, 1, 1, 0), utc(2024, 1, 1, 3), min_gap=30)
        self.assertEqual(report.gap_violations, ())

    def test_leap_day_job_in_simulation(self) -> None:
        report = simulate_schedule(
            [Job("leap", "0 0 29 2 *")], utc(2024, 1, 1), utc(2025, 1, 1)
        )
        self.assertEqual([run.start for run in report.runs], [utc(2024, 2, 29)])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Job("", "* * * * *")
        with self.assertRaises(ValueError):
            Job("j", "* * * * *", duration=0)
        with self.assertRaises(ValueError):
            MaintenanceWindow("m", utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            simulate_schedule([], utc(2024, 1, 1), utc(2024, 1, 2), min_gap=-1)
        with self.assertRaises(CronParseError):
            simulate_schedule([Job("bad", "99 * * * *")], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(TypeError):
            simulate_schedule(["not-a-job"], utc(2024, 1, 1), utc(2024, 1, 2))  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
