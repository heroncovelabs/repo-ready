"""Tests for repo_ready.cron_parser_l23_d06 and schedule_verifier_l23_d06."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_d06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_d06 import (
    Job,
    MaintenanceWindow,
    simulate,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParsing(unittest.TestCase):
    def test_wildcards_and_lists(self) -> None:
        expr = parse_cron("*/15 0,12 1 * *")
        self.assertEqual(expr.minute, frozenset({0, 15, 30, 45}))
        self.assertEqual(expr.hour, frozenset({0, 12}))
        self.assertEqual(expr.dom, frozenset({1}))
        self.assertEqual(len(expr.month), 12)
        self.assertTrue(expr.dow_star)
        self.assertFalse(expr.dom_star)

    def test_ranges_with_steps(self) -> None:
        expr = parse_cron("1-10/3 9-17/4 * * *")
        self.assertEqual(expr.minute, frozenset({1, 4, 7, 10}))
        self.assertEqual(expr.hour, frozenset({9, 13, 17}))

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        expr = parse_cron("5/20 * * * *")
        self.assertEqual(expr.minute, frozenset({5, 25, 45}))

    def test_named_months_and_weekdays(self) -> None:
        expr = parse_cron("0 0 * JAN-MAR MON-FRI")
        self.assertEqual(expr.month, frozenset({1, 2, 3}))
        self.assertEqual(expr.dow, frozenset({1, 2, 3, 4, 5}))
        self.assertEqual(parse_cron("0 0 * dec sun").dow, frozenset({0}))

    def test_sunday_as_seven_normalises_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").dow, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").dow, frozenset({0, 5, 6}))

    def test_wrong_field_count(self) -> None:
        for text in ("", "* * * *", "* * * * * *"):
            with self.assertRaises(CronParseError) as ctx:
                parse_cron(text)
            self.assertEqual(ctx.exception.field, "expression")

    def test_out_of_range_values(self) -> None:
        bad = [
            ("60 * * * *", "minute"),
            ("* 24 * * *", "hour"),
            ("* * 0 * *", "dom"),
            ("* * 32 * *", "dom"),
            ("* * * 0 *", "month"),
            ("* * * 13 *", "month"),
            ("* * * * 8", "dow"),
        ]
        for text, field in bad:
            with self.subTest(text=text):
                with self.assertRaises(CronParseError) as ctx:
                    parse_cron(text)
                self.assertEqual(ctx.exception.field, field)

    def test_reversed_range_is_rejected(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("10-5 * * * *")
        self.assertEqual(ctx.exception.field, "minute")
        self.assertIn("reversed", ctx.exception.reason)

    def test_zero_step_is_rejected(self) -> None:
        for text in ("*/0 * * * *", "1-5/0 * * * *", "3/0 * * * *"):
            with self.subTest(text=text):
                with self.assertRaises(CronParseError):
                    parse_cron(text)

    def test_malformed_fields_are_rejected(self) -> None:
        bad = [
            "1,,2 * * * *",
            "1- * * * *",
            "-5 * * * *",
            "1-2-3 * * * *",
            "*/x * * * *",
            "a * * * *",
            "JAN * * * *",
            "* * * FOO *",
            "1.5 * * * *",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(CronParseError):
                    parse_cron(text)

    def test_error_carries_field_text_and_reason(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("* 25 * * *")
        self.assertEqual(ctx.exception.field, "hour")
        self.assertEqual(ctx.exception.text, "25")
        self.assertIn("outside", ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_expression_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cron(["* * * * *"])  # type: ignore[arg-type]


class TestNextFireTimes(unittest.TestCase):
    def test_every_minute_is_strictly_after_start(self) -> None:
        fires = next_fire_times("* * * * *", utc(2024, 1, 1, 0, 0, 30), 3)
        self.assertEqual(
            fires, [utc(2024, 1, 1, 0, 1), utc(2024, 1, 1, 0, 2), utc(2024, 1, 1, 0, 3)]
        )

    def test_daily_at_time(self) -> None:
        fires = next_fire_times("30 6 * * *", utc(2024, 3, 1, 7, 0), 2)
        self.assertEqual(fires, [utc(2024, 3, 2, 6, 30), utc(2024, 3, 3, 6, 30)])

    def test_leap_day_schedule_fires_on_feb_29(self) -> None:
        fires = next_fire_times("0 12 29 2 *", utc(2023, 1, 1), 2)
        self.assertEqual(fires, [utc(2024, 2, 29, 12, 0), utc(2028, 2, 29, 12, 0)])

    def test_impossible_schedule_returns_fewer(self) -> None:
        self.assertEqual(next_fire_times("0 0 31 2 *", utc(2024, 1, 1), 3), [])

    def test_named_weekday_fires_on_monday(self) -> None:
        # 2024-01-01 is a Monday.
        fires = next_fire_times("0 9 * * MON", utc(2024, 1, 1), 2)
        self.assertEqual(fires, [utc(2024, 1, 1, 9, 0), utc(2024, 1, 8, 9, 0)])

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # Day 13 OR Friday, January 2024: Fridays are 5, 12, 19, 26.
        fires = next_fire_times("0 0 13 1 FRI", utc(2024, 1, 1), 5)
        days = [fire.day for fire in fires]
        self.assertEqual(days, [5, 12, 13, 19, 26])

    def test_dom_restricts_alone_when_dow_is_star(self) -> None:
        fires = next_fire_times("0 0 15 * *", utc(2024, 1, 1), 2)
        self.assertEqual([fire.day for fire in fires], [15, 15])
        self.assertEqual([fire.month for fire in fires], [1, 2])

    def test_month_lengths_are_respected(self) -> None:
        # 31st only exists in 31-day months.
        fires = next_fire_times("0 0 31 * *", utc(2024, 1, 1), 4)
        self.assertEqual(
            [(f.month, f.day) for f in fires], [(1, 31), (3, 31), (5, 31), (7, 31)]
        )

    def test_zero_count_and_invalid_inputs(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)
        with self.assertRaises(TypeError):
            next_fire_times("* * * * *", utc(2024, 1, 1), 1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", datetime(2024, 1, 1), 1)
        with self.assertRaises(CronParseError):
            next_fire_times("bad", utc(2024, 1, 1), 1)

    def test_deterministic(self) -> None:
        first = next_fire_times("*/7 */5 * * MON,WED", utc(2024, 2, 27), 20)
        self.assertEqual(first, next_fire_times("*/7 */5 * * MON,WED", utc(2024, 2, 27), 20))


class TestSimulation(unittest.TestCase):
    def test_concurrency_peak_detection(self) -> None:
        # a: 00:00-00:30, b: 00:10-00:20 (both start at minute 0 / 10).
        jobs = [
            Job("a", "0 0 * * *", timedelta(minutes=30)),
            Job("b", "10 0 * * *", timedelta(minutes=10)),
        ]
        report = simulate(jobs, [], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak_concurrency, 2)
        self.assertEqual(report.peak_at, utc(2024, 1, 1, 0, 10))
        self.assertEqual(len(report.runs), 2)
        self.assertTrue(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job("a", "0 0 * * *", timedelta(minutes=10)),
            Job("b", "10 0 * * *", timedelta(minutes=10)),
        ]
        report = simulate(jobs, [], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak_concurrency, 1)

    def test_empty_schedule(self) -> None:
        report = simulate([], [], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak_concurrency, 0)
        self.assertIsNone(report.peak_at)
        self.assertEqual(report.runs, ())
        self.assertTrue(report.ok)

    def test_maintenance_collision(self) -> None:
        jobs = [Job("backup", "30 1 * * *", timedelta(minutes=45))]
        window = MaintenanceWindow("nightly", utc(2024, 1, 1, 2, 0), utc(2024, 1, 1, 3, 0))
        report = simulate(jobs, [window], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(len(report.collisions), 1)
        collision = report.collisions[0]
        self.assertEqual(collision.job, "backup")
        self.assertEqual(collision.window, "nightly")
        self.assertEqual(collision.run_start, utc(2024, 1, 1, 1, 30))
        self.assertEqual(collision.run_end, utc(2024, 1, 1, 2, 15))
        self.assertFalse(report.ok)

    def test_run_ending_at_window_start_is_not_a_collision(self) -> None:
        jobs = [Job("j", "0 1 * * *", timedelta(hours=1))]
        window = MaintenanceWindow("w", utc(2024, 1, 1, 2, 0), utc(2024, 1, 1, 3, 0))
        report = simulate(jobs, [window], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.collisions, ())

    def test_minimum_gap_violation(self) -> None:
        # Runs at 00:00 and 00:20 each last 15 minutes: gap is 5 minutes.
        jobs = [Job("tick", "*/20 * * * *", timedelta(minutes=15), timedelta(minutes=10))]
        # Horizon ends at 00:30 so only the 00:00 and 00:20 runs fall inside it.
        report = simulate(jobs, [], utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 30))
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "tick")
        self.assertEqual(violation.first_end, utc(2024, 1, 1, 0, 15))
        self.assertEqual(violation.second_start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(violation.gap, timedelta(minutes=5))
        self.assertEqual(violation.min_gap, timedelta(minutes=10))

    def test_gap_exactly_at_minimum_is_allowed(self) -> None:
        jobs = [Job("tick", "*/20 * * * *", timedelta(minutes=10), timedelta(minutes=10))]
        report = simulate(jobs, [], utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 45))
        self.assertEqual(report.gap_violations, ())

    def test_invalid_simulation_inputs(self) -> None:
        good = [Job("a", "* * * * *", timedelta(minutes=1))]
        with self.assertRaises(ValueError):
            simulate(good, [], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            simulate([Job("a", "* * * * *", timedelta(0))], [], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            simulate(good + good, [], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            simulate(good, [], datetime(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(TypeError):
            simulate(good, [], "2024-01-01", utc(2024, 1, 2))  # type: ignore[arg-type]
        bad_window = MaintenanceWindow("w", utc(2024, 1, 1, 5), utc(2024, 1, 1, 4))
        with self.assertRaises(ValueError):
            simulate(good, [bad_window], utc(2024, 1, 1), utc(2024, 1, 2))


if __name__ == "__main__":
    unittest.main()
