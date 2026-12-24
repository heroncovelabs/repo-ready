"""Tests for repo_ready.cron_parser_l23_b06 and schedule_verifier_l23_b06."""

from __future__ import annotations

import datetime as dt
import unittest

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    Job,
    MaintenanceWindow,
    ScheduleInputError,
    simulate_schedule,
)

UTC = dt.timezone.utc


def utc(*args: int) -> dt.datetime:
    return dt.datetime(*args, tzinfo=UTC)


class TestParseValid(unittest.TestCase):
    def test_star_fields_match_everything(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(len(expr.minutes), 60)
        self.assertEqual(len(expr.hours), 24)
        self.assertEqual(len(expr.doms), 31)
        self.assertEqual(len(expr.months), 12)
        self.assertEqual(expr.dows, frozenset(range(7)))
        self.assertFalse(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("0,15,30-32 */6 1-10/3 2 0")
        self.assertEqual(expr.minutes, frozenset({0, 15, 30, 31, 32}))
        self.assertEqual(expr.hours, frozenset({0, 6, 12, 18}))
        self.assertEqual(expr.doms, frozenset({1, 4, 7, 10}))
        self.assertEqual(expr.months, frozenset({2}))

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan-mar,Dec mon-fri")
        self.assertEqual(expr.months, frozenset({1, 2, 3, 12}))
        self.assertEqual(expr.dows, frozenset({1, 2, 3, 4, 5}))

    def test_sunday_seven_is_alias_for_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").dows, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * sat,sun").dows, frozenset({0, 6}))

    def test_step_from_bare_value_runs_to_top(self) -> None:
        self.assertEqual(parse_cron("5/20 * * * *").minutes, frozenset({5, 25, 45}))

    def test_boundary_values_accepted(self) -> None:
        expr = parse_cron("59 23 31 12 6")
        self.assertEqual(expr.minutes, frozenset({59}))
        self.assertEqual(expr.hours, frozenset({23}))
        self.assertEqual(expr.doms, frozenset({31}))
        self.assertEqual(expr.months, frozenset({12}))
        self.assertEqual(expr.dows, frozenset({6}))

    def test_source_is_whitespace_normalised(self) -> None:
        self.assertEqual(parse_cron("  0   4 * *  1 ").source, "0 4 * * 1")


class TestParseErrors(unittest.TestCase):
    def assertParseError(self, expression: str, field: str) -> CronParseError:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        return ctx.exception

    def test_wrong_field_count(self) -> None:
        err = self.assertParseError("* * * *", "expression")
        self.assertIn("found 4", err.reason)
        self.assertParseError("* * * * * *", "expression")
        self.assertParseError("", "expression")

    def test_out_of_range_values(self) -> None:
        self.assertParseError("60 * * * *", "minute")
        self.assertParseError("* 24 * * *", "hour")
        self.assertParseError("* * 0 * *", "dom")
        self.assertParseError("* * 32 * *", "dom")
        self.assertParseError("* * * 13 *", "month")
        self.assertParseError("* * * * 8", "dow")

    def test_reversed_range(self) -> None:
        err = self.assertParseError("5-3 * * * *", "minute")
        self.assertIn("backwards", err.reason)

    def test_zero_step_rejected(self) -> None:
        err = self.assertParseError("*/0 * * * *", "minute")
        self.assertIn("step", err.reason)
        self.assertParseError("0-10/0 * * * *", "minute")

    def test_step_larger_than_field_rejected(self) -> None:
        self.assertParseError("* */25 * * *", "hour")

    def test_malformed_tokens(self) -> None:
        self.assertParseError("abc * * * *", "minute")
        self.assertParseError("1-2-3 * * * *", "minute")
        self.assertParseError("-5 * * * *", "minute")
        self.assertParseError("5- * * * *", "minute")
        self.assertParseError("1,,2 * * * *", "minute")
        self.assertParseError("*/ * * * *", "minute")
        self.assertParseError("* * * FOO *", "month")
        self.assertParseError("* * * * MON-XYZ", "dow")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cron(None)  # type: ignore[arg-type]


class TestNextFireTimes(unittest.TestCase):
    def test_weekly_monday_schedule_from_naive_start(self) -> None:
        # 2024-01-01 is a Monday; the 04:00 run that day is still in the future.
        fires = next_fire_times("0 4 * * 1", dt.datetime(2024, 1, 1), 2)
        self.assertEqual(fires, [utc(2024, 1, 1, 4, 0), utc(2024, 1, 8, 4, 0)])

    def test_start_is_exclusive_and_seconds_are_dropped(self) -> None:
        fires = next_fire_times("*/15 * * * *", utc(2024, 1, 1, 10, 15, 42), 2)
        self.assertEqual(fires, [utc(2024, 1, 1, 10, 30), utc(2024, 1, 1, 10, 45)])

    def test_rolls_over_month_and_year_end(self) -> None:
        fires = next_fire_times("30 23 31 12 *", utc(2024, 1, 1), 1)
        self.assertEqual(fires, [utc(2024, 12, 31, 23, 30)])
        fires = next_fire_times("0 0 1 1 *", utc(2024, 12, 31, 12, 0), 1)
        self.assertEqual(fires, [utc(2025, 1, 1, 0, 0)])

    def test_leap_day_schedule_skips_non_leap_years(self) -> None:
        fires = next_fire_times("0 0 29 2 *", utc(2023, 3, 1), 2)
        self.assertEqual(fires, [utc(2024, 2, 29), utc(2028, 2, 29)])

    def test_leap_day_on_february_month_end_length(self) -> None:
        fires = next_fire_times("0 12 28-29 2 *", utc(2023, 1, 1), 3)
        self.assertEqual(
            fires,
            [utc(2023, 2, 28, 12, 0), utc(2024, 2, 28, 12, 0), utc(2024, 2, 29, 12, 0)],
        )

    def test_named_weekdays(self) -> None:
        # 2024-01-05 is a Friday.
        fires = next_fire_times("0 9 * * FRI", utc(2024, 1, 1), 2)
        self.assertEqual(fires, [utc(2024, 1, 5, 9, 0), utc(2024, 1, 12, 9, 0)])
        fires = next_fire_times("0 9 * * sun-sat", utc(2024, 1, 1), 1)
        self.assertEqual(fires, [utc(2024, 1, 1, 9, 0)])

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # Fridays (Jan 5, 12, 19...) OR the 13th (Jan 13).
        fires = next_fire_times("0 0 13 * FRI", utc(2024, 1, 1), 3)
        self.assertEqual(
            fires,
            [utc(2024, 1, 5), utc(2024, 1, 12), utc(2024, 1, 13)],
        )

    def test_dow_only_when_dom_is_star(self) -> None:
        fires = next_fire_times("0 0 * * MON", utc(2024, 1, 1), 2)
        self.assertEqual(fires, [utc(2024, 1, 8), utc(2024, 1, 15)])

    def test_zero_count_returns_empty(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])

    def test_impossible_expression_raises_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError):
            next_fire_times("0 0 30 2 *", utc(2024, 1, 1), 1)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)
        with self.assertRaises(TypeError):
            next_fire_times("* * * * *", utc(2024, 1, 1), True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            next_fire_times(
                "* * * * *",
                dt.datetime(2024, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=2))),
                1,
            )
        with self.assertRaises(CronParseError):
            next_fire_times("61 * * * *", utc(2024, 1, 1), 1)


class TestSimulateSchedule(unittest.TestCase):
    def test_concurrency_peak_detected(self) -> None:
        jobs = [
            Job("a", "0 * * * *", duration_minutes=30),
            Job("b", "10 * * * *", duration_minutes=30),
            Job("c", "20 * * * *", duration_minutes=5),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2))
        # a [0,30), b [10,40), c [20,25): peak of 3 at 00:20.
        self.assertIsNotNone(report.peak)
        self.assertEqual(report.peak.time, utc(2024, 1, 1, 0, 20))
        self.assertEqual(report.peak.concurrent, 3)
        self.assertEqual(report.peak.jobs, ("a", "b", "c"))
        self.assertEqual(len(report.runs), 6)

    def test_touching_runs_do_not_count_as_concurrent(self) -> None:
        jobs = [
            Job("a", "0 * * * *", duration_minutes=10),
            Job("b", "10 * * * *", duration_minutes=10),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1))
        self.assertEqual(report.peak.concurrent, 1)

    def test_no_runs_gives_no_peak(self) -> None:
        report = simulate_schedule(
            [Job("x", "0 0 29 2 *")], utc(2023, 3, 1), utc(2023, 4, 1)
        )
        self.assertEqual(report.runs, ())
        self.assertIsNone(report.peak)
        self.assertFalse(report.has_conflicts)

    def test_leap_day_run_in_horizon(self) -> None:
        report = simulate_schedule(
            [Job("nightly", "0 0 29 2 *", duration_minutes=5)],
            utc(2024, 1, 1),
            utc(2025, 1, 1),
        )
        self.assertEqual(len(report.runs), 1)
        self.assertEqual(report.runs[0].start, utc(2024, 2, 29))
        self.assertEqual(report.runs[0].end, utc(2024, 2, 29, 0, 5))

    def test_maintenance_collision_detected(self) -> None:
        jobs = [Job("backup", "30 2 * * *", duration_minutes=60)]
        window = MaintenanceWindow(
            "night-maint", utc(2024, 1, 1, 3, 0), utc(2024, 1, 1, 5, 0)
        )
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 3), [window])
        self.assertEqual(len(report.collisions), 1)
        collision = report.collisions[0]
        self.assertEqual(collision.window, "night-maint")
        self.assertEqual(collision.run.job, "backup")
        self.assertEqual(collision.run.start, utc(2024, 1, 1, 2, 30))
        self.assertTrue(report.has_conflicts)

    def test_window_touching_run_end_is_not_a_collision(self) -> None:
        jobs = [Job("j", "0 1 * * *", duration_minutes=60)]
        window = MaintenanceWindow("w", utc(2024, 1, 1, 2, 0), utc(2024, 1, 1, 3, 0))
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2), [window])
        self.assertEqual(report.collisions, ())

    def test_minimum_gap_violation_detected(self) -> None:
        jobs = [Job("poll", "0,5,30 * * * *")]
        report = simulate_schedule(
            jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1), min_gap_minutes=10
        )
        self.assertEqual(len(report.gap_violations), 1)
        gap = report.gap_violations[0]
        self.assertEqual(gap.job, "poll")
        self.assertEqual(gap.first, utc(2024, 1, 1, 0, 0))
        self.assertEqual(gap.second, utc(2024, 1, 1, 0, 5))
        self.assertEqual(gap.gap_minutes, 5)

    def test_gap_disabled_by_default(self) -> None:
        report = simulate_schedule(
            [Job("poll", "0,5 * * * *")], utc(2024, 1, 1), utc(2024, 1, 1, 1)
        )
        self.assertEqual(report.gap_violations, ())

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ScheduleInputError):
            simulate_schedule([Job("bad", "99 * * * *")], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ScheduleInputError):
            simulate_schedule([Job("a", "* * * * *")], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ScheduleInputError):
            simulate_schedule(
                [Job("a", "* * * * *"), Job("a", "0 * * * *")],
                utc(2024, 1, 1),
                utc(2024, 1, 2),
            )
        with self.assertRaises(ScheduleInputError):
            simulate_schedule(
                [Job("a", "* * * * *", duration_minutes=0)],
                utc(2024, 1, 1),
                utc(2024, 1, 2),
            )
        with self.assertRaises(ScheduleInputError):
            simulate_schedule(
                [Job("a", "* * * * *")],
                utc(2024, 1, 1),
                utc(2024, 1, 2),
                min_gap_minutes=-1,
            )


if __name__ == "__main__":
    unittest.main()
