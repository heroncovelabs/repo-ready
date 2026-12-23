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
    ScheduleVerifierError,
    simulate,
)

UTC = dt.timezone.utc


def utc(*args: int) -> dt.datetime:
    return dt.datetime(*args, tzinfo=UTC)


class ParseTests(unittest.TestCase):
    def test_step_and_list_fields(self) -> None:
        sched = parse_cron("*/15 0,12 * * *")
        self.assertEqual(sched.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(sched.hours, frozenset({0, 12}))
        self.assertEqual(sched.days_of_month, frozenset(range(1, 32)))

    def test_range_with_step(self) -> None:
        sched = parse_cron("1-10/3 * * * *")
        self.assertEqual(sched.minutes, frozenset({1, 4, 7, 10}))

    def test_named_months_and_weekdays(self) -> None:
        sched = parse_cron("0 0 * JAN-MAR MON,fri")
        self.assertEqual(sched.months, frozenset({1, 2, 3}))
        self.assertEqual(sched.days_of_week, frozenset({1, 5}))

    def test_sunday_seven_maps_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_wrong_field_count(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("* * * *")
        self.assertEqual(ctx.exception.field, "expression")
        self.assertIn("expected 5 fields, found 4", ctx.exception.reason)

    def test_out_of_range_value(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("60 * * * *")
        self.assertEqual(ctx.exception.field, "minute")
        self.assertEqual(ctx.exception.to_dict()["reason"], "value 60 outside 0-59")

    def test_zero_day_of_month_rejected(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("* * 0 * *")
        self.assertEqual(ctx.exception.field, "day_of_month")

    def test_zero_step_rejected(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("*/0 * * * *")
        self.assertEqual(ctx.exception.reason, "zero step")

    def test_descending_range_rejected(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("5-1 * * * *")
        self.assertIn("descending range", ctx.exception.reason)

    def test_unknown_name_rejected(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("* * * FOO *")
        self.assertEqual(ctx.exception.field, "month")

    def test_month_name_not_valid_in_dow_field_numbers(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron("* * * * JAN")

    def test_empty_list_item_rejected(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("1,,2 * * * *")
        self.assertEqual(ctx.exception.reason, "empty list item")

    def test_malformed_step_rejected(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron("*/x * * * *")
        with self.assertRaises(CronParseError):
            parse_cron("1/2/3 * * * *")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)  # type: ignore[arg-type]


class FireTimeTests(unittest.TestCase):
    def test_daily_fire_times_cross_month_boundary(self) -> None:
        times = next_fire_times(parse_cron("0 12 * * *"), utc(2024, 1, 31, 12, 0), 3)
        self.assertEqual(times, [utc(2024, 2, 1, 12), utc(2024, 2, 2, 12), utc(2024, 2, 3, 12)])

    def test_strictly_after_and_seconds_truncated(self) -> None:
        times = next_fire_times(parse_cron("* * * * *"), utc(2024, 1, 1, 0, 0, 30), 2)
        self.assertEqual(times, [utc(2024, 1, 1, 0, 1), utc(2024, 1, 1, 0, 2)])

    def test_leap_day_schedule_skips_to_next_leap_year(self) -> None:
        sched = parse_cron("0 0 29 2 *")
        times = next_fire_times(sched, utc(2023, 3, 1), 2)
        self.assertEqual(times, [utc(2024, 2, 29), utc(2028, 2, 29)])

    def test_leap_day_with_weekday_uses_union(self) -> None:
        # Both day fields restricted: a day matches if Feb 29 OR a Monday.
        # 2024-02-01 is a Thursday, 2024-02-05 is the first Monday of February.
        times = next_fire_times(parse_cron("0 0 29 2 MON"), utc(2024, 1, 1), 2)
        self.assertEqual(times, [utc(2024, 2, 5), utc(2024, 2, 12)])

    def test_named_weekday_sunday(self) -> None:
        times = next_fire_times(parse_cron("0 9 * * SUN"), utc(2024, 1, 1), 2)
        self.assertEqual(times, [utc(2024, 1, 7, 9), utc(2024, 1, 14, 9)])

    def test_dom_and_dow_union_semantics(self) -> None:
        # Jan 2024: Fridays are 5, 12, 19; 13th is a Saturday.
        times = next_fire_times(parse_cron("0 9 13 * FRI"), utc(2024, 1, 1), 4)
        self.assertEqual(
            times,
            [utc(2024, 1, 5, 9), utc(2024, 1, 12, 9), utc(2024, 1, 13, 9), utc(2024, 1, 19, 9)],
        )

    def test_dow_unrestricted_when_dom_is_star(self) -> None:
        times = next_fire_times(parse_cron("0 0 * * MON"), utc(2024, 1, 1), 1)
        self.assertEqual(times, [utc(2024, 1, 8)])

    def test_impossible_schedule_returns_empty(self) -> None:
        self.assertEqual(next_fire_times(parse_cron("0 0 31 2 *"), utc(2024, 1, 1), 3), [])

    def test_zero_count_and_negative_count(self) -> None:
        sched = parse_cron("0 0 * * *")
        self.assertEqual(next_fire_times(sched, utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times(sched, utc(2024, 1, 1), -1)


def hourly_job(name: str, minute: int, duration: int) -> Job:
    return Job(name, parse_cron(f"{minute} * * * *"), duration)


class SimulationTests(unittest.TestCase):
    def test_overlap_peak_detected(self) -> None:
        jobs = [hourly_job("long", 0, 60), hourly_job("short", 30, 30)]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1))
        self.assertEqual(report.peak_concurrency, 2)
        self.assertEqual(report.peak_time, utc(2024, 1, 1, 0, 30))
        self.assertTrue(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [hourly_job("a", 0, 30), hourly_job("b", 30, 30)]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1))
        self.assertEqual(report.peak_concurrency, 1)
        self.assertEqual(report.peak_time, utc(2024, 1, 1, 0, 0))

    def test_empty_job_list(self) -> None:
        report = simulate([], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak_concurrency, 0)
        self.assertIsNone(report.peak_time)
        self.assertEqual(report.runs, ())
        self.assertTrue(report.ok)

    def test_horizon_end_is_exclusive(self) -> None:
        report = simulate([hourly_job("a", 0, 5)], utc(2024, 1, 1), utc(2024, 1, 1, 1))
        self.assertEqual([r.start for r in report.runs], [utc(2024, 1, 1, 0, 0)])

    def test_maintenance_collision_detected(self) -> None:
        window = MaintenanceWindow("db", utc(2024, 1, 1, 0, 20), utc(2024, 1, 1, 1, 10))
        report = simulate([hourly_job("etl", 0, 30)], utc(2024, 1, 1), utc(2024, 1, 1, 2), [window])
        self.assertEqual(len(report.collisions), 2)
        self.assertEqual(report.collisions[0].run_start, utc(2024, 1, 1, 0, 0))
        self.assertEqual(report.collisions[0].window, "db")
        self.assertEqual(report.collisions[1].run_start, utc(2024, 1, 1, 1, 0))
        self.assertFalse(report.ok)

    def test_window_touching_run_is_not_a_collision(self) -> None:
        window = MaintenanceWindow("db", utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 0, 40))
        report = simulate([hourly_job("etl", 0, 30)], utc(2024, 1, 1), utc(2024, 1, 1, 1), [window])
        self.assertEqual(report.collisions, ())
        self.assertTrue(report.ok)

    def test_min_gap_violation(self) -> None:
        jobs = [hourly_job("etl", 0, 45)]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2), min_gap_minutes=30)
        self.assertEqual(len(report.gap_violations), 1)
        gap = report.gap_violations[0]
        self.assertEqual(gap.gap_minutes, 15)
        self.assertEqual(gap.previous_end, utc(2024, 1, 1, 0, 45))
        self.assertEqual(gap.next_start, utc(2024, 1, 1, 1, 0))

    def test_min_gap_satisfied(self) -> None:
        report = simulate(
            [hourly_job("etl", 0, 45)], utc(2024, 1, 1), utc(2024, 1, 1, 2), min_gap_minutes=15
        )
        self.assertEqual(report.gap_violations, ())

    def test_to_dict_reports_collision_and_ok(self) -> None:
        window = MaintenanceWindow("db", utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 5))
        report = simulate([hourly_job("etl", 0, 10)], utc(2024, 1, 1), utc(2024, 1, 1, 1), [window])
        data = report.to_dict()
        self.assertEqual(data["run_count"], 1)
        self.assertEqual(data["peak_concurrency"], 1)
        self.assertEqual(len(data["collisions"]), 1)
        self.assertFalse(data["ok"])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ScheduleVerifierError):
            Job("", parse_cron("* * * * *"), 1)
        with self.assertRaises(ScheduleVerifierError):
            Job("x", parse_cron("* * * * *"), 0)
        with self.assertRaises(ScheduleVerifierError):
            MaintenanceWindow("w", utc(2024, 1, 1, 1), utc(2024, 1, 1, 1))
        with self.assertRaises(ScheduleVerifierError):
            simulate([], utc(2024, 1, 1), utc(2024, 1, 1))
        with self.assertRaises(ScheduleVerifierError):
            simulate([hourly_job("a", 0, 1), hourly_job("a", 5, 1)], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ScheduleVerifierError):
            simulate([], utc(2024, 1, 1), utc(2024, 1, 2), min_gap_minutes=-1)


if __name__ == "__main__":
    unittest.main()
