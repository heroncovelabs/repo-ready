"""Tests for repo_ready.cron_parser_l23_a06 and schedule_verifier_l23_a06."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_a06 import (
    CronParseError,
    CronSchedule,
    fire_times_between,
    next_fire_times,
    parse_cron,
    parse_field,
)
from repo_ready.schedule_verifier_l23_a06 import (
    Job,
    MaintenanceWindow,
    simulate_schedule,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseFields(unittest.TestCase):
    def test_star_covers_full_range(self) -> None:
        self.assertEqual(parse_field("*", "minute"), frozenset(range(0, 60)))
        self.assertEqual(parse_field("*", "day_of_month"), frozenset(range(1, 32)))

    def test_ranges_lists_and_steps(self) -> None:
        self.assertEqual(parse_field("1-3,7", "hour"), frozenset({1, 2, 3, 7}))
        self.assertEqual(parse_field("*/15", "minute"), frozenset({0, 15, 30, 45}))
        self.assertEqual(parse_field("10/20", "minute"), frozenset({10, 30, 50}))
        self.assertEqual(parse_field("1-10/4", "hour"), frozenset({1, 5, 9}))

    def test_named_months_and_weekdays(self) -> None:
        self.assertEqual(parse_field("JAN-MAR", "month"), frozenset({1, 2, 3}))
        self.assertEqual(parse_field("mon,Fri", "day_of_week"), frozenset({1, 5}))

    def test_day_of_week_seven_is_sunday(self) -> None:
        self.assertEqual(parse_field("7", "day_of_week"), frozenset({0}))
        self.assertEqual(parse_field("5-7", "day_of_week"), frozenset({0, 5, 6}))

    def test_boundary_values_are_accepted(self) -> None:
        self.assertEqual(parse_field("0", "minute"), frozenset({0}))
        self.assertEqual(parse_field("59", "minute"), frozenset({59}))
        self.assertEqual(parse_field("31", "day_of_month"), frozenset({31}))
        self.assertEqual(parse_field("12", "month"), frozenset({12}))


class TestParseErrors(unittest.TestCase):
    def assertFieldError(self, text: str, field: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_field(text, field)
        self.assertEqual(ctx.exception.field, field)

    def test_out_of_range_values(self) -> None:
        self.assertFieldError("60", "minute")
        self.assertFieldError("24", "hour")
        self.assertFieldError("0", "day_of_month")
        self.assertFieldError("13", "month")
        self.assertFieldError("8", "day_of_week")

    def test_reversed_range(self) -> None:
        self.assertFieldError("5-3", "minute")

    def test_zero_step(self) -> None:
        self.assertFieldError("*/0", "minute")
        self.assertFieldError("0-10/0", "minute")

    def test_malformed_fields(self) -> None:
        self.assertFieldError("", "minute")
        self.assertFieldError("1,,2", "minute")
        self.assertFieldError("1-", "minute")
        self.assertFieldError("-5", "minute")
        self.assertFieldError("1-2-3", "minute")
        self.assertFieldError("*/", "minute")
        self.assertFieldError("/5", "minute")
        self.assertFieldError("1/2/3", "minute")
        self.assertFieldError("*/x", "minute")
        self.assertFieldError("1.5", "minute")
        self.assertFieldError("-1", "minute")

    def test_unknown_names(self) -> None:
        self.assertFieldError("funday", "day_of_week")
        self.assertFieldError("jan", "minute")

    def test_unknown_field_name_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_field("1", "second")

    def test_non_string_field_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_field(5, "minute")  # type: ignore[arg-type]

    def test_wrong_field_count(self) -> None:
        for text in ("", "* * * *", "* * * * * *"):
            with self.assertRaises(CronParseError) as ctx:
                parse_cron(text)
            self.assertIsNone(ctx.exception.field)
            self.assertIsInstance(ctx.exception, ValueError)

    def test_expression_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_cron(None)  # type: ignore[arg-type]

    def test_error_carries_expression_and_field(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("0 25 * * *")
        self.assertEqual(ctx.exception.expression, "0 25 * * *")
        self.assertEqual(ctx.exception.field, "hour")
        self.assertIn("hour", str(ctx.exception))


class TestParseCron(unittest.TestCase):
    def test_schedule_fields(self) -> None:
        schedule = parse_cron("  30 9 1,15 jan-jun mon-fri ")
        self.assertIsInstance(schedule, CronSchedule)
        self.assertEqual(schedule.expression, "30 9 1,15 jan-jun mon-fri")
        self.assertEqual(schedule.minutes, frozenset({30}))
        self.assertEqual(schedule.hours, frozenset({9}))
        self.assertEqual(schedule.days_of_month, frozenset({1, 15}))
        self.assertEqual(schedule.months, frozenset({1, 2, 3, 4, 5, 6}))
        self.assertEqual(schedule.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertTrue(schedule.dom_restricted)
        self.assertTrue(schedule.dow_restricted)

    def test_star_fields_are_unrestricted(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertFalse(schedule.dom_restricted)
        self.assertFalse(schedule.dow_restricted)

    def test_schedule_is_frozen(self) -> None:
        schedule = parse_cron("0 0 * * *")
        with self.assertRaises(AttributeError):
            schedule.minutes = frozenset()  # type: ignore[misc]


class TestFireTimes(unittest.TestCase):
    def test_next_fire_times_is_strictly_after(self) -> None:
        schedule = parse_cron("*/30 * * * *")
        fires = next_fire_times(schedule, utc(2024, 1, 1, 10, 0), 3)
        self.assertEqual(fires, [utc(2024, 1, 1, 10, 30), utc(2024, 1, 1, 11, 0), utc(2024, 1, 1, 11, 30)])

    def test_seconds_in_start_are_ignored(self) -> None:
        schedule = parse_cron("5 * * * *")
        fires = next_fire_times(schedule, utc(2024, 1, 1, 10, 5, 30), 1)
        self.assertEqual(fires, [utc(2024, 1, 1, 11, 5)])

    def test_zero_count_and_errors(self) -> None:
        schedule = parse_cron("* * * * *")
        self.assertEqual(next_fire_times(schedule, utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times(schedule, utc(2024, 1, 1), -1)
        with self.assertRaises(TypeError):
            next_fire_times(schedule, utc(2024, 1, 1), 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_fire_times("* * * * *", utc(2024, 1, 1), 1)  # type: ignore[arg-type]

    def test_naive_datetime_is_treated_as_utc(self) -> None:
        schedule = parse_cron("0 12 * * *")
        fires = next_fire_times(schedule, datetime(2024, 3, 1), 1)
        self.assertEqual(fires, [utc(2024, 3, 1, 12, 0)])

    def test_non_utc_offset_is_rejected(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(ValueError):
            next_fire_times(parse_cron("* * * * *"), datetime(2024, 1, 1, tzinfo=plus_one), 1)

    def test_leap_day_schedule_in_leap_year(self) -> None:
        schedule = parse_cron("0 0 29 2 *")
        fires = next_fire_times(schedule, utc(2024, 1, 1), 2)
        self.assertEqual(fires, [utc(2024, 2, 29), utc(2028, 2, 29)])

    def test_leap_day_skips_non_leap_century(self) -> None:
        # 2100 is not a leap year (century not divisible by 400).
        schedule = parse_cron("0 0 29 2 *")
        fires = next_fire_times(schedule, utc(2099, 1, 1), 1)
        self.assertEqual(fires, [utc(2104, 2, 29)])

    def test_day_thirty_one_skips_short_months(self) -> None:
        schedule = parse_cron("0 0 31 * *")
        fires = next_fire_times(schedule, utc(2023, 2, 1), 3)
        self.assertEqual(
            fires,
            [utc(2023, 3, 31), utc(2023, 5, 31), utc(2023, 7, 31)],
        )

    def test_impossible_schedule_returns_fewer(self) -> None:
        schedule = parse_cron("0 0 30 2 *")
        self.assertEqual(next_fire_times(schedule, utc(2024, 1, 1), 3), [])

    def test_named_weekday_fires_on_expected_dates(self) -> None:
        # 2024-01-01 was a Monday.
        schedule = parse_cron("0 9 * * fri")
        fires = next_fire_times(schedule, utc(2024, 1, 1), 2)
        self.assertEqual(fires, [utc(2024, 1, 5, 9, 0), utc(2024, 1, 12, 9, 0)])

    def test_sunday_as_zero_and_seven(self) -> None:
        for expr in ("0 0 * * 0", "0 0 * * 7", "0 0 * * sun"):
            fires = next_fire_times(parse_cron(expr), utc(2024, 1, 1), 1)
            self.assertEqual(fires, [utc(2024, 1, 7)], expr)

    def test_dom_dow_union_when_both_restricted(self) -> None:
        # 15th of the month OR any Friday; 2024-01-05 is a Friday.
        schedule = parse_cron("0 0 15 * fri")
        fires = next_fire_times(schedule, utc(2024, 1, 1), 3)
        self.assertEqual(
            fires,
            [utc(2024, 1, 5), utc(2024, 1, 12), utc(2024, 1, 15)],
        )

    def test_dom_only_restricted_uses_dom_alone(self) -> None:
        # With the weekday field unrestricted, only the 13th matches.
        schedule = parse_cron("0 0 13 * *")
        fires = next_fire_times(schedule, utc(2024, 9, 1), 1)
        self.assertEqual(fires, [utc(2024, 9, 13)])

    def test_star_dom_restricted_dow_uses_dow_only(self) -> None:
        # 2024-01-01 is a Monday, but the day-of-month field is unrestricted,
        # so only the weekday decides: the first Monday strictly after it is 01-08.
        schedule = parse_cron("0 0 * * mon")
        fires = next_fire_times(schedule, utc(2024, 1, 1), 1)
        self.assertEqual(fires, [utc(2024, 1, 8)])

    def test_fire_times_between_is_half_open(self) -> None:
        schedule = parse_cron("0 * * * *")
        fires = fire_times_between(schedule, utc(2024, 1, 1, 1, 0), utc(2024, 1, 1, 3, 0))
        self.assertEqual(fires, [utc(2024, 1, 1, 1, 0), utc(2024, 1, 1, 2, 0)])

    def test_fire_times_between_rejects_reversed_bounds(self) -> None:
        with self.assertRaises(ValueError):
            fire_times_between(parse_cron("* * * * *"), utc(2024, 1, 2), utc(2024, 1, 1))

    def test_fire_times_between_empty_window(self) -> None:
        schedule = parse_cron("0 0 * * *")
        self.assertEqual(
            fire_times_between(schedule, utc(2024, 1, 1), utc(2024, 1, 1)), []
        )


class TestSimulator(unittest.TestCase):
    def test_no_jobs_has_zero_peak(self) -> None:
        report = simulate_schedule([], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.concurrent, 0)
        self.assertIsNone(report.peak.time)
        self.assertEqual(report.peak.jobs, ())
        self.assertTrue(report.ok)

    def test_concurrency_peak_detected(self) -> None:
        jobs = [
            Job("backup", "0 2 * * *", duration_minutes=120),
            Job("report", "30 3 * * *", duration_minutes=60),
            Job("cleanup", "0 4 * * *", duration_minutes=10),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak.concurrent, 2)
        self.assertEqual(report.peak.time, utc(2024, 1, 1, 3, 30))
        self.assertEqual(report.peak.jobs, ("backup", "report"))

    def test_touching_runs_do_not_count_as_concurrent(self) -> None:
        jobs = [
            Job("a", "0 * * * *", duration_minutes=60),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 5))
        self.assertEqual(report.peak.concurrent, 1)
        self.assertEqual(len(report.runs), 5)

    def test_run_starting_before_end_is_simulated_in_full(self) -> None:
        # The 23:59 start is inside [start, end) so the run is kept, and it is
        # simulated to its full 120-minute length even though it ends after end.
        report = simulate_schedule(
            [Job("long", "59 23 * * *", duration_minutes=120)],
            utc(2024, 1, 1),
            utc(2024, 1, 1, 23, 59, 30),
        )
        self.assertEqual(len(report.runs), 1)
        self.assertEqual(report.runs[0].end, utc(2024, 1, 2, 1, 59))

    def test_maintenance_collisions(self) -> None:
        jobs = [
            Job("nightly", "0 1 * * *", duration_minutes=30),
            Job("hourly", "0 * * * *", duration_minutes=5),
        ]
        window = MaintenanceWindow(
            "db-maint", utc(2024, 1, 1, 1, 10), utc(2024, 1, 1, 2, 0)
        )
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3), [window])
        # nightly runs 01:00-01:30 and overlaps the window; hourly runs of
        # 01:00-01:05 ends before 01:10 and 02:00-02:05 starts at window end.
        collisions = [(c.window, c.job, c.run_start) for c in report.collisions]
        self.assertEqual(
            collisions, [("db-maint", "nightly", utc(2024, 1, 1, 1, 0))]
        )
        self.assertFalse(report.ok)

    def test_run_ending_exactly_at_window_start_does_not_collide(self) -> None:
        jobs = [Job("j", "0 1 * * *", duration_minutes=60)]
        window = MaintenanceWindow("w", utc(2024, 1, 1, 2, 0), utc(2024, 1, 1, 3, 0))
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2), [window])
        self.assertEqual(report.collisions, ())
        self.assertTrue(report.ok)

    def test_gap_violation_detected(self) -> None:
        jobs = [Job("sync", "0 * * * *", duration_minutes=50)]
        report = simulate_schedule(
            jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3), min_gap_minutes=15
        )
        self.assertEqual(len(report.gap_violations), 2)
        first = report.gap_violations[0]
        self.assertEqual(first.job, "sync")
        self.assertEqual(first.previous_start, utc(2024, 1, 1, 0, 0))
        self.assertEqual(first.next_start, utc(2024, 1, 1, 1, 0))
        self.assertEqual(first.gap_minutes, 10)
        self.assertFalse(report.ok)

    def test_zero_gap_never_violates_when_runs_do_not_overlap(self) -> None:
        jobs = [Job("tick", "0 * * * *", duration_minutes=60)]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 6))
        self.assertEqual(report.gap_violations, ())

    def test_overlapping_runs_of_same_job_violate_gap(self) -> None:
        jobs = [Job("slow", "*/10 * * * *", duration_minutes=25)]
        # runs 00:00-00:25, 00:10-00:35, 00:20-00:45: each consecutive pair
        # overlaps by 15 minutes, so the gap is -15.
        report = simulate_schedule(
            jobs, utc(2024, 1, 1), utc(2024, 1, 1, 0, 30), min_gap_minutes=0
        )
        self.assertEqual(
            [v.gap_minutes for v in report.gap_violations], [-15, -15]
        )

    def test_simulation_validation_errors(self) -> None:
        good = [Job("a", "* * * * *")]
        with self.assertRaises(ValueError):
            simulate_schedule(good, utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            simulate_schedule(good, utc(2024, 1, 1), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            simulate_schedule(good, utc(2024, 1, 1), utc(2024, 1, 2), min_gap_minutes=-1)
        with self.assertRaises(ValueError):
            simulate_schedule(
                [Job("a", "* * * * *", duration_minutes=0)],
                utc(2024, 1, 1),
                utc(2024, 1, 2),
            )
        with self.assertRaises(ValueError):
            simulate_schedule(
                [Job("a", "* * * * *"), Job("a", "0 * * * *")],
                utc(2024, 1, 1),
                utc(2024, 1, 2),
            )
        with self.assertRaises(ValueError):
            simulate_schedule(good, utc(2024, 1, 1), utc(2024, 1, 2), [
                MaintenanceWindow("w", utc(2024, 1, 1, 5), utc(2024, 1, 1, 4)),
            ])

    def test_invalid_cron_in_job_raises_parse_error(self) -> None:
        with self.assertRaises(CronParseError):
            simulate_schedule(
                [Job("bad", "0 0 * *")], utc(2024, 1, 1), utc(2024, 1, 2)
            )

    def test_wrong_types_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            simulate_schedule(["not-a-job"], utc(2024, 1, 1), utc(2024, 1, 2))  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            simulate_schedule([], "2024-01-01", utc(2024, 1, 2))  # type: ignore[arg-type]

    def test_naive_window_bounds_are_utc(self) -> None:
        jobs = [Job("j", "0 1 * * *", duration_minutes=10)]
        window = MaintenanceWindow("w", datetime(2024, 1, 1, 1, 5), datetime(2024, 1, 1, 2))
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2), [window])
        self.assertEqual(len(report.collisions), 1)

    def test_runs_are_sorted_and_deterministic(self) -> None:
        jobs = [Job("b", "0 * * * *"), Job("a", "0 * * * *")]
        first = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2))
        self.assertEqual([r.job for r in first.runs], ["a", "b", "a", "b"])
        second = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
