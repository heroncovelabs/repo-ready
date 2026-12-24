import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import CronParseError, parse_cron
from repo_ready.schedule_verifier_l23_b06 import (
    Job,
    MaintenanceWindow,
    ScheduleError,
    simulate_schedule,
)


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_wildcards_cover_full_ranges(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.minutes, frozenset(range(60)))
        self.assertEqual(expr.hours, frozenset(range(24)))
        self.assertEqual(expr.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(expr.months, frozenset(range(1, 13)))
        self.assertEqual(expr.days_of_week, frozenset(range(7)))
        self.assertFalse(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(expr.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(expr.hours, frozenset({9, 13, 17}))
        self.assertEqual(expr.days_of_month, frozenset({1, 15, 20, 21, 22}))

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, frozenset({50, 55}))

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan-MAR,Dec mon-FRI")
        self.assertEqual(expr.months, frozenset({1, 2, 3, 12}))
        self.assertEqual(expr.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_day_of_week_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({5, 6, 0}))
        self.assertEqual(parse_cron("0 0 * * SUN").days_of_week, frozenset({0}))

    def test_restriction_flags_follow_leading_star(self) -> None:
        expr = parse_cron("0 0 */2 * MON")
        self.assertFalse(expr.dom_restricted)
        self.assertTrue(expr.dow_restricted)


class TestParseErrors(unittest.TestCase):
    def assert_error(self, expression, field, reason_fragment):
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason_fragment, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", "expression", "expected 5 fields, got 4")
        self.assert_error("* * * * * *", "expression", "expected 5 fields, got 6")
        self.assert_error("@daily", "expression", "expected 5 fields")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "outside 0-59")
        self.assert_error("* 24 * * *", "hour", "outside 0-23")
        self.assert_error("* * 0 * *", "day_of_month", "outside 1-31")
        self.assert_error("* * * 13 *", "month", "outside 1-12")
        self.assert_error("* * * * 8", "day_of_week", "outside 0-7")

    def test_inverted_range(self) -> None:
        error = self.assert_error("* 17-9 * * *", "hour", "range start 17 exceeds end 9")
        self.assertEqual(error.value, "17-9")
        self.assert_error("* * * * FRI-MON", "day_of_week", "range start 5 exceeds end 1")

    def test_zero_and_malformed_steps(self) -> None:
        self.assert_error("*/0 * * * *", "minute", "greater than zero")
        self.assert_error("* */ * * *", "hour", "not a positive integer")
        self.assert_error("* * * */-1 *", "month", "not a positive integer")

    def test_malformed_values(self) -> None:
        self.assert_error("1,,2 * * * *", "minute", "empty list element")
        self.assert_error("* * * FOO *", "month", "invalid value 'FOO'")
        self.assert_error("* * * * MONDAY", "day_of_week", "invalid value")
        self.assert_error("* * * MON *", "month", "invalid value 'MON'")
        self.assert_error("1-2-3 * * * *", "minute", "invalid value '2-3'")
        self.assert_error("* * 1- * *", "day_of_month", "invalid value ''")
        self.assert_error("１ * * * *", "minute", "invalid value")

    def test_impossible_day_of_month(self) -> None:
        self.assert_error("0 0 30,31 FEB *", "day_of_month", "never occurs")
        self.assert_error("0 0 31 APR,JUN *", "day_of_month", "never occurs")

    def test_impossible_day_allowed_when_weekday_unions(self) -> None:
        expr = parse_cron("0 0 30 FEB MON")
        self.assertEqual(
            expr.next_fire_times(utc(2025, 1, 1), 2),
            [utc(2025, 2, 3), utc(2025, 2, 10)],
        )


class TestFireTimes(unittest.TestCase):
    def test_next_times_are_strictly_after_start(self) -> None:
        expr = parse_cron("*/20 * * * *")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 1, 1, 10, 20), 3),
            [utc(2024, 1, 1, 10, 40), utc(2024, 1, 1, 11, 0), utc(2024, 1, 1, 11, 20)],
        )

    def test_seconds_round_up_to_next_minute(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 1, 1, 0, 0, 30), 1), [utc(2024, 1, 1, 0, 1)]
        )

    def test_inclusive_iteration_yields_aligned_start(self) -> None:
        expr = parse_cron("0 * * * *")
        first = next(expr.iter_fire_times(utc(2024, 1, 1, 5), inclusive=True))
        self.assertEqual(first, utc(2024, 1, 1, 5))

    def test_naive_and_offset_datetimes_are_utc(self) -> None:
        expr = parse_cron("0 12 * * *")
        offset = timezone(timedelta(hours=5))
        self.assertEqual(expr.next_fire_times(datetime(2024, 1, 1), 1), [utc(2024, 1, 1, 12)])
        self.assertEqual(
            expr.next_fire_times(datetime(2024, 1, 1, 17, 30, tzinfo=offset), 1),
            [utc(2024, 1, 2, 12)],
        )

    def test_leap_day_schedule_skips_non_leap_years(self) -> None:
        expr = parse_cron("30 6 29 FEB *")
        self.assertEqual(
            expr.next_fire_times(utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 6, 30), utc(2028, 2, 29, 6, 30), utc(2032, 2, 29, 6, 30)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        expr = parse_cron("0 0 29 2 *")
        self.assertEqual(expr.next_fire_times(utc(2097, 1, 1), 1), [utc(2104, 2, 29)])

    def test_day_31_skips_short_months(self) -> None:
        expr = parse_cron("0 0 31 * *")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 1, 31), 3),
            [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31)],
        )

    def test_year_rollover(self) -> None:
        expr = parse_cron("59 23 31 DEC *")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 12, 31, 23, 59), 1), [utc(2025, 12, 31, 23, 59)]
        )

    def test_named_weekdays(self) -> None:
        expr = parse_cron("0 9 * * MON,WED,FRI")
        times = expr.next_fire_times(utc(2024, 7, 1), 4)  # 2024-07-01 is a Monday
        self.assertEqual(
            times,
            [utc(2024, 7, 1, 9), utc(2024, 7, 3, 9), utc(2024, 7, 5, 9), utc(2024, 7, 8, 9)],
        )
        self.assertEqual({t.strftime("%a") for t in times}, {"Mon", "Wed", "Fri"})

    def test_dom_and_dow_restricted_use_union(self) -> None:
        expr = parse_cron("0 0 13 * FRI")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 9, 1), 4),
            [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)],
        )
        self.assertTrue(expr.matches(utc(2024, 10, 13)))  # a Sunday, matched by dom

    def test_starred_dom_with_step_uses_intersection(self) -> None:
        expr = parse_cron("0 0 */10 * MON")
        # Days 1, 11, 21, 31 that are also Mondays.
        self.assertEqual(
            expr.next_fire_times(utc(2023, 12, 31), 3),
            [utc(2024, 1, 1), utc(2024, 3, 11), utc(2024, 4, 1)],
        )

    def test_iteration_is_deterministic(self) -> None:
        expr = parse_cron("5,35 */6 1-7 * SAT")
        start = utc(2024, 2, 1)
        self.assertEqual(expr.next_fire_times(start, 50), expr.next_fire_times(start, 50))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("* * * * *").next_fire_times(utc(2024, 1, 1), -1)
        self.assertEqual(parse_cron("* * * * *").next_fire_times(utc(2024, 1, 1), 0), [])


class TestScheduleSimulation(unittest.TestCase):
    start = utc(2024, 7, 1)
    end = utc(2024, 7, 2)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 2 * * *", timedelta(hours=2)),
            Job("reindex", "30 2 * * *", timedelta(hours=1)),
            Job("report", "0 3 * * *", timedelta(minutes=10)),
        ]
        report = simulate_schedule(jobs, self.start, self.end, max_concurrency=2)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2024, 7, 1, 3))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job("a", "0 1 * * *", timedelta(hours=1)),
            Job("b", "0 2 * * *", timedelta(hours=1)),
        ]
        report = simulate_schedule(jobs, self.start, self.end, max_concurrency=1)
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, utc(2024, 7, 1, 1))
        self.assertTrue(report.ok)

    def test_self_overlap_counts_toward_peak(self) -> None:
        job = Job("slow", "*/10 * * * *", timedelta(minutes=25))
        report = simulate_schedule([job], self.start, utc(2024, 7, 1, 1))
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.jobs, ("slow", "slow", "slow"))

    def test_empty_simulation(self) -> None:
        job = Job("yearly", "0 0 1 JAN *", timedelta(minutes=5))
        report = simulate_schedule([job], self.start, self.end)
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.at)
        self.assertTrue(report.ok)

    def test_runs_respect_half_open_horizon(self) -> None:
        job = Job("hourly", "0 * * * *", timedelta(minutes=5))
        report = simulate_schedule([job], self.start, self.end)
        self.assertEqual(len(report.runs), 24)
        self.assertEqual(report.runs[0].start, self.start)
        self.assertEqual(report.runs[-1].start, utc(2024, 7, 1, 23))

    def test_maintenance_collisions(self) -> None:
        jobs = [
            Job("backup", "0 1 * * *", timedelta(minutes=90)),
            Job("cleanup", "0 4 * * *", timedelta(minutes=30)),
            Job("report", "0 3 * * *", timedelta(minutes=30)),
        ]
        window = MaintenanceWindow("db-upgrade", utc(2024, 7, 1, 2), utc(2024, 7, 1, 4))
        report = simulate_schedule(jobs, self.start, self.end, windows=[window])
        self.assertEqual(
            [(c.run.job, c.window.name) for c in report.collisions],
            [("backup", "db-upgrade"), ("report", "db-upgrade")],
        )
        self.assertFalse(report.ok)

    def test_run_touching_window_edge_does_not_collide(self) -> None:
        job = Job("edge", "0 1 * * *", timedelta(hours=1))
        window = MaintenanceWindow("w", utc(2024, 7, 1, 2), utc(2024, 7, 1, 3))
        report = simulate_schedule([job], self.start, self.end, windows=[window])
        self.assertEqual(report.collisions, ())

    def test_minimum_gap_violations(self) -> None:
        job = Job("sync", "0,40 * * * *", timedelta(minutes=15), min_gap=timedelta(minutes=10))
        report = simulate_schedule([job], self.start, utc(2024, 7, 1, 2))
        gaps = [(v.previous.start, v.following.start, v.gap) for v in report.gap_violations]
        # Runs at 00:00, 00:40, 01:00 and 01:40; only 00:40 -> 01:00 is too close.
        self.assertEqual(
            gaps, [(utc(2024, 7, 1, 0, 40), utc(2024, 7, 1, 1), timedelta(minutes=5))]
        )
        self.assertEqual(report.gap_violations[0].required, timedelta(minutes=10))
        self.assertFalse(report.ok)

    def test_report_is_independent_of_input_order(self) -> None:
        jobs = [
            Job("a", "*/7 * * * *", timedelta(minutes=9)),
            Job("b", "*/5 * * * *", timedelta(minutes=4), min_gap=timedelta(minutes=2)),
        ]
        windows = [
            MaintenanceWindow("w1", utc(2024, 7, 1, 0, 10), utc(2024, 7, 1, 0, 20)),
            MaintenanceWindow("w2", utc(2024, 7, 1, 0, 30), utc(2024, 7, 1, 0, 40)),
        ]
        end = utc(2024, 7, 1, 1)
        forward = simulate_schedule(jobs, self.start, end, windows=windows)
        backward = simulate_schedule(jobs[::-1], self.start, end, windows=windows[::-1])
        self.assertEqual(forward, backward)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            Job("bad", "*/0 * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            Job("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ScheduleError):
            Job("gap", "* * * * *", timedelta(minutes=1), min_gap=timedelta(minutes=-1))
        with self.assertRaises(ScheduleError):
            MaintenanceWindow("w", utc(2024, 1, 2), utc(2024, 1, 1))
        job = Job("x", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            simulate_schedule([job, job], self.start, self.end)
        with self.assertRaises(ScheduleError):
            simulate_schedule([job], self.end, self.start)
        with self.assertRaises(ScheduleError):
            simulate_schedule([job], self.start, self.end, max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
