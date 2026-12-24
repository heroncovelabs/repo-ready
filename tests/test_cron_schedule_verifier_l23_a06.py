import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_a06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_a06 import (
    Job,
    MaintenanceWindow,
    Run,
    simulate_schedule,
)

UTC = timezone.utc


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


class TestParsing(unittest.TestCase):
    def test_wildcards_expand_to_full_ranges(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.minutes, tuple(range(60)))
        self.assertEqual(expr.hours, tuple(range(24)))
        self.assertEqual(expr.days_of_month, tuple(range(1, 32)))
        self.assertEqual(expr.months, tuple(range(1, 13)))
        self.assertEqual(expr.days_of_week, tuple(range(7)))
        self.assertFalse(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(expr.minutes, (0, 15, 30, 45))
        self.assertEqual(expr.hours, (9, 13, 17))
        self.assertEqual(expr.days_of_month, (1, 15, 20, 21, 22))
        self.assertTrue(expr.dom_restricted)

    def test_start_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/3 * * * *").minutes, (50, 53, 56, 59))

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
        self.assertEqual(expr.months, (1, 3, 4, 5))
        self.assertEqual(expr.days_of_week, (1, 2, 3, 4, 5))

    def test_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_duplicates_are_merged(self) -> None:
        self.assertEqual(parse_cron("5,5,0-10/5 * * * *").minutes, (0, 5, 10))


class TestParseErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, field: str, reason_fragment: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason_fragment, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_wrong_field_count(self) -> None:
        self.assert_rejected("* * * *", "expression", "expected 5 fields, got 4")
        self.assert_rejected("0 * * * * *", "expression", "got 6")
        self.assert_rejected("", "expression", "got 0")

    def test_out_of_range_values(self) -> None:
        self.assert_rejected("60 * * * *", "minute", "outside 0-59")
        self.assert_rejected("* 24 * * *", "hour", "outside 0-23")
        self.assert_rejected("* * 0 * *", "day_of_month", "outside 1-31")
        self.assert_rejected("* * * 13 *", "month", "outside 1-12")
        self.assert_rejected("* * * * 8", "day_of_week", "outside 0-7")

    def test_reversed_range(self) -> None:
        self.assert_rejected("30-10 * * * *", "minute", "range start 30 exceeds end 10")
        self.assert_rejected("* * * * FRI-MON", "day_of_week", "exceeds end")

    def test_zero_and_invalid_steps(self) -> None:
        self.assert_rejected("*/0 * * * *", "minute", "step must be positive")
        self.assert_rejected("* 1-5/0 * * *", "hour", "step must be positive")
        self.assert_rejected("*/x * * * *", "minute", "invalid step")
        self.assert_rejected("*/ * * * *", "minute", "invalid step")
        self.assert_rejected("*/-2 * * * *", "minute", "invalid step")

    def test_malformed_items(self) -> None:
        self.assert_rejected("1,,2 * * * *", "minute", "empty list item")
        self.assert_rejected("1- * * * *", "minute", "invalid value")
        self.assert_rejected("1-2-3 * * * *", "minute", "invalid value")
        self.assert_rejected("? * * * *", "minute", "invalid value")
        self.assert_rejected("² * * * *", "minute", "invalid value")

    def test_names_only_valid_in_their_field(self) -> None:
        self.assert_rejected("* * * MON *", "month", "invalid value 'MON'")
        self.assert_rejected("* * * * JAN", "day_of_week", "invalid value 'JAN'")
        self.assert_rejected("JAN * * * *", "minute", "invalid value")

    def test_error_message_names_field_and_item(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("0 0 * * */0")
        self.assertEqual(ctx.exception.value, "*/0")
        self.assertIn("day_of_week field '*/0'", str(ctx.exception))


class TestFireTimes(unittest.TestCase):
    def test_next_times_are_strictly_after_start(self) -> None:
        times = next_fire_times("*/20 * * * *", utc(2024, 1, 1, 0, 0), 4)
        self.assertEqual(
            times,
            [utc(2024, 1, 1, 0, 20), utc(2024, 1, 1, 0, 40), utc(2024, 1, 1, 1, 0), utc(2024, 1, 1, 1, 20)],
        )

    def test_seconds_in_start_round_up_to_next_minute(self) -> None:
        start = datetime(2024, 1, 1, 0, 0, 30, tzinfo=UTC)
        self.assertEqual(next_fire_times("* * * * *", start, 1), [utc(2024, 1, 1, 0, 1)])

    def test_inclusive_start(self) -> None:
        first = next(iter_fire_times("0 * * * *", utc(2024, 1, 1, 5, 0), inclusive=True))
        self.assertEqual(first, utc(2024, 1, 1, 5, 0))

    def test_leap_day_schedule(self) -> None:
        times = next_fire_times("0 12 29 FEB *", utc(2023, 3, 1), 3)
        self.assertEqual(times, [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)])

    def test_leap_day_skips_non_leap_century(self) -> None:
        times = next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 1)
        self.assertEqual(times, [utc(2104, 2, 29)])

    def test_day_31_skips_short_months(self) -> None:
        times = next_fire_times("0 0 31 * *", utc(2024, 1, 31, 1), 3)
        self.assertEqual(times, [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31)])

    def test_named_weekdays(self) -> None:
        # 2024-01-01 is a Monday.
        times = next_fire_times("30 9 * * MON,WED,FRI", utc(2024, 1, 1), 4)
        self.assertEqual(
            times,
            [utc(2024, 1, 1, 9, 30), utc(2024, 1, 3, 9, 30), utc(2024, 1, 5, 9, 30), utc(2024, 1, 8, 9, 30)],
        )

    def test_sunday_as_zero_and_seven(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 * * 0", utc(2024, 1, 1), 2),
            next_fire_times("0 0 * * SUN", utc(2024, 1, 1), 2),
        )
        self.assertEqual(next_fire_times("0 0 * * 7", utc(2024, 1, 1), 1), [utc(2024, 1, 7)])

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # The 13th of each month OR any Friday.
        times = next_fire_times("0 0 13 * FRI", utc(2024, 1, 1), 4)
        self.assertEqual(times, [utc(2024, 1, 5), utc(2024, 1, 12), utc(2024, 1, 13), utc(2024, 1, 19)])

    def test_dom_and_dow_intersection_when_dom_is_star(self) -> None:
        times = next_fire_times("0 0 */2 * FRI", utc(2024, 1, 1), 2)
        # A starred day-of-month is not "restricted", so both fields must match:
        # odd days that are Fridays.
        self.assertEqual(times, [utc(2024, 1, 5), utc(2024, 1, 19)])

    def test_impossible_schedule_ends(self) -> None:
        self.assertEqual(next_fire_times("0 0 30 FEB *", utc(2024, 1, 1), 3), [])

    def test_naive_and_offset_starts_are_treated_as_utc(self) -> None:
        offset = timezone(timedelta(hours=2))
        aware = datetime(2024, 1, 1, 2, 0, tzinfo=offset)
        naive = datetime(2024, 1, 1, 0, 0)
        expected = [utc(2024, 1, 1, 1, 0)]
        self.assertEqual(next_fire_times("0 * * * *", aware, 1), expected)
        self.assertEqual(next_fire_times("0 * * * *", naive, 1), expected)

    def test_year_rollover_and_determinism(self) -> None:
        times = next_fire_times("59 23 31 DEC *", utc(2024, 6, 1), 2)
        self.assertEqual(times, [utc(2024, 12, 31, 23, 59), utc(2025, 12, 31, 23, 59)])
        self.assertEqual(times, next_fire_times("59 23 31 DEC *", utc(2024, 6, 1), 2))

    def test_matches(self) -> None:
        expr = parse_cron("0 9 * * MON-FRI")
        self.assertTrue(expr.matches(utc(2024, 1, 1, 9, 0)))
        self.assertFalse(expr.matches(utc(2024, 1, 6, 9, 0)))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)


class TestScheduleVerifier(unittest.TestCase):
    def test_runs_cover_half_open_horizon(self) -> None:
        job = Job.from_cron("hourly", "0 * * * *", timedelta(minutes=5))
        report = simulate_schedule([job], utc(2024, 1, 1, 0), utc(2024, 1, 1, 3))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 1, 1, h) for h in range(3)])
        self.assertTrue(report.ok)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job.from_cron("backup", "0 2 * * *", timedelta(hours=2)),
            Job.from_cron("reindex", "30 2 * * *", timedelta(minutes=45)),
            Job.from_cron("report", "0 3 * * *", timedelta(minutes=10)),
            Job.from_cron("cleanup", "0 5 * * *", timedelta(minutes=10)),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=2)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2024, 1, 1, 3, 0))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))
        self.assertTrue(report.exceeds_concurrency)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job.from_cron("first", "0 1 * * *", timedelta(hours=1)),
            Job.from_cron("second", "0 2 * * *", timedelta(hours=1)),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=1)
        self.assertEqual(report.peak.count, 1)
        self.assertFalse(report.exceeds_concurrency)

    def test_empty_schedule_peak(self) -> None:
        job = Job.from_cron("yearly", "0 0 1 JAN *", timedelta(minutes=1))
        report = simulate_schedule([job], utc(2024, 2, 1), utc(2024, 3, 1))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.at)

    def test_maintenance_collisions(self) -> None:
        jobs = [
            Job.from_cron("etl", "0 */6 * * *", timedelta(minutes=30)),
            Job.from_cron("vacuum", "45 23 * * SUN", timedelta(minutes=30)),
        ]
        windows = [
            MaintenanceWindow("db-patch", utc(2024, 1, 7, 23, 50), utc(2024, 1, 8, 0, 10)),
            MaintenanceWindow("idle", utc(2024, 1, 8, 1, 0), utc(2024, 1, 8, 2, 0)),
        ]
        report = simulate_schedule(jobs, utc(2024, 1, 7), utc(2024, 1, 8, 12), windows=windows)
        collided = [(c.window, c.run.job, c.run.start) for c in report.collisions]
        self.assertEqual(
            collided,
            [
                ("db-patch", "vacuum", utc(2024, 1, 7, 23, 45)),
                ("db-patch", "etl", utc(2024, 1, 8, 0, 0)),
            ],
        )
        self.assertFalse(report.ok)

    def test_window_touching_run_end_is_not_a_collision(self) -> None:
        job = Job.from_cron("sync", "0 0 * * *", timedelta(minutes=30))
        window = MaintenanceWindow("after", utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 1))
        report = simulate_schedule([job], utc(2024, 1, 1), utc(2024, 1, 2), windows=[window])
        self.assertEqual(report.collisions, ())

    def test_min_gap_violations(self) -> None:
        job = Job.from_cron(
            "poller", "0,20 * * * *", timedelta(minutes=15), min_gap=timedelta(minutes=10)
        )
        report = simulate_schedule([job], utc(2024, 1, 1, 0), utc(2024, 1, 1, 1))
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.previous, Run(utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 15), "poller"))
        self.assertEqual(violation.following.start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(violation.gap, timedelta(minutes=5))
        self.assertEqual(violation.required, timedelta(minutes=10))

    def test_overrunning_job_reports_negative_gap(self) -> None:
        job = Job.from_cron("slow", "*/10 * * * *", timedelta(minutes=12), min_gap=timedelta(0))
        report = simulate_schedule([job], utc(2024, 1, 1, 0), utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-2)] * 2)
        self.assertEqual(report.peak.count, 2)
        self.assertEqual(report.peak.jobs, ("slow", "slow"))

    def test_leap_day_job_in_simulation(self) -> None:
        job = Job.from_cron("leap", "0 0 29 FEB *", timedelta(hours=1))
        report = simulate_schedule([job], utc(2023, 1, 1), utc(2029, 1, 1))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 2, 29), utc(2028, 2, 29)])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            Job.from_cron("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ValueError):
            MaintenanceWindow("backwards", utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(CronParseError):
            Job.from_cron("bad", "61 * * * *", timedelta(minutes=1))
        job = Job.from_cron("dup", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate_schedule([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            simulate_schedule([job], utc(2024, 1, 2), utc(2024, 1, 1))


if __name__ == "__main__":
    unittest.main()
