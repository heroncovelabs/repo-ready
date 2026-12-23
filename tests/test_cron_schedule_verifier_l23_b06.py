import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    Job,
    MaintenanceWindow,
    simulate_schedule,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParsing(unittest.TestCase):
    def test_wildcards_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(expr.minutes, {0, 15, 30, 45})
        self.assertEqual(expr.hours, {9, 13, 17})
        self.assertEqual(expr.days_of_month, {1, 15, 20, 21, 22})
        self.assertEqual(expr.months, set(range(1, 13)))
        self.assertEqual(expr.days_of_week, set(range(7)))

    def test_stepped_single_value_runs_to_field_max(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, {50, 55})

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan,Mar-MAY mon-fri")
        self.assertEqual(expr.months, {1, 3, 4, 5})
        self.assertEqual(expr.days_of_week, {1, 2, 3, 4, 5})

    def test_sunday_as_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, {0, 5, 6})

    def test_day_restriction_flags(self) -> None:
        expr = parse_cron("0 0 */2 * 1")
        self.assertFalse(expr.dom_restricted)
        self.assertTrue(expr.dow_restricted)


class TestInvalidSyntax(unittest.TestCase):
    def assert_rejected(self, expression: str, field: str | None, reason: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_wrong_field_count(self) -> None:
        self.assert_rejected("* * * *", None, "expected 5 fields")
        self.assert_rejected("* * * * * *", None, "expected 5 fields")
        self.assert_rejected("@daily", None, "expected 5 fields")

    def test_inverted_range(self) -> None:
        self.assert_rejected("0 17-9 * * *", "hour", "exceeds end")

    def test_out_of_bounds_values(self) -> None:
        self.assert_rejected("60 * * * *", "minute", "out of range")
        self.assert_rejected("0 0 0 * *", "day_of_month", "out of range")
        self.assert_rejected("0 0 * 13 *", "month", "out of range")
        self.assert_rejected("0 0 * * 8", "day_of_week", "out of range")

    def test_zero_step(self) -> None:
        self.assert_rejected("*/0 * * * *", "minute", "zero")

    def test_malformed_steps(self) -> None:
        self.assert_rejected("*/ * * * *", "minute", "positive integer")
        self.assert_rejected("*/-1 * * * *", "minute", "positive integer")
        self.assert_rejected("*/2/3 * * * *", "minute", "positive integer")

    def test_malformed_values(self) -> None:
        self.assert_rejected("a * * * *", "minute", "malformed")
        self.assert_rejected("0 0 * FOO *", "month", "malformed")
        self.assert_rejected("0 0 * * MON-", "day_of_week", "malformed")
        self.assert_rejected("0 0 1-2-3 * *", "day_of_month", "malformed")
        self.assert_rejected("0 0 * JAN/MON *", "month", "positive integer")
        self.assert_rejected("² * * * *", "minute", "malformed")
        self.assert_rejected("*/² * * * *", "minute", "positive integer")

    def test_empty_list_element(self) -> None:
        self.assert_rejected("1,,2 * * * *", "minute", "empty list element")

    def test_error_message_names_field_and_value(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("0 25 * * *")
        self.assertEqual(ctx.exception.value, "25")
        self.assertIn("hour", str(ctx.exception))


class TestFireTimes(unittest.TestCase):
    def test_next_fire_times_are_strictly_after_start(self) -> None:
        times = next_fire_times(parse_cron("*/30 * * * *"), utc(2026, 1, 1, 0, 0), 3)
        self.assertEqual(times, [utc(2026, 1, 1, 0, 30), utc(2026, 1, 1, 1, 0), utc(2026, 1, 1, 1, 30)])

    def test_naive_and_offset_inputs_are_treated_as_utc(self) -> None:
        expr = parse_cron("0 * * * *")
        self.assertEqual(next_fire_times(expr, datetime(2026, 1, 1, 0, 10), 1), [utc(2026, 1, 1, 1)])
        plus_two = timezone(timedelta(hours=2))
        start = datetime(2026, 1, 1, 2, 10, tzinfo=plus_two)
        self.assertEqual(next_fire_times(expr, start, 1), [utc(2026, 1, 1, 1)])

    def test_leap_day_schedule(self) -> None:
        times = next_fire_times(parse_cron("0 12 29 FEB *"), utc(2026, 6, 1), 3)
        self.assertEqual(times, [utc(2028, 2, 29, 12), utc(2032, 2, 29, 12), utc(2036, 2, 29, 12)])

    def test_leap_day_skips_non_leap_century(self) -> None:
        times = next_fire_times(parse_cron("0 0 29 2 *"), utc(2096, 3, 1), 1)
        self.assertEqual(times, [utc(2104, 2, 29)])

    def test_day_31_skips_short_months(self) -> None:
        times = next_fire_times(parse_cron("0 0 31 * *"), utc(2026, 1, 31), 3)
        self.assertEqual(times, [utc(2026, 3, 31), utc(2026, 5, 31), utc(2026, 7, 31)])

    def test_named_weekdays(self) -> None:
        # 2026-01-01 is a Thursday.
        times = next_fire_times(parse_cron("30 8 * * MON,WED"), utc(2026, 1, 1), 3)
        self.assertEqual(times, [utc(2026, 1, 5, 8, 30), utc(2026, 1, 7, 8, 30), utc(2026, 1, 12, 8, 30)])

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # Fires on the 13th or on any Friday.
        times = next_fire_times(parse_cron("0 0 13 * FRI"), utc(2026, 1, 1), 4)
        self.assertEqual(times, [utc(2026, 1, 2), utc(2026, 1, 9), utc(2026, 1, 13), utc(2026, 1, 16)])

    def test_dom_and_dow_intersection_when_one_is_wildcard_step(self) -> None:
        # "*/10" counts as unrestricted, so only Mondays on days 1, 11, 21, 31 fire.
        times = next_fire_times(parse_cron("0 0 */10 * MON"), utc(2026, 1, 1), 2)
        self.assertEqual(times, [utc(2026, 5, 11), utc(2026, 6, 1)])
        for moment in times:
            self.assertEqual(moment.weekday(), 0)
            self.assertIn(moment.day, {1, 11, 21, 31})

    def test_impossible_expression_yields_nothing(self) -> None:
        self.assertEqual(next_fire_times(parse_cron("0 0 30 2 *"), utc(2026, 1, 1), 3), [])

    def test_year_rollover(self) -> None:
        times = next_fire_times(parse_cron("59 23 31 12 *"), utc(2026, 12, 31, 23, 59), 1)
        self.assertEqual(times, [utc(2027, 12, 31, 23, 59)])

    def test_deterministic(self) -> None:
        expr = parse_cron("7 */3 * * SAT,SUN")
        self.assertEqual(next_fire_times(expr, utc(2026, 1, 1), 20), next_fire_times(expr, utc(2026, 1, 1), 20))

    def test_matches(self) -> None:
        expr = parse_cron("0 9 * * MON-FRI")
        self.assertTrue(expr.matches(utc(2026, 1, 5, 9)))
        self.assertFalse(expr.matches(utc(2026, 1, 4, 9)))


class TestSimulation(unittest.TestCase):
    def test_runs_include_start_and_exclude_end(self) -> None:
        report = simulate_schedule(
            [Job("tick", "0 * * * *", timedelta(minutes=5))], utc(2026, 1, 1, 0), utc(2026, 1, 1, 3)
        )
        self.assertEqual([run.start for run in report.runs], [utc(2026, 1, 1, h) for h in range(3)])
        self.assertTrue(report.ok)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 2 * * *", timedelta(hours=2)),
            Job("reindex", "30 2 * * *", timedelta(minutes=45)),
            Job("report", "0 3 * * *", timedelta(minutes=10)),
        ]
        report = simulate_schedule(jobs, utc(2026, 1, 1), utc(2026, 1, 2), max_concurrency=2)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2026, 1, 1, 3))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_touching_runs_do_not_overlap(self) -> None:
        jobs = [
            Job("first", "0 1 * * *", timedelta(hours=1)),
            Job("second", "0 2 * * *", timedelta(hours=1)),
        ]
        report = simulate_schedule(jobs, utc(2026, 1, 1), utc(2026, 1, 2), max_concurrency=1)
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, utc(2026, 1, 1, 1))
        self.assertTrue(report.ok)

    def test_empty_simulation_has_zero_peak(self) -> None:
        report = simulate_schedule(
            [Job("leap", "0 0 29 2 *", timedelta(minutes=1))], utc(2026, 1, 1), utc(2027, 1, 1)
        )
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.at)

    def test_maintenance_collisions(self) -> None:
        jobs = [
            Job("backup", "0 1 * * *", timedelta(minutes=90)),
            Job("cleanup", "0 4 * * *", timedelta(minutes=30)),
            Job("sync", "0 6 * * *", timedelta(minutes=30)),
        ]
        window = MaintenanceWindow("db-upgrade", utc(2026, 1, 1, 2), utc(2026, 1, 1, 4))
        report = simulate_schedule(jobs, utc(2026, 1, 1), utc(2026, 1, 2), windows=[window])
        # backup overlaps the window's start; cleanup starts exactly at its end.
        self.assertEqual([(c.run.job, c.window) for c in report.collisions], [("backup", "db-upgrade")])
        self.assertFalse(report.ok)

    def test_run_inside_window_collides(self) -> None:
        window = MaintenanceWindow("freeze", utc(2026, 1, 1, 0), utc(2026, 1, 1, 6))
        report = simulate_schedule(
            [Job("job", "15 3 * * *", timedelta(minutes=1))], utc(2026, 1, 1), utc(2026, 1, 2), windows=[window]
        )
        self.assertEqual(len(report.collisions), 1)
        self.assertEqual(report.collisions[0].run.start, utc(2026, 1, 1, 3, 15))

    def test_min_gap_violations(self) -> None:
        jobs = [
            Job("etl", "0,20 * * * *", timedelta(minutes=15)),
            Job("spaced", "0 */2 * * *", timedelta(minutes=15)),
        ]
        report = simulate_schedule(
            jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 2), min_gap=timedelta(minutes=10)
        )
        gaps = [(v.job, v.following.start, v.gap) for v in report.gap_violations]
        self.assertEqual(
            gaps,
            [
                ("etl", utc(2026, 1, 1, 0, 20), timedelta(minutes=5)),
                ("etl", utc(2026, 1, 1, 1, 20), timedelta(minutes=5)),
            ],
        )
        self.assertFalse(report.ok)

    def test_self_overlap_reports_negative_gap(self) -> None:
        report = simulate_schedule(
            [Job("slow", "*/10 * * * *", timedelta(minutes=15))],
            utc(2026, 1, 1, 0),
            utc(2026, 1, 1, 0, 20),
            min_gap=timedelta(0),
        )
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)])

    def test_invalid_job_expression_raises_parse_error(self) -> None:
        with self.assertRaises(CronParseError):
            simulate_schedule([Job("bad", "*/0 * * * *", timedelta(minutes=1))], utc(2026, 1, 1), utc(2026, 1, 2))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            Job("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ValueError):
            MaintenanceWindow("backwards", utc(2026, 1, 2), utc(2026, 1, 1))
        with self.assertRaises(ValueError):
            simulate_schedule([], utc(2026, 1, 2), utc(2026, 1, 1))
        duplicate = Job("dup", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate_schedule([duplicate, duplicate], utc(2026, 1, 1), utc(2026, 1, 2))


if __name__ == "__main__":
    unittest.main()
