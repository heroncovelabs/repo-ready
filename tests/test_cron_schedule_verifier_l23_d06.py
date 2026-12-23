import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_d06 import (
    CronNeverFiresError,
    CronParseError,
    fire_times_between,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_d06 import (
    JobRun,
    MaintenanceWindow,
    ScheduleConfigError,
    ScheduledJob,
    expand_runs,
    find_concurrency_peak,
    simulate_schedule,
)

UTC = timezone.utc


def dt(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.minutes, tuple(range(60)))
        self.assertEqual(expr.hours, tuple(range(24)))
        self.assertEqual(expr.days_of_month, tuple(range(1, 32)))
        self.assertEqual(expr.months, tuple(range(1, 13)))
        self.assertEqual(expr.days_of_week, tuple(range(7)))
        self.assertFalse(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,31 1-3,12 1-5")
        self.assertEqual(expr.minutes, (0, 15, 30, 45))
        self.assertEqual(expr.hours, (9, 13, 17))
        self.assertEqual(expr.days_of_month, (1, 15, 31))
        self.assertEqual(expr.months, (1, 2, 3, 12))
        self.assertEqual(expr.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(expr.dom_restricted)
        self.assertTrue(expr.dow_restricted)

    def test_single_value_with_step_runs_to_max(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, (50, 55))

    def test_named_months_and_weekdays(self) -> None:
        expr = parse_cron("0 0 * JAN,mar-May Mon-fri")
        self.assertEqual(expr.months, (1, 3, 4, 5))
        self.assertEqual(expr.days_of_week, (1, 2, 3, 4, 5))
        self.assertEqual(parse_cron("0 0 * * sun,sat").days_of_week, (0, 6))

    def test_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_whitespace_normalised(self) -> None:
        self.assertEqual(parse_cron("  0\t12  * * *  ").source, "0 12 * * *")


class TestParseErrors(unittest.TestCase):
    def assert_error(self, expression: str, code: str, field: str) -> CronParseError:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.code, code)
        self.assertEqual(ctx.exception.field, field)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_field_count(self) -> None:
        self.assert_error("* * * *", "field_count", "expression")
        self.assert_error("* * * * * *", "field_count", "expression")
        self.assert_error("", "empty_expression", "expression")

    def test_macros_rejected(self) -> None:
        self.assert_error("@daily", "unsupported_macro", "expression")

    def test_zero_step(self) -> None:
        err = self.assert_error("*/0 * * * *", "zero_step", "minute")
        self.assertEqual(err.value, "*/0")
        self.assert_error("0 1-5/0 * * *", "zero_step", "hour")

    def test_invalid_step(self) -> None:
        self.assert_error("*/x * * * *", "invalid_step", "minute")
        self.assert_error("*/ * * * *", "invalid_step", "minute")
        self.assert_error("0 */25 * * *", "invalid_step", "hour")

    def test_reversed_range(self) -> None:
        self.assert_error("0 0 * * fri-mon", "invalid_range", "day_of_week")
        self.assert_error("30-10 * * * *", "invalid_range", "minute")

    def test_out_of_range(self) -> None:
        self.assert_error("60 * * * *", "out_of_range", "minute")
        self.assert_error("0 24 * * *", "out_of_range", "hour")
        self.assert_error("0 0 0 * *", "out_of_range", "day_of_month")
        self.assert_error("0 0 32 * *", "out_of_range", "day_of_month")
        self.assert_error("0 0 * 13 *", "out_of_range", "month")
        self.assert_error("0 0 * * 8", "out_of_range", "day_of_week")
        self.assert_error("0 0 1-40 * *", "out_of_range", "day_of_month")

    def test_malformed(self) -> None:
        self.assert_error("1,,2 * * * *", "empty_item", "minute")
        self.assert_error("a * * * *", "invalid_value", "minute")
        self.assert_error("0 0 * * monday", "invalid_value", "day_of_week")
        self.assert_error("0 0 * jan- *", "empty_value", "month")
        self.assert_error("-5 * * * *", "empty_value", "minute")
        self.assert_error("0 0 * * mon-tue-wed", "invalid_value", "day_of_week")
        self.assert_error("0 0 jan * *", "invalid_value", "day_of_month")

    def test_error_to_dict(self) -> None:
        err = self.assert_error("*/0 * * * *", "zero_step", "minute")
        self.assertEqual(err.to_dict()["code"], "zero_step")
        self.assertEqual(err.to_dict()["field"], "minute")


class TestFireTimes(unittest.TestCase):
    def test_every_fifteen_minutes(self) -> None:
        times = next_fire_times("*/15 * * * *", dt(2024, 1, 1, 0, 0), 4)
        self.assertEqual(times, [dt(2024, 1, 1, 0, 15), dt(2024, 1, 1, 0, 30), dt(2024, 1, 1, 0, 45), dt(2024, 1, 1, 1, 0)])

    def test_inclusive_start(self) -> None:
        self.assertEqual(next_fire_times("0 * * * *", dt(2024, 1, 1, 5, 0), 1, inclusive=True), [dt(2024, 1, 1, 5, 0)])
        self.assertEqual(next_fire_times("0 * * * *", dt(2024, 1, 1, 5, 0), 1), [dt(2024, 1, 1, 6, 0)])

    def test_seconds_round_up(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", dt(2024, 1, 1, 0, 0, 30), 1, inclusive=True), [dt(2024, 1, 1, 0, 1)])

    def test_naive_and_offset_inputs_are_utc(self) -> None:
        self.assertEqual(next_fire_times("0 12 * * *", datetime(2024, 1, 1), 1), [dt(2024, 1, 1, 12, 0)])
        plus2 = timezone(timedelta(hours=2))
        start = datetime(2024, 1, 1, 13, 0, tzinfo=plus2)  # 11:00 UTC
        self.assertEqual(next_fire_times("0 12 * * *", start, 1), [dt(2024, 1, 1, 12, 0)])

    def test_leap_day(self) -> None:
        times = next_fire_times("0 0 29 2 *", dt(2023, 1, 1), 3)
        self.assertEqual(times, [dt(2024, 2, 29), dt(2028, 2, 29), dt(2032, 2, 29)])

    def test_century_non_leap_year_skipped(self) -> None:
        self.assertEqual(next_fire_times("0 0 29 feb *", dt(2096, 3, 1), 1), [dt(2104, 2, 29)])

    def test_day_31_skips_short_months(self) -> None:
        times = next_fire_times("0 0 31 * *", dt(2024, 1, 31, 0, 0), 4)
        self.assertEqual(times, [dt(2024, 3, 31), dt(2024, 5, 31), dt(2024, 7, 31), dt(2024, 8, 31)])

    def test_last_day_of_february(self) -> None:
        times = fire_times_between("0 0 28-31 2 *", dt(2023, 1, 1), dt(2025, 1, 1))
        self.assertEqual(times, [dt(2023, 2, 28), dt(2024, 2, 28), dt(2024, 2, 29)])

    def test_named_weekdays(self) -> None:
        # 2024-01-01 is a Monday.
        times = next_fire_times("30 9 * * mon,wed,fri", dt(2024, 1, 1), 4)
        self.assertEqual(times, [dt(2024, 1, 1, 9, 30), dt(2024, 1, 3, 9, 30), dt(2024, 1, 5, 9, 30), dt(2024, 1, 8, 9, 30)])
        self.assertEqual(next_fire_times("0 0 * * sun", dt(2024, 1, 1), 1), [dt(2024, 1, 7)])

    def test_dom_dow_union(self) -> None:
        # Restricted dom AND dow: fire on the 13th OR any Friday.
        times = next_fire_times("0 0 13 * fri", dt(2024, 9, 1), 4)
        self.assertEqual(times, [dt(2024, 9, 6), dt(2024, 9, 13), dt(2024, 9, 20), dt(2024, 9, 27)])
        oct_times = fire_times_between("0 0 13 * fri", dt(2024, 10, 1), dt(2024, 10, 15))
        self.assertEqual(oct_times, [dt(2024, 10, 4), dt(2024, 10, 11), dt(2024, 10, 13)])

    def test_dom_with_wildcard_dow_is_intersection(self) -> None:
        self.assertEqual(next_fire_times("0 0 13 * *", dt(2024, 9, 1), 1), [dt(2024, 9, 13)])
        # A stepped wildcard dow is unrestricted (Vixie semantics), so dom alone decides.
        self.assertEqual(next_fire_times("0 0 13 * */1", dt(2024, 9, 1), 1), [dt(2024, 9, 13)])

    def test_year_rollover(self) -> None:
        self.assertEqual(next_fire_times("59 23 31 dec *", dt(2024, 6, 1), 2), [dt(2024, 12, 31, 23, 59), dt(2025, 12, 31, 23, 59)])

    def test_never_fires(self) -> None:
        with self.assertRaises(CronNeverFiresError):
            next_fire_times("0 0 30 2 *", dt(2024, 1, 1), 1)
        self.assertEqual(fire_times_between("0 0 31 4 *", dt(2024, 1, 1), dt(2025, 1, 1)), [])

    def test_deterministic(self) -> None:
        first = next_fire_times("*/7 */5 * * *", dt(2024, 2, 28), 50)
        second = next_fire_times(parse_cron("*/7 */5 * * *"), dt(2024, 2, 28), 50)
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(set(first)))

    def test_iterator_and_count_validation(self) -> None:
        it = iter_fire_times("0 0 1 * *", dt(2024, 1, 1))
        self.assertEqual(next(it), dt(2024, 2, 1))
        self.assertEqual(next_fire_times("* * * * *", dt(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", dt(2024, 1, 1), -1)

    def test_matches(self) -> None:
        expr = parse_cron("0 0 29 2 *")
        self.assertTrue(expr.matches(dt(2024, 2, 29)))
        self.assertFalse(expr.matches(dt(2024, 2, 29, 0, 1)))


class TestScheduleVerifier(unittest.TestCase):
    def test_expand_runs_half_open(self) -> None:
        runs = expand_runs([ScheduledJob("a", "0 * * * *", 10)], dt(2024, 1, 1, 0), dt(2024, 1, 1, 3))
        self.assertEqual([r.start for r in runs], [dt(2024, 1, 1, 0), dt(2024, 1, 1, 1), dt(2024, 1, 1, 2)])
        self.assertEqual(runs[0].end, dt(2024, 1, 1, 0, 10))

    def test_concurrency_peak(self) -> None:
        jobs = [
            ScheduledJob("backup", "0 2 * * *", 90),
            ScheduledJob("report", "30 2 * * *", 30),
            ScheduledJob("cleanup", "*/20 * * * *", 5),
        ]
        report = simulate_schedule(jobs, dt(2024, 1, 1), dt(2024, 1, 2), max_concurrency=3)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, dt(2024, 1, 1, 2, 40))
        self.assertEqual([r.job for r in report.peak.runs], ["backup", "report", "cleanup"])
        self.assertFalse(report.concurrency_exceeded)
        self.assertTrue(report.ok)

        jobs.append(ScheduledJob("index", "40 2 * * *", 5))
        report = simulate_schedule(jobs, dt(2024, 1, 1), dt(2024, 1, 2), max_concurrency=3)
        self.assertEqual(report.peak.count, 4)
        self.assertEqual(report.peak.at, dt(2024, 1, 1, 2, 40))
        self.assertEqual([r.job for r in report.peak.runs], ["backup", "report", "cleanup", "index"])
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        runs = [
            JobRun(dt(2024, 1, 1, 0), "a", dt(2024, 1, 1, 1)),
            JobRun(dt(2024, 1, 1, 1), "b", dt(2024, 1, 1, 2)),
        ]
        peak = find_concurrency_peak(runs)
        self.assertEqual(peak.count, 1)
        self.assertEqual(peak.at, dt(2024, 1, 1, 0))
        self.assertEqual(find_concurrency_peak([]).count, 0)

    def test_maintenance_collisions(self) -> None:
        jobs = [ScheduledJob("sync", "50 1 * * *", 20), ScheduledJob("ping", "0 3 * * *", 5)]
        window = MaintenanceWindow("patch", dt(2024, 1, 1, 2, 0), dt(2024, 1, 1, 3, 0))
        report = simulate_schedule(jobs, dt(2024, 1, 1), dt(2024, 1, 2), windows=[window])
        self.assertEqual(len(report.collisions), 1)
        collision = report.collisions[0]
        self.assertEqual(collision.window, "patch")
        self.assertEqual(collision.run.job, "sync")
        self.assertEqual(collision.overlap_minutes, 10)
        self.assertFalse(report.ok)
        self.assertEqual(report.to_dict()["collisions"][0]["window"], "patch")

    def test_maintenance_on_leap_day(self) -> None:
        jobs = [ScheduledJob("leap", "0 0 29 2 *", 60)]
        window = MaintenanceWindow("leap-maint", datetime(2024, 2, 29, 0, 30), datetime(2024, 2, 29, 2))
        report = simulate_schedule(jobs, dt(2023, 1, 1), dt(2026, 1, 1), windows=[window])
        self.assertEqual(len(report.runs), 1)
        self.assertEqual(report.collisions[0].overlap_minutes, 30)

    def test_no_collision_when_clear(self) -> None:
        jobs = [ScheduledJob("ok", "0 4 * * *", 30, min_gap_minutes=60)]
        window = MaintenanceWindow("w", dt(2024, 1, 1, 2), dt(2024, 1, 1, 4))
        report = simulate_schedule(jobs, dt(2024, 1, 1), dt(2024, 1, 3), windows=[window], max_concurrency=1)
        self.assertTrue(report.ok)
        self.assertEqual(report.collisions, ())

    def test_min_gap_violations(self) -> None:
        jobs = [ScheduledJob("etl", "0,40 * * * *", 30, min_gap_minutes=15)]
        report = simulate_schedule(jobs, dt(2024, 1, 1, 0), dt(2024, 1, 1, 2))
        # Runs 00:00-00:30, 00:40-01:10, 01:00-01:30, 01:40-02:10.
        gaps = [(v.previous.start, v.gap_minutes) for v in report.gap_violations]
        self.assertEqual(gaps, [(dt(2024, 1, 1, 0, 0), 10), (dt(2024, 1, 1, 0, 40), -10), (dt(2024, 1, 1, 1, 0), 10)])
        self.assertTrue(all(v.required_minutes == 15 for v in report.gap_violations))
        self.assertFalse(report.ok)

    def test_config_errors(self) -> None:
        with self.assertRaises(ScheduleConfigError):
            ScheduledJob("x", "* * * * *", 0)
        with self.assertRaises(ScheduleConfigError):
            ScheduledJob("", "* * * * *")
        with self.assertRaises(ScheduleConfigError):
            MaintenanceWindow("w", dt(2024, 1, 2), dt(2024, 1, 1))
        with self.assertRaises(ScheduleConfigError):
            simulate_schedule([ScheduledJob("a", "* * * * *"), ScheduledJob("a", "0 * * * *")], dt(2024, 1, 1), dt(2024, 1, 2))
        with self.assertRaises(ScheduleConfigError):
            simulate_schedule([], dt(2024, 1, 2), dt(2024, 1, 1))
        with self.assertRaises(CronParseError):
            simulate_schedule([ScheduledJob("bad", "*/0 * * * *")], dt(2024, 1, 1), dt(2024, 1, 2))


if __name__ == "__main__":
    unittest.main()
