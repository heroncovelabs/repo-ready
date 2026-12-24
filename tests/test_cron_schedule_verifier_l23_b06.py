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
    ScheduleError,
    concurrency_profile,
    simulate,
    verify_schedule,
)

UTC = timezone.utc


def dt(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParser(unittest.TestCase):
    def test_wildcards_ranges_steps_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(expr.minute.values, (0, 15, 30, 45))
        self.assertEqual(expr.hour.values, (9, 13, 17))
        self.assertEqual(expr.day_of_month.values, (1, 15, 20, 21, 22))
        self.assertEqual(expr.month.values, tuple(range(1, 13)))
        self.assertTrue(expr.month.is_wildcard)

    def test_start_with_step_runs_to_field_max(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minute.values, (50, 55))

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * JAN,mar-May Mon-FRI")
        self.assertEqual(expr.month.values, (1, 3, 4, 5))
        self.assertEqual(expr.day_of_week.values, (1, 2, 3, 4, 5))

    def test_sunday_seven_normalised_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").day_of_week.values, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").day_of_week.values, (0, 5, 6))

    def test_aliases(self) -> None:
        self.assertEqual(parse_cron("@daily").minute.values, (0,))
        self.assertEqual(parse_cron("@hourly").hour.values, tuple(range(24)))
        self.assertEqual(parse_cron("@weekly").day_of_week.values, (0,))

    def test_invalid_syntax_is_structured(self) -> None:
        cases = {
            "* * * *": "expression",
            "* * * * * *": "expression",
            "": "expression",
            "60 * * * *": "minute",
            "* 24 * * *": "hour",
            "* * 0 * *": "day_of_month",
            "* * * 13 *": "month",
            "* * * * 8": "day_of_week",
            "*/0 * * * *": "minute",
            "* 5-2 * * *": "hour",
            "1,,2 * * * *": "minute",
            "a * * * *": "minute",
            "* * * foo *": "month",
            "* * * * mon-": "day_of_week",
            "1-2-3 * * * *": "minute",
            "*/5/2 * * * *": "minute",
            "*/ * * * *": "minute",
            "*/x * * * *": "minute",
            "* * * * fri-mon": "day_of_week",
            "@sometimes": "expression",
            "0 0 30 2 *": "day_of_month",
            "0 0 31 apr,jun,sep,nov *": "day_of_month",
        }
        for text, field in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(CronParseError) as ctx:
                    parse_cron(text)
                self.assertEqual(ctx.exception.field, field)
                self.assertTrue(ctx.exception.reason)
                self.assertEqual(set(ctx.exception.to_dict()), {"field", "value", "reason"})

    def test_zero_step_reason(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("0 */0 * * *")
        self.assertEqual(ctx.exception.field, "hour")
        self.assertIn("step", ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)


class TestFireTimes(unittest.TestCase):
    def test_every_fifteen_minutes_exclusive_and_inclusive(self) -> None:
        start = dt(2024, 1, 1, 0, 0)
        self.assertEqual(
            next_fire_times("*/15 * * * *", start, 3),
            [dt(2024, 1, 1, 0, 15), dt(2024, 1, 1, 0, 30), dt(2024, 1, 1, 0, 45)],
        )
        self.assertEqual(
            next_fire_times("*/15 * * * *", start, 2, inclusive=True),
            [dt(2024, 1, 1, 0, 0), dt(2024, 1, 1, 0, 15)],
        )

    def test_seconds_round_up(self) -> None:
        self.assertEqual(
            next_fire_times("* * * * *", dt(2024, 1, 1, 0, 0, 30), 1, inclusive=True),
            [dt(2024, 1, 1, 0, 1)],
        )

    def test_leap_day_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 29 feb *", dt(2023, 1, 1), 3),
            [dt(2024, 2, 29, 12), dt(2028, 2, 29, 12), dt(2032, 2, 29, 12)],
        )

    def test_leap_day_skips_century_non_leap_year(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 2 *", dt(2096, 3, 1), 1), [dt(2104, 2, 29)]
        )

    def test_day_31_skips_short_months(self) -> None:
        fires = next_fire_times("0 0 31 * *", dt(2024, 1, 31, 1), 4)
        self.assertEqual(
            fires, [dt(2024, 3, 31), dt(2024, 5, 31), dt(2024, 7, 31), dt(2024, 8, 31)]
        )

    def test_month_end_rollover(self) -> None:
        self.assertEqual(
            next_fire_times("30 23 * * *", dt(2024, 2, 28, 23, 30), 2),
            [dt(2024, 2, 29, 23, 30), dt(2024, 3, 1, 23, 30)],
        )
        self.assertEqual(
            next_fire_times("0 0 1 1 *", dt(2024, 6, 1), 1), [dt(2025, 1, 1)]
        )

    def test_named_weekdays(self) -> None:
        # 2024-01-01 is a Monday.
        fires = next_fire_times("0 9 * * mon,wed,fri", dt(2024, 1, 1), 4)
        self.assertEqual(
            fires, [dt(2024, 1, 1, 9), dt(2024, 1, 3, 9), dt(2024, 1, 5, 9), dt(2024, 1, 8, 9)]
        )
        self.assertTrue(all(f.weekday() in (0, 2, 4) for f in fires))

    def test_weekend_range_with_sunday_as_seven(self) -> None:
        fires = next_fire_times("0 0 * * sat-7", dt(2024, 1, 1), 3)
        self.assertEqual(fires, [dt(2024, 1, 6), dt(2024, 1, 7), dt(2024, 1, 13)])

    def test_dom_dow_union_when_both_restricted(self) -> None:
        # 13th of the month OR any Friday.
        fires = next_fire_times("0 0 13 * fri", dt(2024, 9, 1), 4)
        self.assertEqual(
            fires, [dt(2024, 9, 6), dt(2024, 9, 13), dt(2024, 9, 20), dt(2024, 9, 27)]
        )

    def test_dom_only_when_dow_wildcard(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 13 * *", dt(2024, 9, 1), 2),
            [dt(2024, 9, 13), dt(2024, 10, 13)],
        )

    def test_stepped_dow_wildcard_is_intersection(self) -> None:
        # "*/2" starts with '*' so it stays a wildcard for union purposes:
        # day 1 must also be a Sun/Tue/Thu/Sat.
        fires = next_fire_times("0 0 1 * */2", dt(2024, 1, 1), 2)
        for fire in fires:
            self.assertEqual(fire.day, 1)
            self.assertIn((fire.weekday() + 1) % 7, (0, 2, 4, 6))

    def test_timezone_conversion_and_naive(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        aware = next_fire_times("0 * * * *", datetime(2024, 1, 1, 2, 30, tzinfo=plus_two), 1)
        naive = next_fire_times("0 * * * *", datetime(2024, 1, 1, 0, 30), 1)
        self.assertEqual(aware, [dt(2024, 1, 1, 1)])
        self.assertEqual(naive, aware)
        self.assertEqual(aware[0].tzinfo, UTC)

    def test_deterministic_and_matches(self) -> None:
        expr = parse_cron("7 3 * * *")
        a = expr.next_fire_times(dt(2024, 1, 1), 5)
        b = expr.next_fire_times(dt(2024, 1, 1), 5)
        self.assertEqual(a, b)
        self.assertTrue(all(expr.matches(f) for f in a))

    def test_count_validation(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", dt(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", dt(2024, 1, 1), -1)


class TestScheduleVerifier(unittest.TestCase):
    def test_simulate_runs_in_half_open_horizon(self) -> None:
        job = Job("backup", "0 * * * *", timedelta(minutes=10))
        runs = simulate([job], dt(2024, 1, 1, 0), dt(2024, 1, 1, 3))
        self.assertEqual([r.start for r in runs], [dt(2024, 1, 1, h) for h in range(3)])
        self.assertEqual(runs[0].end, dt(2024, 1, 1, 0, 10))

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("a", "0 * * * *", timedelta(minutes=30)),
            Job("b", "10 * * * *", timedelta(minutes=30)),
            Job("c", "20 * * * *", timedelta(minutes=5)),
        ]
        report = verify_schedule(jobs, dt(2024, 1, 1, 0), dt(2024, 1, 1, 1), max_concurrency=2)
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(len(report.peaks), 1)
        peak = report.peaks[0]
        self.assertEqual((peak.start, peak.end), (dt(2024, 1, 1, 0, 20), dt(2024, 1, 1, 0, 25)))
        self.assertEqual(peak.jobs, ("a", "b", "c"))
        self.assertEqual(len(report.concurrency_violations), 1)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job("a", "0 * * * *", timedelta(minutes=30)),
            Job("b", "30 * * * *", timedelta(minutes=30)),
        ]
        report = verify_schedule(jobs, dt(2024, 1, 1), dt(2024, 1, 1, 2), max_concurrency=1)
        self.assertEqual(report.peak_concurrency, 1)
        self.assertEqual(report.concurrency_violations, ())
        self.assertTrue(report.ok)

    def test_multiple_peaks_reported(self) -> None:
        jobs = [
            Job("a", "0 */6 * * *", timedelta(minutes=20)),
            Job("b", "10 */6 * * *", timedelta(minutes=20)),
        ]
        report = verify_schedule(jobs, dt(2024, 1, 1), dt(2024, 1, 1, 12))
        self.assertEqual(report.peak_concurrency, 2)
        self.assertEqual(
            [(p.start, p.end) for p in report.peaks],
            [
                (dt(2024, 1, 1, 0, 10), dt(2024, 1, 1, 0, 20)),
                (dt(2024, 1, 1, 6, 10), dt(2024, 1, 1, 6, 20)),
            ],
        )

    def test_maintenance_collisions(self) -> None:
        jobs = [
            Job("etl", "50 1 * * *", timedelta(minutes=20)),
            Job("report", "0 4 * * *", timedelta(minutes=5)),
            Job("edge", "30 1 * * *", timedelta(minutes=30)),
        ]
        window = MaintenanceWindow("patch", dt(2024, 1, 1, 2), dt(2024, 1, 1, 3))
        report = verify_schedule(jobs, dt(2024, 1, 1), dt(2024, 1, 2), windows=[window])
        self.assertEqual(len(report.maintenance_collisions), 1)
        collision = report.maintenance_collisions[0]
        self.assertEqual(collision.window, "patch")
        self.assertEqual(collision.run.job, "etl")
        self.assertEqual(collision.overlap, timedelta(minutes=10))
        self.assertFalse(report.ok)

    def test_run_inside_window_collides(self) -> None:
        job = Job("vacuum", "15 2 * * sun", timedelta(minutes=5))
        window = MaintenanceWindow("weekly", dt(2024, 1, 7, 2), dt(2024, 1, 7, 4))
        report = verify_schedule([job], dt(2024, 1, 1), dt(2024, 1, 15), windows=[window])
        self.assertEqual([c.run.start for c in report.maintenance_collisions], [dt(2024, 1, 7, 2, 15)])

    def test_min_gap_violations(self) -> None:
        job = Job("sync", "*/10 * * * *", timedelta(minutes=8))
        report = verify_schedule(
            [job], dt(2024, 1, 1), dt(2024, 1, 1, 0, 30), min_gap=timedelta(minutes=5)
        )
        self.assertEqual(len(report.gap_violations), 2)
        self.assertEqual(report.gap_violations[0].gap, timedelta(minutes=2))
        self.assertEqual(report.gap_violations[0].required, timedelta(minutes=5))

    def test_job_min_gap_overrides_global_and_self_overlap(self) -> None:
        overlapping = Job("slow", "*/5 * * * *", timedelta(minutes=7), min_gap=timedelta(0))
        relaxed = Job("fast", "*/10 * * * *", timedelta(minutes=1))
        report = verify_schedule(
            [overlapping, relaxed],
            dt(2024, 1, 1),
            dt(2024, 1, 1, 0, 15),
            min_gap=timedelta(minutes=20),
        )
        by_job = {}
        for v in report.gap_violations:
            by_job.setdefault(v.job, []).append(v)
        self.assertEqual(len(by_job["slow"]), 2)
        self.assertEqual(by_job["slow"][0].gap, timedelta(minutes=-2))
        self.assertEqual(len(by_job["fast"]), 1)
        # Self-overlap counts toward concurrency too: at 00:10 two "slow"
        # runs and one "fast" run are active.
        self.assertEqual(report.peak_concurrency, 3)

    def test_clean_schedule_is_ok(self) -> None:
        jobs = [Job("nightly", "0 1 * * *", timedelta(hours=1), min_gap=timedelta(hours=12))]
        window = MaintenanceWindow("patch", dt(2024, 1, 1, 3), dt(2024, 1, 1, 4))
        report = verify_schedule(jobs, dt(2024, 1, 1), dt(2024, 1, 4), windows=[window], max_concurrency=1)
        self.assertTrue(report.ok)
        self.assertEqual(len(report.runs), 3)

    def test_profile_empty(self) -> None:
        self.assertEqual(concurrency_profile([]), ())

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            Job("bad", "*/0 * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            Job("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ScheduleError):
            MaintenanceWindow("w", dt(2024, 1, 2), dt(2024, 1, 1))
        job = Job("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            simulate([job, job], dt(2024, 1, 1), dt(2024, 1, 2))
        with self.assertRaises(ScheduleError):
            simulate([job], dt(2024, 1, 2), dt(2024, 1, 1))
        with self.assertRaises(ScheduleError):
            simulate([job], dt(2024, 1, 1), dt(2024, 1, 2), max_runs=10)
        with self.assertRaises(ScheduleError):
            verify_schedule([job], dt(2024, 1, 1), dt(2024, 1, 2), max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
