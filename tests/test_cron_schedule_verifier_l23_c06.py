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
    ScheduleError,
    simulate,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_star_expands_full_ranges(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.minutes, tuple(range(60)))
        self.assertEqual(expr.hours, tuple(range(24)))
        self.assertEqual(expr.days_of_month, tuple(range(1, 32)))
        self.assertEqual(expr.months, tuple(range(1, 13)))
        self.assertEqual(expr.days_of_week, tuple(range(7)))
        self.assertFalse(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 1-5/2 1,15,20-22 * *")
        self.assertEqual(expr.minutes, (0, 15, 30, 45))
        self.assertEqual(expr.hours, (1, 3, 5))
        self.assertEqual(expr.days_of_month, (1, 15, 20, 21, 22))
        self.assertTrue(expr.dom_restricted)

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan,Jun-AUG mon-FRI")
        self.assertEqual(expr.months, (1, 6, 7, 8))
        self.assertEqual(expr.days_of_week, (1, 2, 3, 4, 5))

    def test_sunday_is_zero_or_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))
        self.assertEqual(parse_cron("0 0 * * SUN").days_of_week, (0,))

    def test_source_is_normalized(self) -> None:
        self.assertEqual(parse_cron("  0   12 * *  1 ").source, "0 12 * * 1")

    def test_rejects_wrong_field_count(self) -> None:
        for text in ("", "* * * *", "* * * * * *"):
            with self.subTest(text=text), self.assertRaises(CronParseError) as ctx:
                parse_cron(text)
            self.assertIsNone(ctx.exception.field)

    def test_rejects_invalid_syntax_with_structured_errors(self) -> None:
        cases = {
            "5-1 * * * *": ("minute", "5-1"),
            "*/0 * * * *": ("minute", "*/0"),
            "0 1-10/0 * * *": ("hour", "1-10/0"),
            "60 * * * *": ("minute", "60"),
            "0 24 * * *": ("hour", "24"),
            "0 0 0 * *": ("day_of_month", "0"),
            "0 0 * 13 *": ("month", "13"),
            "0 0 * * 8": ("day_of_week", "8"),
            "0 0 * * FRI-MON": ("day_of_week", "FRI-MON"),
            "1,,2 * * * *": ("minute", ""),
            "5/10 * * * *": ("minute", "5/10"),
            "1-2-3 * * * *": ("minute", "1-2-3"),
            "*/ * * * *": ("minute", "*/"),
            "-1 * * * *": ("minute", "-1"),
            "*-5 * * * *": ("minute", "*-5"),
            "0 0 * FOO *": ("month", "FOO"),
            "0 0 * * MONDAY": ("day_of_week", "MONDAY"),
            "0 0 * MON *": ("month", "MON"),
            "0 0 * * JAN": ("day_of_week", "JAN"),
            "0 0 30 2 *": ("day_of_month", "30"),
            "0 0 31 4,6 *": ("day_of_month", "31"),
        }
        for text, (field, token) in cases.items():
            with self.subTest(text=text), self.assertRaises(CronParseError) as ctx:
                parse_cron(text)
            self.assertEqual(ctx.exception.field, field)
            self.assertEqual(ctx.exception.token, token)
            self.assertTrue(ctx.exception.reason)
            self.assertIsInstance(ctx.exception, ValueError)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)  # type: ignore[arg-type]


class TestNextFireTimes(unittest.TestCase):
    def test_every_fifteen_minutes_is_strictly_after_start(self) -> None:
        self.assertEqual(
            next_fire_times("*/15 * * * *", utc(2024, 1, 1, 0, 0), 3),
            [utc(2024, 1, 1, 0, 15), utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 0, 45)],
        )

    def test_seconds_are_truncated(self) -> None:
        self.assertEqual(
            next_fire_times("* * * * *", utc(2024, 1, 1, 0, 0, 59), 1),
            [utc(2024, 1, 1, 0, 1)],
        )

    def test_leap_day_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 FEB *", utc(2024, 3, 1), 3),
            [utc(2028, 2, 29), utc(2032, 2, 29), utc(2036, 2, 29)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 1), [utc(2104, 2, 29)]
        )

    def test_month_lengths(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 31 * *", utc(2024, 1, 31, 12, 0), 3),
            [utc(2024, 3, 31, 12), utc(2024, 5, 31, 12), utc(2024, 7, 31, 12)],
        )

    def test_last_day_of_february(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 28,29 2 *", utc(2023, 1, 1), 3),
            [utc(2023, 2, 28), utc(2024, 2, 28), utc(2024, 2, 29)],
        )

    def test_named_weekdays(self) -> None:
        # 2024-01-01 is a Monday.
        self.assertEqual(
            next_fire_times("30 9 * * MON,WED", utc(2024, 1, 1), 4),
            [
                utc(2024, 1, 1, 9, 30),
                utc(2024, 1, 3, 9, 30),
                utc(2024, 1, 8, 9, 30),
                utc(2024, 1, 10, 9, 30),
            ],
        )

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # Day 13 of the month or any Friday.
        self.assertEqual(
            next_fire_times("0 0 13 * FRI", utc(2024, 9, 1), 4),
            [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)],
        )
        self.assertEqual(
            next_fire_times("0 0 1 * SUN", utc(2024, 9, 28), 3),
            [utc(2024, 9, 29), utc(2024, 10, 1), utc(2024, 10, 6)],
        )

    def test_dom_and_dow_intersect_when_one_starts_with_star(self) -> None:
        # Odd days that are also Mondays.
        self.assertEqual(
            next_fire_times("0 0 */2 * MON", utc(2024, 1, 1), 3),
            [utc(2024, 1, 15), utc(2024, 1, 29), utc(2024, 2, 5)],
        )

    def test_year_boundary(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 1 JAN *", utc(2024, 6, 1), 2),
            [utc(2025, 1, 1), utc(2026, 1, 1)],
        )

    def test_aware_and_naive_inputs_are_treated_as_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        self.assertEqual(
            next_fire_times("0 * * * *", datetime(2024, 1, 1, 2, 30, tzinfo=plus_two), 1),
            [utc(2024, 1, 1, 1)],
        )
        self.assertEqual(
            next_fire_times("0 * * * *", datetime(2024, 1, 1, 0, 30), 1),
            [utc(2024, 1, 1, 1)],
        )

    def test_is_deterministic(self) -> None:
        expr = parse_cron("7 3 * * TUE")
        start = utc(2025, 5, 5)
        self.assertEqual(next_fire_times(expr, start, 10), next_fire_times(expr, start, 10))

    def test_count_validation(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)

    def test_matches(self) -> None:
        expr = parse_cron("0 0 29 2 *")
        self.assertTrue(expr.matches(utc(2024, 2, 29, 0, 0, 30)))
        self.assertFalse(expr.matches(utc(2024, 2, 28)))


class TestSimulate(unittest.TestCase):
    def test_concurrency_peak(self) -> None:
        jobs = [
            Job("backup", "0 * * * *", timedelta(minutes=30)),
            Job("report", "10 * * * *", timedelta(minutes=10)),
            Job("sync", "15 */2 * * *", timedelta(minutes=5)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3))
        self.assertEqual(len(report.runs), 3 + 3 + 2)
        self.assertEqual(report.peak.level, 3)
        self.assertEqual(report.peak.at, utc(2024, 1, 1, 0, 15))
        self.assertEqual(
            [run.job for run in report.peak.runs], ["backup", "report", "sync"]
        )
        self.assertTrue(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job("a", "0 * * * *", timedelta(minutes=30)),
            Job("b", "30 * * * *", timedelta(minutes=30)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak.level, 1)
        self.assertEqual(report.peak.at, utc(2024, 1, 1))

    def test_max_concurrency_limit(self) -> None:
        jobs = [
            Job("a", "0 0 * * *", timedelta(hours=1)),
            Job("b", "30 0 * * *", timedelta(hours=1)),
        ]
        start, end = utc(2024, 1, 1), utc(2024, 1, 2)
        self.assertTrue(simulate(jobs, start, end, max_concurrency=2).ok)
        report = simulate(jobs, start, end, max_concurrency=1)
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_empty_schedule(self) -> None:
        report = simulate([Job("leap", "0 0 29 2 *", timedelta(minutes=1))],
                          utc(2025, 1, 1), utc(2025, 12, 31))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.level, 0)
        self.assertIsNone(report.peak.at)
        self.assertTrue(report.ok)

    def test_maintenance_collisions(self) -> None:
        jobs = [
            Job("nightly", "30 1 * * *", timedelta(hours=1)),
            Job("early", "0 1 * * *", timedelta(hours=1)),
        ]
        windows = [MaintenanceWindow("patching", "0 2 * * SUN", timedelta(hours=2))]
        # 2024-01-07 is a Sunday.
        report = simulate(jobs, utc(2024, 1, 5), utc(2024, 1, 9), windows)
        self.assertEqual(len(report.collisions), 1)
        collision = report.collisions[0]
        self.assertEqual(collision.run.job, "nightly")
        self.assertEqual(collision.run.start, utc(2024, 1, 7, 1, 30))
        self.assertEqual(collision.window.window, "patching")
        self.assertEqual(collision.window.start, utc(2024, 1, 7, 2))
        self.assertEqual(collision.window.end, utc(2024, 1, 7, 4))
        self.assertFalse(report.ok)

    def test_window_open_before_horizon_still_collides(self) -> None:
        jobs = [Job("tick", "*/30 * * * *", timedelta(minutes=5))]
        windows = [MaintenanceWindow("freeze", "0 23 * * *", timedelta(hours=2))]
        report = simulate(jobs, utc(2024, 1, 2), utc(2024, 1, 2, 2), windows)
        self.assertEqual(
            [c.run.start for c in report.collisions],
            [utc(2024, 1, 2, 0), utc(2024, 1, 2, 0, 30)],
        )
        self.assertEqual(report.collisions[0].window.start, utc(2024, 1, 1, 23))

    def test_leap_day_maintenance_window(self) -> None:
        jobs = [Job("daily", "0 6 * * *", timedelta(minutes=10))]
        windows = [MaintenanceWindow("leap", "0 0 29 FEB *", timedelta(days=1))]
        report = simulate(jobs, utc(2023, 1, 1), utc(2025, 1, 1), windows)
        self.assertEqual(
            [c.run.start for c in report.collisions], [utc(2024, 2, 29, 6)]
        )

    def test_minimum_gap_violations(self) -> None:
        jobs = [
            Job("etl", "0,40 */2 * * *", timedelta(minutes=30), min_gap=timedelta(minutes=15)),
            Job("free", "0,40 */2 * * *", timedelta(minutes=30)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 4))
        self.assertEqual(
            [(v.previous.start, v.following.start, v.gap) for v in report.gap_violations],
            [
                (utc(2024, 1, 1, 0), utc(2024, 1, 1, 0, 40), timedelta(minutes=10)),
                (utc(2024, 1, 1, 2), utc(2024, 1, 1, 2, 40), timedelta(minutes=10)),
            ],
        )
        self.assertTrue(all(v.job == "etl" for v in report.gap_violations))
        self.assertTrue(all(v.required == timedelta(minutes=15) for v in report.gap_violations))
        self.assertFalse(report.ok)

    def test_self_overlap_is_a_gap_violation(self) -> None:
        job = Job("slow", "*/10 * * * *", timedelta(minutes=15), min_gap=timedelta(0))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)] * 2)

    def test_validation(self) -> None:
        with self.assertRaises(CronParseError):
            Job("bad", "* * *", timedelta(minutes=1))
        with self.assertRaises(CronParseError):
            MaintenanceWindow("bad", "0 0 31 2 *", timedelta(hours=1))
        with self.assertRaises(ScheduleError):
            Job("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ScheduleError):
            Job("", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            Job("neg", "* * * * *", timedelta(minutes=1), min_gap=timedelta(minutes=-1))
        job = Job("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            simulate([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ScheduleError):
            simulate([job], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ScheduleError):
            simulate([job], utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
