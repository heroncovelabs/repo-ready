import datetime as dt
import json
import unittest

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    JobSpec,
    MaintenanceWindow,
    simulate_schedule,
)

UTC = dt.timezone.utc


def utc(*args: int) -> dt.datetime:
    return dt.datetime(*args, tzinfo=UTC)


def minutes(count: int) -> dt.timedelta:
    return dt.timedelta(minutes=count)


class TestParseCron(unittest.TestCase):
    def test_wildcards_expand_full_ranges(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, frozenset(range(60)))
        self.assertEqual(cron.hours, frozenset(range(24)))
        self.assertEqual(cron.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(cron.months, frozenset(range(1, 13)))
        self.assertEqual(cron.days_of_week, frozenset(range(7)))
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(cron.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(cron.hours, frozenset({9, 13, 17}))
        self.assertEqual(cron.days_of_month, frozenset({1, 15, 20, 21, 22}))
        self.assertTrue(cron.dom_restricted)

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan-MAR,Dec mon-fri")
        self.assertEqual(cron.months, frozenset({1, 2, 3, 12}))
        self.assertEqual(cron.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_sunday_as_seven_is_normalized(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_extra_whitespace_is_tolerated(self) -> None:
        self.assertEqual(parse_cron("  5   4 * *  SUN ").source, "5 4 * * SUN")

    def test_invalid_syntax_raises_structured_errors(self) -> None:
        cases = {
            "* * * *": ("expression", "expected 5"),
            "* * * * * *": ("expression", "expected 5"),
            "@daily": ("expression", "expected 5"),
            "60 * * * *": ("minute", "outside 0-59"),
            "* 24 * * *": ("hour", "outside 0-23"),
            "* * 0 * *": ("day_of_month", "outside 1-31"),
            "* * * 13 *": ("month", "outside 1-12"),
            "* * * * 8": ("day_of_week", "outside 0-7"),
            "30-10 * * * *": ("minute", "after end"),
            "* * * NOV-FEB *": ("month", "after end"),
            "*/0 * * * *": ("minute", "zero"),
            "* 1-5/0 * * *": ("hour", "zero"),
            "*/x * * * *": ("minute", "positive integer"),
            "*/ * * * *": ("minute", "positive integer"),
            "5/10 * * * *": ("minute", "requires"),
            "1,,2 * * * *": ("minute", "empty"),
            "1, * * * *": ("minute", "empty"),
            "-5 * * * *": ("minute", "invalid value"),
            "1-2-3 * * * *": ("minute", "invalid value"),
            "* * * * FUNDAY": ("day_of_week", "invalid value"),
            "* * MON * *": ("day_of_month", "invalid value"),
            "* * * * */2/3": ("day_of_week", "positive integer"),
        }
        for expression, (field, reason) in cases.items():
            with self.subTest(expression=expression):
                with self.assertRaises(CronParseError) as caught:
                    parse_cron(expression)
                self.assertEqual(caught.exception.field, field)
                self.assertIn(reason, caught.exception.reason)
                self.assertIsInstance(caught.exception, ValueError)

    def test_parse_error_to_dict(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("*/0 * * * *")
        self.assertEqual(
            caught.exception.to_dict(),
            {"field": "minute", "token": "*/0", "reason": "step must not be zero"},
        )


class TestFireTimes(unittest.TestCase):
    def test_next_fire_times_is_exclusive_by_default(self) -> None:
        self.assertEqual(
            next_fire_times("*/30 * * * *", utc(2026, 1, 1, 0, 0), 3),
            [utc(2026, 1, 1, 0, 30), utc(2026, 1, 1, 1, 0), utc(2026, 1, 1, 1, 30)],
        )
        self.assertEqual(
            next_fire_times("*/30 * * * *", utc(2026, 1, 1, 0, 0), 1, inclusive=True),
            [utc(2026, 1, 1, 0, 0)],
        )

    def test_partial_minutes_round_up(self) -> None:
        start = dt.datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC)
        self.assertEqual(
            next_fire_times("0 * * * *", start, 1, inclusive=True),
            [utc(2026, 1, 1, 1, 0)],
        )

    def test_non_utc_start_is_converted(self) -> None:
        plus_two = dt.timezone(dt.timedelta(hours=2))
        start = dt.datetime(2026, 1, 1, 1, 30, tzinfo=plus_two)  # 23:30 UTC prior day
        self.assertEqual(next_fire_times("0 0 * * *", start, 1), [utc(2026, 1, 1)])

    def test_naive_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", dt.datetime(2026, 1, 1), 1)

    def test_leap_day_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 29 FEB *", utc(2025, 1, 1), 3),
            [utc(2028, 2, 29, 12), utc(2032, 2, 29, 12), utc(2036, 2, 29, 12)],
        )

    def test_leap_day_skips_gregorian_century(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 1),
            [utc(2104, 2, 29)],
        )

    def test_day_31_skips_short_months(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2026, 1, 1), 4),
            [utc(2026, 1, 31), utc(2026, 3, 31), utc(2026, 5, 31), utc(2026, 7, 31)],
        )

    def test_named_weekdays(self) -> None:
        # 2026-01-01 is a Thursday.
        self.assertEqual(
            next_fire_times("30 8 * * MON,FRI", utc(2026, 1, 1), 3),
            [utc(2026, 1, 2, 8, 30), utc(2026, 1, 5, 8, 30), utc(2026, 1, 9, 8, 30)],
        )

    def test_dom_dow_union_when_both_restricted(self) -> None:
        # 13th of the month OR any Friday.
        self.assertEqual(
            next_fire_times("0 0 13 * FRI", utc(2026, 1, 1), 4),
            [utc(2026, 1, 2), utc(2026, 1, 9), utc(2026, 1, 13), utc(2026, 1, 16)],
        )

    def test_dom_dow_intersection_when_one_is_star(self) -> None:
        # "*/2" counts as unrestricted, so odd days that are also Sundays.
        self.assertEqual(
            next_fire_times("0 0 */2 * SUN", utc(2026, 1, 1), 3),
            [utc(2026, 1, 11), utc(2026, 1, 25), utc(2026, 2, 1)],
        )

    def test_year_rollover(self) -> None:
        self.assertEqual(
            next_fire_times("59 23 31 DEC *", utc(2026, 12, 31, 23, 59), 1),
            [utc(2027, 12, 31, 23, 59)],
        )

    def test_impossible_expression_never_fires(self) -> None:
        with self.assertRaisesRegex(ValueError, "never fires"):
            next_fire_times("0 0 30 FEB *", utc(2026, 1, 1), 1)
        self.assertEqual(list(iter_fire_times("0 0 31 APR *", utc(2026, 1, 1))), [])

    def test_matches(self) -> None:
        cron = parse_cron("0 0 29 2 *")
        self.assertTrue(cron.matches(utc(2028, 2, 29)))
        self.assertFalse(cron.matches(utc(2028, 2, 29, 0, 1)))

    def test_count_validation(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2026, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2026, 1, 1), -1)


class TestSimulateSchedule(unittest.TestCase):
    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            JobSpec("backup", "0 * * * *", minutes(30)),
            JobSpec("reindex", "15 * * * *", minutes(30)),
            JobSpec("report", "20 2 * * *", minutes(5)),
        ]
        report = simulate_schedule(jobs, utc(2026, 1, 1), utc(2026, 1, 1, 6))
        self.assertEqual(len(report.runs), 13)
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(len(report.peaks), 1)
        peak = report.peaks[0]
        self.assertEqual((peak.start, peak.end), (utc(2026, 1, 1, 2, 20), utc(2026, 1, 1, 2, 25)))
        self.assertEqual(peak.jobs, ("backup", "reindex", "report"))
        self.assertTrue(report.ok)
        self.assertFalse(
            simulate_schedule(jobs, utc(2026, 1, 1), utc(2026, 1, 1, 6), max_concurrency=2).ok
        )

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            JobSpec("a", "0 * * * *", minutes(30)),
            JobSpec("b", "30 * * * *", minutes(30)),
        ]
        report = simulate_schedule(jobs, utc(2026, 1, 1), utc(2026, 1, 1, 2))
        self.assertEqual(report.peak_concurrency, 1)
        self.assertEqual(report.gap_violations, ())

    def test_maintenance_collisions(self) -> None:
        jobs = [
            JobSpec("backup", "0 */2 * * *", minutes(45)),
            JobSpec("cleanup", "50 * * * *", minutes(5)),
        ]
        window = MaintenanceWindow("patching", utc(2026, 1, 1, 1, 30), utc(2026, 1, 1, 2, 30))
        report = simulate_schedule(
            jobs, utc(2026, 1, 1), utc(2026, 1, 1, 4), maintenance_windows=[window]
        )
        collided = [(c.run.job, c.run.start, c.overlap_start, c.overlap_end) for c in report.collisions]
        self.assertEqual(
            collided,
            [
                ("cleanup", utc(2026, 1, 1, 1, 50), utc(2026, 1, 1, 1, 50), utc(2026, 1, 1, 1, 55)),
                ("backup", utc(2026, 1, 1, 2), utc(2026, 1, 1, 2), utc(2026, 1, 1, 2, 30)),
            ],
        )
        self.assertFalse(report.ok)

    def test_run_ending_at_window_start_does_not_collide(self) -> None:
        jobs = [JobSpec("backup", "0 1 * * *", minutes(30))]
        window = MaintenanceWindow("patching", utc(2026, 1, 1, 1, 30), utc(2026, 1, 1, 2))
        report = simulate_schedule(
            jobs, utc(2026, 1, 1), utc(2026, 1, 2), maintenance_windows=[window]
        )
        self.assertEqual(report.collisions, ())

    def test_minimum_gap_violations(self) -> None:
        jobs = [JobSpec("sync", "*/20 * * * *", minutes(15))]
        start, end = utc(2026, 1, 1), utc(2026, 1, 1, 1)
        self.assertEqual(simulate_schedule(jobs, start, end).gap_violations, ())
        report = simulate_schedule(jobs, start, end, min_gap=minutes(10))
        self.assertEqual(len(report.gap_violations), 2)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "sync")
        self.assertEqual(violation.gap, minutes(5))
        self.assertEqual(violation.following.start, utc(2026, 1, 1, 0, 20))
        self.assertFalse(report.ok)

    def test_self_overlap_is_gap_violation(self) -> None:
        jobs = [JobSpec("slow", "*/10 * * * *", minutes(15))]
        report = simulate_schedule(jobs, utc(2026, 1, 1), utc(2026, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [minutes(-5), minutes(-5)])
        self.assertEqual(report.peak_concurrency, 2)
        self.assertEqual(report.peaks[0].jobs, ("slow", "slow"))

    def test_leap_day_job_in_simulation(self) -> None:
        jobs = [JobSpec("leap", "0 0 29 FEB *", minutes(10))]
        report = simulate_schedule(jobs, utc(2027, 1, 1), utc(2029, 1, 1))
        self.assertEqual([run.start for run in report.runs], [utc(2028, 2, 29)])

    def test_report_is_json_serializable(self) -> None:
        jobs = [JobSpec("a", "0 0 * * *", minutes(90))]
        window = MaintenanceWindow("w", utc(2026, 1, 1, 1), utc(2026, 1, 1, 2))
        report = simulate_schedule(
            jobs, utc(2026, 1, 1), utc(2026, 1, 2), maintenance_windows=[window]
        )
        data = json.loads(json.dumps(report.to_dict()))
        self.assertFalse(data["ok"])
        self.assertEqual(data["collisions"][0]["window"], "w")
        self.assertEqual(data["peak_concurrency"], 1)

    def test_empty_schedule(self) -> None:
        report = simulate_schedule([], utc(2026, 1, 1), utc(2026, 1, 2))
        self.assertEqual((report.runs, report.peak_concurrency, report.peaks), ((), 0, ()))
        self.assertTrue(report.ok)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            JobSpec("bad", "61 * * * *", minutes(1))
        with self.assertRaises(ValueError):
            JobSpec("zero", "* * * * *", minutes(0))
        with self.assertRaises(ValueError):
            MaintenanceWindow("w", utc(2026, 1, 2), utc(2026, 1, 1))
        with self.assertRaises(ValueError):
            simulate_schedule([], utc(2026, 1, 2), utc(2026, 1, 1))
        dup = [JobSpec("x", "* * * * *", minutes(1))] * 2
        with self.assertRaises(ValueError):
            simulate_schedule(dup, utc(2026, 1, 1), utc(2026, 1, 2))


if __name__ == "__main__":
    unittest.main()
