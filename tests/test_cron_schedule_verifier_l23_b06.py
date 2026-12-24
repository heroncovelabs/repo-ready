import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    Job,
    MaintenanceWindow,
    simulate_schedule,
)

UTC = timezone.utc


def utc(*parts):
    return datetime(*parts, tzinfo=UTC)


def minutes(count):
    return timedelta(minutes=count)


class TestParseCron(unittest.TestCase):
    def test_star_covers_full_range(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, tuple(range(60)))
        self.assertEqual(cron.hours, tuple(range(24)))
        self.assertEqual(cron.days_of_month, tuple(range(1, 32)))
        self.assertEqual(cron.months, tuple(range(1, 13)))
        self.assertEqual(cron.days_of_week, tuple(range(7)))
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        cron = parse_cron("*/15 1-10/3 5/10 1,6-7 *")
        self.assertEqual(cron.minutes, (0, 15, 30, 45))
        self.assertEqual(cron.hours, (1, 4, 7, 10))
        self.assertEqual(cron.days_of_month, (5, 15, 25))
        self.assertEqual(cron.months, (1, 6, 7))

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan,Jul,DEC Mon-fri")
        self.assertEqual(cron.months, (1, 7, 12))
        self.assertEqual(cron.days_of_week, (1, 2, 3, 4, 5))

    def test_sunday_is_zero_or_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * SUN").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))

    def test_overlapping_list_items_are_deduplicated(self) -> None:
        self.assertEqual(parse_cron("1,1,0-2 * * * *").minutes, (0, 1, 2))

    def test_extra_whitespace_is_accepted(self) -> None:
        self.assertEqual(parse_cron("  0\t12  * * * ").hours, (12,))


class TestParseErrors(unittest.TestCase):
    CASES = [
        ("* * * *", None, None),
        ("* * * * * *", None, None),
        ("", None, None),
        ("60 * * * *", "minute", "60"),
        ("* 24 * * *", "hour", "24"),
        ("* * 0 * *", "day_of_month", "0"),
        ("* * * 13 *", "month", "13"),
        ("* * * * 8", "day_of_week", "8"),
        ("5-1 * * * *", "minute", "5-1"),
        ("* * * DEC-JAN *", "month", "DEC-JAN"),
        ("*/0 * * * *", "minute", "*/0"),
        ("* 1-5/0 * * *", "hour", "1-5/0"),
        ("*/x * * * *", "minute", "*/x"),
        ("*/ * * * *", "minute", "*/"),
        ("1,,2 * * * *", "minute", "1,,2"),
        ("1-2-3 * * * *", "minute", "2-3"),
        ("-5 * * * *", "minute", ""),
        ("a * * * *", "minute", "a"),
        ("MON * * * *", "minute", "MON"),
        ("* * * FOO *", "month", "FOO"),
        ("* * * * MONDAY", "day_of_week", "MONDAY"),
        ("* * * JAN *x", "day_of_week", "*x"),
        ("1.5 * * * *", "minute", "1.5"),
    ]

    def test_invalid_expressions_raise_structured_errors(self) -> None:
        for expression, field, token in self.CASES:
            with self.subTest(expression=expression):
                with self.assertRaises(CronParseError) as caught:
                    parse_cron(expression)
                error = caught.exception
                self.assertIsInstance(error, ValueError)
                self.assertEqual(error.field, field)
                self.assertEqual(error.token, token)
                self.assertEqual(error.expression, expression)
                self.assertTrue(error.reason)

    def test_zero_step_reason(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("*/0 * * * *")
        self.assertIn("greater than zero", caught.exception.reason)

    def test_inverted_range_reason(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("* 10-2 * * *")
        self.assertIn("range start", caught.exception.reason)

    def test_to_dict(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("* * * * 9")
        self.assertEqual(
            caught.exception.to_dict(),
            {
                "expression": "* * * * 9",
                "field": "day_of_week",
                "token": "9",
                "reason": "value out of range 0-7",
            },
        )


class TestNextFireTimes(unittest.TestCase):
    def test_leap_day_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 29 2 *", utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        self.assertEqual(next_fire_times("0 0 29 FEB *", utc(2097, 1, 1), 1), [utc(2104, 2, 29)])

    def test_day_31_skips_short_months(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2024, 1, 1), 4),
            [utc(2024, 1, 31), utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31)],
        )

    def test_impossible_date_never_fires(self) -> None:
        self.assertEqual(next_fire_times("0 0 30 2 *", utc(2024, 1, 1), 3), [])

    def test_named_weekdays(self) -> None:
        # 2024-01-05 is a Friday.
        self.assertEqual(
            next_fire_times("30 9 * * MON-FRI", utc(2024, 1, 5, 10), 3),
            [utc(2024, 1, 8, 9, 30), utc(2024, 1, 9, 9, 30), utc(2024, 1, 10, 9, 30)],
        )
        self.assertEqual(
            next_fire_times("0 0 * * sat,SUN", utc(2024, 1, 1), 3),
            [utc(2024, 1, 6), utc(2024, 1, 7), utc(2024, 1, 13)],
        )

    def test_dom_dow_union_when_both_restricted(self) -> None:
        # Fridays in September 2024 plus the 13th (a Sunday in October).
        self.assertEqual(
            next_fire_times("0 0 13 * FRI", utc(2024, 9, 1), 7),
            [
                utc(2024, 9, 6),
                utc(2024, 9, 13),
                utc(2024, 9, 20),
                utc(2024, 9, 27),
                utc(2024, 10, 4),
                utc(2024, 10, 11),
                utc(2024, 10, 13),
            ],
        )

    def test_star_prefixed_dom_intersects_with_dow(self) -> None:
        # Days 1, 11, 21, 31 that are also Mondays: 2024-01-01, 2024-03-11.
        self.assertEqual(
            next_fire_times("0 0 */10 * MON", utc(2023, 12, 31), 2),
            [utc(2024, 1, 1), utc(2024, 3, 11)],
        )

    def test_start_is_exclusive_and_seconds_round_up(self) -> None:
        self.assertEqual(next_fire_times("0 * * * *", utc(2024, 1, 1, 5), 1), [utc(2024, 1, 1, 6)])
        self.assertEqual(
            next_fire_times("* * * * *", utc(2024, 1, 1, 5, 0, 30), 1), [utc(2024, 1, 1, 5, 1)]
        )

    def test_inclusive_iteration(self) -> None:
        times = iter_fire_times("0 * * * *", utc(2024, 1, 1, 5), inclusive=True)
        self.assertEqual(next(times), utc(2024, 1, 1, 5))

    def test_rolls_over_year_end(self) -> None:
        self.assertEqual(
            next_fire_times("59 23 31 12 *", utc(2024, 12, 31, 23, 59), 1),
            [utc(2025, 12, 31, 23, 59)],
        )

    def test_naive_and_aware_starts_are_utc(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 * * *", datetime(2024, 1, 1, 12), 1), [utc(2024, 1, 2)]
        )
        plus_two = timezone(timedelta(hours=2))
        # 01:00+02:00 is 23:00 UTC on the previous day.
        self.assertEqual(
            next_fire_times("30 23 * * *", datetime(2024, 1, 1, 1, tzinfo=plus_two), 1),
            [utc(2023, 12, 31, 23, 30)],
        )

    def test_results_are_deterministic_and_sorted(self) -> None:
        first = next_fire_times("*/7 */5 1,15 * MON", utc(2024, 1, 1), 50)
        self.assertEqual(first, next_fire_times("*/7 */5 1,15 * MON", utc(2024, 1, 1), 50))
        self.assertEqual(first, sorted(set(first)))
        self.assertTrue(all(moment.tzinfo is UTC for moment in first))

    def test_count_validation(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)


class TestSimulateSchedule(unittest.TestCase):
    START = utc(2024, 1, 1)
    END = utc(2024, 1, 1, 6)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 * * * *", minutes(30)),
            Job("report", "15 * * * *", minutes(30)),
            Job("cleanup", "20 2 * * *", minutes(5)),
        ]
        report = simulate_schedule(jobs, self.START, self.END)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2024, 1, 1, 2, 20))
        self.assertEqual(report.peak.jobs, ("backup", "cleanup", "report"))
        self.assertEqual(len(report.runs), 13)
        self.assertEqual(report.runs, tuple(sorted(report.runs, key=lambda r: (r.start, r.job))))

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        report = simulate_schedule([Job("hourly", "0 * * * *", minutes(60))], self.START, self.END)
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, self.START)

    def test_simultaneous_starts_count_together(self) -> None:
        jobs = [Job("a", "0 3 * * *", minutes(1)), Job("b", "0 3 * * *", minutes(1))]
        report = simulate_schedule(jobs, self.START, self.END)
        self.assertEqual((report.peak.count, report.peak.at), (2, utc(2024, 1, 1, 3)))
        self.assertEqual(report.peak.jobs, ("a", "b"))

    def test_no_runs_gives_empty_peak(self) -> None:
        report = simulate_schedule([Job("never", "0 0 30 2 *", minutes(5))], self.START, self.END)
        self.assertEqual(report.runs, ())
        self.assertEqual((report.peak.count, report.peak.at, report.peak.jobs), (0, None, ()))
        self.assertTrue(report.ok)

    def test_max_concurrency_limit(self) -> None:
        jobs = [Job("a", "0 * * * *", minutes(30)), Job("b", "10 * * * *", minutes(30))]
        self.assertFalse(simulate_schedule(jobs, self.START, self.END, max_concurrency=1).ok)
        self.assertTrue(simulate_schedule(jobs, self.START, self.END, max_concurrency=2).ok)

    def test_maintenance_window_collisions(self) -> None:
        window = MaintenanceWindow("db-upgrade", utc(2024, 1, 1, 2), utc(2024, 1, 1, 3))
        jobs = [
            Job("early", "55 1 * * *", minutes(10)),
            Job("touching", "50 1 * * *", minutes(10)),
            Job("inside", "30 2 * * *", minutes(5)),
            Job("after", "0 3 * * *", minutes(5)),
        ]
        report = simulate_schedule(jobs, self.START, self.END, windows=[window])
        self.assertEqual(
            [(c.run.job, c.run.start, c.window.name) for c in report.collisions],
            [
                ("early", utc(2024, 1, 1, 1, 55), "db-upgrade"),
                ("inside", utc(2024, 1, 1, 2, 30), "db-upgrade"),
            ],
        )
        self.assertFalse(report.ok)

    def test_maintenance_window_in_other_timezone(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        window = MaintenanceWindow(
            "patch", datetime(2024, 1, 1, 5, tzinfo=plus_one), datetime(2024, 1, 1, 6, tzinfo=plus_one)
        )
        report = simulate_schedule(
            [Job("job", "30 4 * * *", minutes(5))], self.START, self.END, windows=[window]
        )
        self.assertEqual(len(report.collisions), 1)
        self.assertEqual(report.collisions[0].window.start, utc(2024, 1, 1, 4))

    def test_min_gap_violations(self) -> None:
        job = Job("sync", "*/10 0 * * *", minutes(8), min_gap=minutes(5))
        report = simulate_schedule([job], self.START, utc(2024, 1, 1, 0, 30))
        self.assertEqual(len(report.gap_violations), 2)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "sync")
        self.assertEqual(violation.gap, minutes(2))
        self.assertEqual(violation.required, minutes(5))
        self.assertEqual(violation.previous.start, self.START)
        self.assertEqual(violation.following.start, utc(2024, 1, 1, 0, 10))
        self.assertFalse(report.ok)

    def test_self_overlap_reports_negative_gap(self) -> None:
        job = Job("slow", "*/10 0 * * *", minutes(15), min_gap=timedelta(0))
        report = simulate_schedule([job], self.START, utc(2024, 1, 1, 0, 20))
        self.assertEqual([v.gap for v in report.gap_violations], [minutes(-5)])

    def test_gap_not_checked_without_min_gap(self) -> None:
        job = Job("slow", "*/10 0 * * *", minutes(15))
        self.assertEqual(simulate_schedule([job], self.START, self.END).gap_violations, ())

    def test_runs_are_limited_to_half_open_horizon(self) -> None:
        report = simulate_schedule([Job("h", "0 * * * *", minutes(1))], self.START, self.END)
        self.assertEqual(report.runs[0].start, self.START)
        self.assertEqual(report.runs[-1].start, utc(2024, 1, 1, 5))

    def test_leap_day_job_in_simulation(self) -> None:
        report = simulate_schedule(
            [Job("leap", "0 0 29 2 *", minutes(1))], utc(2023, 1, 1), utc(2029, 1, 1)
        )
        self.assertEqual([run.start for run in report.runs], [utc(2024, 2, 29), utc(2028, 2, 29)])

    def test_invalid_inputs(self) -> None:
        job = Job("a", "* * * * *", minutes(1))
        with self.assertRaises(ValueError):
            simulate_schedule([job], self.END, self.START)
        with self.assertRaises(ValueError):
            simulate_schedule([job, job], self.START, self.END)
        with self.assertRaises(ValueError):
            simulate_schedule([Job("z", "* * * * *", timedelta(0))], self.START, self.END)
        with self.assertRaises(ValueError):
            simulate_schedule([job], self.START, self.END, max_concurrency=0)
        with self.assertRaises(ValueError):
            simulate_schedule(
                [job], self.START, self.END, windows=[MaintenanceWindow("w", self.END, self.START)]
            )
        with self.assertRaises(CronParseError):
            simulate_schedule([Job("bad", "*/0 * * * *", minutes(1))], self.START, self.END)

    def test_accepts_preparsed_expression(self) -> None:
        job = Job("parsed", parse_cron("0 1 * * *"), minutes(5))
        report = simulate_schedule([job], self.START, self.END)
        self.assertEqual([run.start for run in report.runs], [utc(2024, 1, 1, 1)])


if __name__ == "__main__":
    unittest.main()
