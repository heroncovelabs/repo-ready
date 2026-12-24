import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_c06 import (
    MaintenanceWindow,
    ScheduledJob,
    ScheduleError,
    concurrency_profile,
    simulate_runs,
    verify_schedule,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_wildcards_ranges_steps_and_lists(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15,31 * 1-5")
        self.assertEqual(cron.minutes, {0, 15, 30, 45})
        self.assertEqual(cron.hours, {9, 13, 17})
        self.assertEqual(cron.days_of_month, {1, 15, 31})
        self.assertEqual(cron.months, set(range(1, 13)))
        self.assertEqual(cron.days_of_week, {1, 2, 3, 4, 5})
        self.assertFalse(cron.day_of_month_wildcard)
        self.assertFalse(cron.day_of_week_wildcard)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, {50, 55})

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan-Mar,DEC mon,Wed-FRI")
        self.assertEqual(cron.months, {1, 2, 3, 12})
        self.assertEqual(cron.days_of_week, {1, 3, 4, 5})

    def test_sunday_may_be_zero_seven_or_named(self) -> None:
        for field in ("0", "7", "SUN", "sun"):
            with self.subTest(field=field):
                self.assertEqual(parse_cron(f"0 0 * * {field}").days_of_week, {0})
        self.assertEqual(parse_cron("0 0 * * *").days_of_week, set(range(7)))

    def test_whitespace_is_normalized_in_source(self) -> None:
        self.assertEqual(parse_cron("  0\t0  * *  * ").source, "0 0 * * *")

    def test_rejects_invalid_syntax_with_structured_errors(self) -> None:
        cases = {
            "": "expression",
            "* * * *": "expression",
            "* * * * * *": "expression",
            "@daily": "expression",
            "60 * * * *": "minute",
            "-1 * * * *": "minute",
            "+1 * * * *": "minute",
            "a * * * *": "minute",
            "1,,2 * * * *": "minute",
            "1, * * * *": "minute",
            "1- * * * *": "minute",
            "1-2-3 * * * *": "minute",
            "*/ * * * *": "minute",
            "* 24 * * *": "hour",
            "* * 0 * *": "day_of_month",
            "* * 32 * *": "day_of_month",
            "* * * 13 *": "month",
            "* * * FOO *": "month",
            "* * * MON *": "month",
            "* * * * 8": "day_of_week",
            "* * * * JAN": "day_of_week",
            "* * * * MONDAY": "day_of_week",
        }
        for expression, field in cases.items():
            with self.subTest(expression=expression):
                with self.assertRaises(CronParseError) as caught:
                    parse_cron(expression)
                self.assertEqual(caught.exception.field, field)
                self.assertTrue(caught.exception.reason)

    def test_rejects_reversed_ranges(self) -> None:
        for expression, field, value in (
            ("5-1 * * * *", "minute", "5-1"),
            ("* * * DEC-JAN *", "month", "DEC-JAN"),
            ("* * * * MON-SUN", "day_of_week", "MON-SUN"),
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(CronParseError) as caught:
                    parse_cron(expression)
                self.assertEqual(caught.exception.field, field)
                self.assertEqual(caught.exception.value, value)
                self.assertIn("exceeds", caught.exception.reason)

    def test_rejects_zero_steps(self) -> None:
        for expression in ("*/0 * * * *", "* 1-5/0 * * *", "* * * */00 *"):
            with self.subTest(expression=expression):
                with self.assertRaises(CronParseError) as caught:
                    parse_cron(expression)
                self.assertIn("step", caught.exception.reason)

    def test_rejects_days_that_never_exist(self) -> None:
        for expression in ("0 0 30 2 *", "0 0 31 4,6,9,11 *", "0 0 30,31 FEB *"):
            with self.subTest(expression=expression):
                with self.assertRaises(CronParseError) as caught:
                    parse_cron(expression)
                self.assertEqual(caught.exception.field, "day_of_month")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)  # type: ignore[arg-type]

    def test_error_message_names_field_and_value(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("* 25 * * *")
        self.assertEqual(str(caught.exception), "hour: value 25 outside 0-23 in '25'")


class TestNextFireTimes(unittest.TestCase):
    def test_leap_day_schedule_skips_non_leap_years(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 29 2 *", utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)],
        )

    def test_leap_day_schedule_skips_century_non_leap_year(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 FEB *", utc(2096, 3, 1), 1), [utc(2104, 2, 29)]
        )

    def test_day_31_skips_short_months(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2024, 1, 1), 5),
            [utc(2024, 1, 31), utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31), utc(2024, 8, 31)],
        )

    def test_last_february_days_in_leap_and_common_years(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 28,29 2 *", utc(2023, 1, 1), 3),
            [utc(2023, 2, 28), utc(2024, 2, 28), utc(2024, 2, 29)],
        )

    def test_named_weekdays(self) -> None:
        # 2024-06-01 is a Saturday.
        self.assertEqual(
            next_fire_times("30 9 * * MON-FRI", utc(2024, 6, 1), 6),
            [
                utc(2024, 6, 3, 9, 30),
                utc(2024, 6, 4, 9, 30),
                utc(2024, 6, 5, 9, 30),
                utc(2024, 6, 6, 9, 30),
                utc(2024, 6, 7, 9, 30),
                utc(2024, 6, 10, 9, 30),
            ],
        )
        self.assertEqual(
            next_fire_times("0 0 * * sat,SUN", utc(2024, 6, 3), 2),
            [utc(2024, 6, 8), utc(2024, 6, 9)],
        )

    def test_restricted_dom_and_dow_use_union(self) -> None:
        # 2024-09-01 is a Sunday; fires on every Friday and on every 13th.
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

    def test_star_prefixed_day_field_uses_intersection(self) -> None:
        # Odd days of the month that are also Mondays.
        self.assertEqual(
            next_fire_times("0 0 */2 * MON", utc(2024, 9, 1), 3),
            [utc(2024, 9, 9), utc(2024, 9, 23), utc(2024, 10, 7)],
        )

    def test_start_is_exclusive_and_seconds_round_up(self) -> None:
        self.assertEqual(
            next_fire_times("0 * * * *", utc(2024, 1, 1, 10), 1), [utc(2024, 1, 1, 11)]
        )
        self.assertEqual(
            next_fire_times("* * * * *", utc(2024, 1, 1, 10, 0, 30), 1),
            [utc(2024, 1, 1, 10, 1)],
        )

    def test_inclusive_iteration_yields_matching_start(self) -> None:
        fire_times = iter_fire_times("0 * * * *", utc(2024, 1, 1, 10), inclusive=True)
        self.assertEqual(next(fire_times), utc(2024, 1, 1, 10))

    def test_crosses_year_boundary(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 1 JAN *", utc(2024, 12, 31, 23, 59), 2),
            [utc(2025, 1, 1), utc(2026, 1, 1)],
        )

    def test_naive_and_offset_inputs_are_treated_as_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        self.assertEqual(
            next_fire_times("0 0 * * *", datetime(2024, 1, 1, 1, 0, tzinfo=plus_two), 1),
            [utc(2024, 1, 1)],
        )
        result = next_fire_times("0 0 * * *", datetime(2024, 1, 1, 1, 0), 1)
        self.assertEqual(result, [utc(2024, 1, 2)])
        self.assertEqual(result[0].tzinfo, timezone.utc)

    def test_iteration_is_deterministic(self) -> None:
        cron = parse_cron("*/7 */5 1-10 * TUE")
        start = utc(2024, 2, 27)
        self.assertEqual(next_fire_times(cron, start, 50), next_fire_times(cron, start, 50))

    def test_matches(self) -> None:
        cron = parse_cron("15 8 * * MON")
        self.assertTrue(cron.matches(utc(2024, 6, 3, 8, 15, 42)))
        self.assertFalse(cron.matches(utc(2024, 6, 4, 8, 15)))

    def test_count_validation(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])
        for bad in (-1, 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_fire_times("* * * * *", utc(2024, 1, 1), bad)  # type: ignore[arg-type]


class TestSimulateRuns(unittest.TestCase):
    def test_runs_start_within_half_open_horizon(self) -> None:
        job = ScheduledJob("hourly", "0 * * * *", timedelta(minutes=10))
        runs = simulate_runs([job], utc(2024, 1, 1, 0), utc(2024, 1, 1, 3))
        self.assertEqual([run.start for run in runs], [utc(2024, 1, 1, h) for h in range(3)])
        self.assertEqual(runs[0].end, utc(2024, 1, 1, 0, 10))

    def test_rejects_duplicate_names_and_empty_horizon(self) -> None:
        job = ScheduledJob("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            simulate_runs([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ScheduleError):
            simulate_runs([job], utc(2024, 1, 1), utc(2024, 1, 1))

    def test_job_validation(self) -> None:
        with self.assertRaises(CronParseError):
            ScheduledJob("bad", "* * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            ScheduledJob("", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleError):
            ScheduledJob("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ScheduleError):
            ScheduledJob("gap", "* * * * *", timedelta(minutes=1), min_gap=timedelta(minutes=-1))
        with self.assertRaises(ScheduleError):
            MaintenanceWindow("w", utc(2024, 1, 1, 2), utc(2024, 1, 1, 1))


class TestVerifySchedule(unittest.TestCase):
    start = utc(2024, 1, 1)
    end = utc(2024, 1, 1, 1)

    def test_detects_concurrency_peak(self) -> None:
        jobs = [
            ScheduledJob("backup", "0 * * * *", timedelta(minutes=30)),
            ScheduledJob("report", "15 * * * *", timedelta(minutes=30)),
            ScheduledJob("cleanup", "20 * * * *", timedelta(minutes=5)),
        ]
        report = verify_schedule(jobs, self.start, self.end)
        assert report.peak is not None
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(report.peak.end, utc(2024, 1, 1, 0, 25))
        self.assertEqual(report.peak.jobs, ("backup", "cleanup", "report"))
        self.assertTrue(report.ok)

    def test_reports_intervals_above_max_concurrency(self) -> None:
        jobs = [
            ScheduledJob("backup", "0 * * * *", timedelta(minutes=30)),
            ScheduledJob("report", "15 * * * *", timedelta(minutes=30)),
            ScheduledJob("cleanup", "20 * * * *", timedelta(minutes=5)),
        ]
        report = verify_schedule(jobs, self.start, self.end, max_concurrency=1)
        self.assertEqual(
            [(v.start.minute, v.end.minute, v.count) for v in report.concurrency_violations],
            [(15, 20, 2), (20, 25, 3), (25, 30, 2)],
        )
        self.assertFalse(report.ok)
        with self.assertRaises(ScheduleError):
            verify_schedule(jobs, self.start, self.end, max_concurrency=0)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            ScheduledJob("first", "0 * * * *", timedelta(minutes=15)),
            ScheduledJob("second", "15 * * * *", timedelta(minutes=15)),
        ]
        report = verify_schedule(jobs, self.start, self.end, max_concurrency=1)
        assert report.peak is not None
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.concurrency_violations, ())

    def test_no_runs_means_no_peak(self) -> None:
        job = ScheduledJob("yearly", "0 0 1 JUL *", timedelta(minutes=5))
        report = verify_schedule([job], self.start, self.end)
        self.assertEqual(report.runs, ())
        self.assertIsNone(report.peak)
        self.assertEqual(concurrency_profile(report.runs), [])

    def test_detects_maintenance_window_collisions(self) -> None:
        jobs = [
            ScheduledJob("etl", "*/20 * * * *", timedelta(minutes=10)),
            ScheduledJob("sync", "50 * * * *", timedelta(minutes=5)),
        ]
        window = MaintenanceWindow("db-patch", utc(2024, 1, 1, 0, 10), utc(2024, 1, 1, 0, 25))
        report = verify_schedule(jobs, self.start, self.end, windows=[window])
        self.assertEqual(
            [(c.run.job, c.run.start.minute, c.window.name) for c in report.window_collisions],
            [("etl", 20, "db-patch")],
        )
        self.assertFalse(report.ok)

    def test_window_touching_run_edges_is_not_a_collision(self) -> None:
        job = ScheduledJob("etl", "0 * * * *", timedelta(minutes=10))
        window = MaintenanceWindow("patch", utc(2024, 1, 1, 0, 10), utc(2024, 1, 1, 1))
        report = verify_schedule([job], self.start, self.end, windows=[window])
        self.assertEqual(report.window_collisions, ())

    def test_detects_minimum_gap_violations(self) -> None:
        job = ScheduledJob(
            "poll", "*/10 * * * *", timedelta(minutes=8), min_gap=timedelta(minutes=5)
        )
        report = verify_schedule([job], self.start, utc(2024, 1, 1, 0, 30))
        self.assertEqual(len(report.gap_violations), 2)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "poll")
        self.assertEqual(violation.previous.start, utc(2024, 1, 1, 0, 0))
        self.assertEqual(violation.following.start, utc(2024, 1, 1, 0, 10))
        self.assertEqual(violation.gap, timedelta(minutes=2))
        self.assertEqual(violation.required, timedelta(minutes=5))
        self.assertFalse(report.ok)

    def test_self_overlap_yields_negative_gap(self) -> None:
        job = ScheduledJob(
            "slow", "*/10 * * * *", timedelta(minutes=15), min_gap=timedelta(0)
        )
        report = verify_schedule([job], self.start, utc(2024, 1, 1, 0, 20))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)])

    def test_clean_schedule_is_ok(self) -> None:
        jobs = [
            ScheduledJob("a", "0 */6 * * *", timedelta(minutes=30), min_gap=timedelta(hours=1)),
            ScheduledJob("b", "0 3 * * *", timedelta(minutes=30)),
        ]
        window = MaintenanceWindow("night", utc(2024, 1, 1, 4), utc(2024, 1, 1, 5))
        report = verify_schedule(
            jobs, utc(2024, 1, 1), utc(2024, 1, 2), windows=[window], max_concurrency=1
        )
        self.assertEqual(len(report.runs), 5)
        self.assertTrue(report.ok)


if __name__ == "__main__":
    unittest.main()
