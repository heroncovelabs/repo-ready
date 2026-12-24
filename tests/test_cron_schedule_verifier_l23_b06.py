import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    CronScheduleError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    ConcurrencyInterval,
    MaintenanceWindow,
    ScheduledJob,
    ScheduleVerifierError,
    simulate,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_wildcards_cover_whole_fields(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, frozenset(range(60)))
        self.assertEqual(cron.hours, frozenset(range(24)))
        self.assertEqual(cron.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(cron.months, frozenset(range(1, 13)))
        self.assertEqual(cron.days_of_week, frozenset(range(7)))
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15,20-22 */3 1-5")
        self.assertEqual(cron.minutes, {0, 15, 30, 45})
        self.assertEqual(cron.hours, {9, 13, 17})
        self.assertEqual(cron.days_of_month, {1, 15, 20, 21, 22})
        self.assertEqual(cron.months, {1, 4, 7, 10})
        self.assertEqual(cron.days_of_week, {1, 2, 3, 4, 5})

    def test_value_with_step_runs_to_field_end(self) -> None:
        self.assertEqual(parse_cron("50/4 * * * *").minutes, {50, 54, 58})

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan,Mar-MAY mon-Wed,fri")
        self.assertEqual(cron.months, {1, 3, 4, 5})
        self.assertEqual(cron.days_of_week, {1, 2, 3, 5})

    def test_sunday_may_be_written_as_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, {0})
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, {5, 6, 0})

    def test_extra_whitespace_is_normalized_in_source(self) -> None:
        self.assertEqual(parse_cron("  0   12 * *\tMON ").source, "0 12 * * MON")


class TestParseErrors(unittest.TestCase):
    def assert_parse_error(self, expression: str, field: str | None, reason: str) -> CronParseError:
        with self.assertRaises(CronParseError) as caught:
            parse_cron(expression)
        self.assertEqual(caught.exception.field, field)
        self.assertIn(reason, caught.exception.reason)
        return caught.exception

    def test_wrong_field_count(self) -> None:
        self.assert_parse_error("* * * *", None, "expected 5 fields, got 4")
        self.assert_parse_error("* * * * * *", None, "expected 5 fields, got 6")
        self.assert_parse_error("", None, "expected 5 fields, got 0")

    def test_out_of_bounds_values(self) -> None:
        self.assert_parse_error("60 * * * *", "minute", "outside 0-59")
        self.assert_parse_error("* 24 * * *", "hour", "outside 0-23")
        self.assert_parse_error("* * 0 * *", "day_of_month", "outside 1-31")
        self.assert_parse_error("* * 32 * *", "day_of_month", "outside 1-31")
        self.assert_parse_error("* * * 13 *", "month", "outside 1-12")
        self.assert_parse_error("* * * * 8", "day_of_week", "outside 0-7")

    def test_inverted_range(self) -> None:
        error = self.assert_parse_error("30-10 * * * *", "minute", "greater than end")
        self.assertEqual(error.token, "30-10")
        self.assert_parse_error("* * * * FRI-MON", "day_of_week", "greater than end")

    def test_zero_step(self) -> None:
        error = self.assert_parse_error("*/0 * * * *", "minute", "must not be zero")
        self.assertEqual(error.token, "*/0")

    def test_malformed_steps(self) -> None:
        for token in ("*/", "*/x", "*/-1", "*/1/2"):
            with self.subTest(token=token):
                self.assert_parse_error(f"{token} * * * *", "minute", "positive integer")

    def test_malformed_values(self) -> None:
        cases = [
            ("1,,2 * * * *", "minute", "empty list item"),
            ("1, * * * *", "minute", "empty list item"),
            ("-5 * * * *", "minute", "invalid value"),
            ("1-2-3 * * * *", "minute", "invalid value"),
            ("a * * * *", "minute", "invalid value"),
            ("* * * JANUARY *", "month", "invalid value"),
            ("* * * * MON-", "day_of_week", "invalid value"),
            ("* * MON * *", "day_of_month", "invalid value"),
            ("* * * * JAN", "day_of_week", "invalid value"),
            ("** * * * *", "minute", "invalid value"),
        ]
        for expression, field, reason in cases:
            with self.subTest(expression=expression):
                self.assert_parse_error(expression, field, reason)

    def test_error_message_names_field_and_token(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("* 5-2 * * *")
        self.assertEqual(
            str(caught.exception), "hour field '5-2': range start 5 is greater than end 2"
        )
        self.assertIsInstance(caught.exception, ValueError)


class TestNextFireTimes(unittest.TestCase):
    def test_fire_times_are_strictly_after_start(self) -> None:
        self.assertEqual(
            next_fire_times("*/20 * * * *", utc(2024, 1, 1, 0, 20, 30), 3),
            [utc(2024, 1, 1, 0, 40), utc(2024, 1, 1, 1, 0), utc(2024, 1, 1, 1, 20)],
        )

    def test_naive_and_offset_datetimes_are_treated_as_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        self.assertEqual(
            next_fire_times("0 * * * *", datetime(2024, 1, 1, 12, 0), 1), [utc(2024, 1, 1, 13)]
        )
        self.assertEqual(
            next_fire_times("0 * * * *", datetime(2024, 1, 1, 12, 0, tzinfo=plus_two), 1),
            [utc(2024, 1, 1, 11)],
        )

    def test_month_lengths_skip_short_months(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2023, 1, 31), 4),
            [utc(2023, 3, 31), utc(2023, 5, 31), utc(2023, 7, 31), utc(2023, 8, 31)],
        )

    def test_leap_day_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("30 6 29 FEB *", utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 6, 30), utc(2028, 2, 29, 6, 30), utc(2032, 2, 29, 6, 30)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 1), [utc(2104, 2, 29)]
        )

    def test_end_of_february_in_leap_and_common_years(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 28-29 2 *", utc(2023, 2, 1), 3),
            [utc(2023, 2, 28), utc(2024, 2, 28), utc(2024, 2, 29)],
        )

    def test_named_weekdays(self) -> None:
        # 2024-01-01 is a Monday.
        self.assertEqual(
            next_fire_times("0 9 * * MON,FRI", utc(2024, 1, 1), 4),
            [utc(2024, 1, 1, 9), utc(2024, 1, 5, 9), utc(2024, 1, 8, 9), utc(2024, 1, 12, 9)],
        )
        self.assertEqual(
            next_fire_times("0 0 * * SAT,SUN", utc(2024, 1, 1), 2),
            [utc(2024, 1, 6), utc(2024, 1, 7)],
        )
        with self.assertRaises(CronParseError):
            parse_cron("0 0 * * SAT-SUN")

    def test_restricted_dom_and_dow_are_unioned(self) -> None:
        # Fires on the 13th of the month *or* any Friday.
        self.assertEqual(
            next_fire_times("0 0 13 * FRI", utc(2024, 9, 1), 4),
            [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)],
        )
        self.assertEqual(
            next_fire_times("0 0 13 * FRI", utc(2024, 9, 27), 2),
            [utc(2024, 10, 4), utc(2024, 10, 11)],
        )

    def test_wildcard_dom_intersects_with_dow(self) -> None:
        # "*/2" starts with "*", so dom and dow must both match.
        self.assertEqual(
            next_fire_times("0 0 */2 * MON", utc(2024, 1, 1), 2),
            [utc(2024, 1, 15), utc(2024, 1, 29)],
        )

    def test_year_rollover(self) -> None:
        self.assertEqual(
            next_fire_times("59 23 31 DEC *", utc(2023, 12, 31, 23, 59), 1),
            [utc(2024, 12, 31, 23, 59)],
        )

    def test_impossible_schedule_raises(self) -> None:
        with self.assertRaises(CronScheduleError):
            next_fire_times("0 0 30 FEB *", utc(2024, 1, 1), 1)

    def test_count_zero_and_negative(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)

    def test_matches(self) -> None:
        cron = parse_cron("15 10 * * TUE")
        self.assertTrue(cron.matches(utc(2024, 1, 2, 10, 15, 59)))
        self.assertFalse(cron.matches(utc(2024, 1, 3, 10, 15)))


class TestSimulate(unittest.TestCase):
    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            ScheduledJob("backup", "0 * * * *", timedelta(minutes=30)),
            ScheduledJob("report", "10 * * * *", timedelta(minutes=10)),
            ScheduledJob("cleanup", "15 2 * * *", timedelta(minutes=5)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 4))
        self.assertEqual(len(report.runs), 4 + 4 + 1)
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(
            report.peak_intervals,
            (
                ConcurrencyInterval(
                    utc(2024, 1, 1, 2, 15), utc(2024, 1, 1, 2, 20), ("backup", "cleanup", "report")
                ),
            ),
        )

    def test_peak_intervals_list_every_occurrence(self) -> None:
        jobs = [
            ScheduledJob("a", "0 * * * *", timedelta(minutes=20)),
            ScheduledJob("b", "10 * * * *", timedelta(minutes=20)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2))
        self.assertEqual(report.peak_concurrency, 2)
        self.assertEqual(
            [(interval.start, interval.end) for interval in report.peak_intervals],
            [
                (utc(2024, 1, 1, 0, 10), utc(2024, 1, 1, 0, 20)),
                (utc(2024, 1, 1, 1, 10), utc(2024, 1, 1, 1, 20)),
            ],
        )

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            ScheduledJob("a", "0 * * * *", timedelta(minutes=30)),
            ScheduledJob("b", "30 * * * *", timedelta(minutes=30)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2))
        self.assertEqual(report.peak_concurrency, 1)
        self.assertEqual(len(report.peak_intervals), 4)

    def test_no_runs_gives_zero_peak(self) -> None:
        jobs = [ScheduledJob("yearly", "0 0 1 JAN *", timedelta(minutes=5))]
        report = simulate(jobs, utc(2024, 3, 1), utc(2024, 4, 1))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak_concurrency, 0)
        self.assertEqual(report.peak_intervals, ())
        self.assertTrue(report.ok)

    def test_runs_include_start_and_exclude_end(self) -> None:
        jobs = [ScheduledJob("hourly", "0 * * * *", timedelta(minutes=1))]
        report = simulate(jobs, utc(2024, 1, 1, 1), utc(2024, 1, 1, 3))
        self.assertEqual(
            [run.start for run in report.runs], [utc(2024, 1, 1, 1), utc(2024, 1, 1, 2)]
        )

    def test_mid_minute_start_excludes_earlier_fire(self) -> None:
        jobs = [ScheduledJob("minutely", "* * * * *", timedelta(seconds=10))]
        report = simulate(jobs, utc(2024, 1, 1, 0, 0, 30), utc(2024, 1, 1, 0, 2))
        self.assertEqual(
            [run.start for run in report.runs], [utc(2024, 1, 1, 0, 1)]
        )

    def test_maintenance_collisions(self) -> None:
        jobs = [
            ScheduledJob("etl", "0 */2 * * *", timedelta(minutes=45)),
            ScheduledJob("vacuum", "0 3 * * SUN", timedelta(minutes=10)),
        ]
        window = MaintenanceWindow("patching", utc(2024, 1, 7, 1, 30), utc(2024, 1, 7, 3, 0))
        report = simulate(jobs, utc(2024, 1, 7), utc(2024, 1, 7, 6), [window])
        self.assertFalse(report.ok)
        self.assertEqual(
            [(c.run.job, c.run.start) for c in report.maintenance_collisions],
            [("etl", utc(2024, 1, 7, 2))],
        )
        self.assertIs(report.maintenance_collisions[0].window, window)

    def test_run_ending_at_window_start_does_not_collide(self) -> None:
        jobs = [ScheduledJob("etl", "0 1 * * *", timedelta(minutes=30))]
        window = MaintenanceWindow("patching", utc(2024, 1, 1, 1, 30), utc(2024, 1, 1, 2))
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), [window])
        self.assertEqual(report.maintenance_collisions, ())

    def test_run_started_before_window_and_still_running_collides(self) -> None:
        jobs = [ScheduledJob("etl", "0 1 * * *", timedelta(minutes=31))]
        window = MaintenanceWindow("patching", utc(2024, 1, 1, 1, 30), utc(2024, 1, 1, 2))
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), [window])
        self.assertEqual(len(report.maintenance_collisions), 1)

    def test_minimum_gap_violations(self) -> None:
        jobs = [
            ScheduledJob(
                "sync", "0,20 * * * *", timedelta(minutes=15), min_gap=timedelta(minutes=10)
            ),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1))
        self.assertFalse(report.ok)
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "sync")
        self.assertEqual(violation.previous.start, utc(2024, 1, 1, 0, 0))
        self.assertEqual(violation.following.start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(violation.gap, timedelta(minutes=5))
        self.assertEqual(violation.required, timedelta(minutes=10))

    def test_self_overlap_is_a_gap_violation(self) -> None:
        jobs = [ScheduledJob("slow", "*/10 * * * *", timedelta(minutes=15))]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)] * 2)
        self.assertEqual(report.peak_concurrency, 2)
        self.assertEqual(report.peak_intervals[0].jobs, ("slow", "slow"))

    def test_clean_schedule_is_ok(self) -> None:
        jobs = [
            ScheduledJob("a", "0 0 * * *", timedelta(hours=1), min_gap=timedelta(hours=12)),
        ]
        window = MaintenanceWindow("patching", utc(2024, 1, 1, 12), utc(2024, 1, 1, 13))
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 4), [window])
        self.assertTrue(report.ok)
        self.assertEqual(len(report.runs), 3)

    def test_leap_day_job_in_simulation(self) -> None:
        jobs = [ScheduledJob("leap", "0 12 29 FEB *", timedelta(minutes=5))]
        report = simulate(jobs, utc(2024, 1, 1), utc(2025, 1, 1))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 2, 29, 12)])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            ScheduledJob("bad", "* * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleVerifierError):
            ScheduledJob("", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleVerifierError):
            ScheduledJob("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ScheduleVerifierError):
            ScheduledJob("gap", "* * * * *", timedelta(minutes=1), min_gap=timedelta(minutes=-1))
        with self.assertRaises(ScheduleVerifierError):
            MaintenanceWindow("w", utc(2024, 1, 2), utc(2024, 1, 1))
        job = ScheduledJob("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ScheduleVerifierError):
            simulate([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ScheduleVerifierError):
            simulate([job], utc(2024, 1, 2), utc(2024, 1, 1))


if __name__ == "__main__":
    unittest.main()
