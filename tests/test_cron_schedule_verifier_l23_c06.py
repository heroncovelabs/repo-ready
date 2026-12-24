import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_c06 import CronParseError, parse_cron
from repo_ready.schedule_verifier_l23_c06 import (
    MaintenanceWindow,
    ScheduledJob,
    simulate_schedules,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParsing(unittest.TestCase):
    def test_wildcards_ranges_steps_and_lists(self) -> None:
        schedule = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(schedule.minutes, {0, 15, 30, 45})
        self.assertEqual(schedule.hours, {9, 13, 17})
        self.assertEqual(schedule.days_of_month, {1, 15, 20, 21, 22})
        self.assertEqual(schedule.months, set(range(1, 13)))
        self.assertEqual(schedule.days_of_week, set(range(7)))

    def test_start_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, {50, 55})

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan-Mar,DEC mon-fri")
        self.assertEqual(schedule.months, {1, 2, 3, 12})
        self.assertEqual(schedule.days_of_week, {1, 2, 3, 4, 5})

    def test_day_of_week_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, {5, 6, 0})

    def test_restriction_flags(self) -> None:
        schedule = parse_cron("0 0 */2 * MON")
        self.assertFalse(schedule.dom_restricted)
        self.assertTrue(schedule.dow_restricted)

    def test_expression_whitespace_is_normalised(self) -> None:
        self.assertEqual(parse_cron("  0\t0  * * *  ").expression, "0 0 * * *")


class TestInvalidSyntax(unittest.TestCase):
    def assert_error(self, expression: str, field: str, reason_fragment: str) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron(expression)
        self.assertEqual(caught.exception.field, field)
        self.assertIn(reason_fragment, caught.exception.reason)
        self.assertEqual(caught.exception.to_dict()["field"], field)

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", "expression", "expected 5 fields, got 4")
        self.assert_error("* * * * * *", "expression", "expected 5 fields, got 6")
        self.assert_error("", "expression", "got 0")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "outside 0-59")
        self.assert_error("* 24 * * *", "hour", "outside 0-23")
        self.assert_error("* * 0 * *", "day_of_month", "outside 1-31")
        self.assert_error("* * * 13 *", "month", "outside 1-12")
        self.assert_error("* * * * 8", "day_of_week", "outside 0-7")

    def test_inverted_range(self) -> None:
        self.assert_error("* 17-9 * * *", "hour", "greater than end")
        self.assert_error("* * * DEC-JAN *", "month", "greater than end")

    def test_zero_step(self) -> None:
        self.assert_error("*/0 * * * *", "minute", "step must be greater than zero")
        self.assert_error("* 1-5/0 * * *", "hour", "step must be greater than zero")

    def test_malformed_fields(self) -> None:
        self.assert_error("1,,2 * * * *", "minute", "empty list element")
        self.assert_error("a * * * *", "minute", "malformed value")
        self.assert_error("-1 * * * *", "minute", "malformed value")
        self.assert_error("1-2-3 * * * *", "minute", "malformed value")
        self.assert_error("*/ * * * *", "minute", "malformed step")
        self.assert_error("*/x * * * *", "minute", "malformed step")
        self.assert_error("* * * FOO *", "month", "malformed value")
        self.assert_error("* * * * MON-FUN", "day_of_week", "malformed value")
        self.assert_error("* * * JAN/2/3 *", "month", "malformed step")

    def test_names_only_allowed_in_their_own_field(self) -> None:
        self.assert_error("* * * MON *", "month", "malformed value")
        self.assert_error("* * * * JAN", "day_of_week", "malformed value")

    def test_impossible_day_of_month(self) -> None:
        self.assert_error("0 0 30,31 FEB *", "day_of_month", "never occurs")
        self.assert_error("0 0 31 4,6,9,11 *", "day_of_month", "never occurs")

    def test_error_is_a_value_error_with_readable_message(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_cron("*/0 * * * *")
        self.assertEqual(
            str(caught.exception), "invalid minute '*/0': step must be greater than zero"
        )


class TestFireTimes(unittest.TestCase):
    def test_next_times_are_strictly_after_start(self) -> None:
        schedule = parse_cron("*/20 * * * *")
        self.assertEqual(
            schedule.next_fire_times(utc(2026, 1, 1, 10, 20), 3),
            [utc(2026, 1, 1, 10, 40), utc(2026, 1, 1, 11, 0), utc(2026, 1, 1, 11, 20)],
        )

    def test_seconds_in_start_round_up_to_next_minute(self) -> None:
        schedule = parse_cron("* * * * *")
        start = datetime(2026, 1, 1, 10, 0, 30, tzinfo=timezone.utc)
        self.assertEqual(schedule.next_fire_times(start, 1), [utc(2026, 1, 1, 10, 1)])

    def test_rolls_over_year_end(self) -> None:
        schedule = parse_cron("30 23 31 DEC *")
        self.assertEqual(
            schedule.next_fire_times(utc(2026, 12, 31, 23, 30), 2),
            [utc(2027, 12, 31, 23, 30), utc(2028, 12, 31, 23, 30)],
        )

    def test_leap_day_schedule_skips_non_leap_years(self) -> None:
        schedule = parse_cron("0 12 29 FEB *")
        self.assertEqual(
            schedule.next_fire_times(utc(2025, 1, 1), 3),
            [utc(2028, 2, 29, 12), utc(2032, 2, 29, 12), utc(2036, 2, 29, 12)],
        )

    def test_leap_day_schedule_skips_century_non_leap_year(self) -> None:
        schedule = parse_cron("0 0 29 2 *")
        self.assertEqual(
            schedule.next_fire_times(utc(2097, 1, 1), 1), [utc(2104, 2, 29)]
        )

    def test_day_31_only_fires_in_long_months(self) -> None:
        schedule = parse_cron("0 0 31 * *")
        fires = schedule.next_fire_times(utc(2026, 1, 1), 7)
        self.assertEqual([fire.month for fire in fires], [1, 3, 5, 7, 8, 10, 12])

    def test_last_day_of_february(self) -> None:
        schedule = parse_cron("0 0 28-29 FEB *")
        self.assertEqual(
            schedule.next_fire_times(utc(2027, 1, 1), 3),
            [utc(2027, 2, 28), utc(2028, 2, 28), utc(2028, 2, 29)],
        )

    def test_named_weekdays(self) -> None:
        schedule = parse_cron("0 9 * * MON,FRI")
        fires = schedule.next_fire_times(utc(2026, 12, 24), 4)
        self.assertEqual(
            fires,
            [utc(2026, 12, 25, 9), utc(2026, 12, 28, 9), utc(2027, 1, 1, 9), utc(2027, 1, 4, 9)],
        )
        self.assertEqual({fire.strftime("%a") for fire in fires}, {"Mon", "Fri"})

    def test_sunday_alias_seven(self) -> None:
        self.assertEqual(
            parse_cron("0 0 * * 7").next_fire_times(utc(2026, 12, 24), 1),
            [utc(2026, 12, 27)],
        )

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # 13th of the month OR any Friday.
        schedule = parse_cron("0 0 13 * FRI")
        self.assertEqual(
            schedule.next_fire_times(utc(2027, 1, 1), 4),
            [utc(2027, 1, 8), utc(2027, 1, 13), utc(2027, 1, 15), utc(2027, 1, 22)],
        )

    def test_wildcard_step_dom_intersects_with_dow(self) -> None:
        # "*/2" starts with "*", so both fields must match: odd days that are
        # also Mondays.
        schedule = parse_cron("0 0 */2 * MON")
        fires = schedule.next_fire_times(utc(2027, 1, 1), 3)
        self.assertEqual(fires, [utc(2027, 1, 11), utc(2027, 1, 25), utc(2027, 2, 1)])

    def test_iteration_is_deterministic(self) -> None:
        schedule = parse_cron("7 */5 * * *")
        start = utc(2026, 3, 1)
        self.assertEqual(
            schedule.next_fire_times(start, 50), schedule.next_fire_times(start, 50)
        )

    def test_non_utc_start_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        start = datetime(2026, 6, 1, 12, 0, tzinfo=plus_two)
        self.assertEqual(
            parse_cron("0 * * * *").next_fire_times(start, 1), [utc(2026, 6, 1, 11)]
        )

    def test_naive_start_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("* * * * *").next_fire_times(datetime(2026, 1, 1), 1)

    def test_negative_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("* * * * *").next_fire_times(utc(2026, 1, 1), -1)

    def test_matches(self) -> None:
        schedule = parse_cron("30 2 * * SUN")
        self.assertTrue(schedule.matches(utc(2026, 12, 27, 2, 30)))
        self.assertFalse(schedule.matches(utc(2026, 12, 28, 2, 30)))


class TestScheduleVerifier(unittest.TestCase):
    start = utc(2027, 1, 4)  # a Monday
    end = utc(2027, 1, 5)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            ScheduledJob("backup", "0 2 * * *", 60),
            ScheduledJob("reindex", "30 2 * * *", 45),
            ScheduledJob("report", "45 2 * * *", 10),
            ScheduledJob("cleanup", "0 5 * * *", 10),
        ]
        report = simulate_schedules(jobs, self.start, self.end, max_concurrency=2)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2027, 1, 4, 2, 45))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            ScheduledJob("first", "0 1 * * *", 30),
            ScheduledJob("second", "30 1 * * *", 30),
        ]
        report = simulate_schedules(jobs, self.start, self.end, max_concurrency=1)
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, utc(2027, 1, 4, 1))
        self.assertFalse(report.concurrency_exceeded)
        self.assertTrue(report.ok)

    def test_runs_cover_half_open_horizon(self) -> None:
        report = simulate_schedules(
            [ScheduledJob("tick", "0 */6 * * *", 5)], self.start, self.end
        )
        self.assertEqual(
            [run.start.hour for run in report.runs], [0, 6, 12, 18]
        )
        self.assertEqual(report.runs[0].end, utc(2027, 1, 4, 0, 5))

    def test_empty_simulation(self) -> None:
        report = simulate_schedules(
            [ScheduledJob("yearly", "0 0 1 JAN *", 5)], self.start, self.end
        )
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.at)
        self.assertTrue(report.ok)

    def test_maintenance_collisions(self) -> None:
        jobs = [
            ScheduledJob("backup", "50 1 * * *", 20),
            ScheduledJob("report", "0 4 * * *", 10),
            ScheduledJob("sync", "30 3 * * *", 30),
        ]
        windows = [MaintenanceWindow("db-patch", "0 2 * * MON", 90)]
        report = simulate_schedules(jobs, self.start, self.end, windows)
        self.assertEqual(
            [(c.job, c.run_start, c.window, c.window_start, c.window_end)
             for c in report.collisions],
            [("backup", utc(2027, 1, 4, 1, 50), "db-patch",
              utc(2027, 1, 4, 2), utc(2027, 1, 4, 3, 30))],
        )
        self.assertFalse(report.ok)

    def test_window_on_other_days_does_not_collide(self) -> None:
        jobs = [ScheduledJob("backup", "0 2 * * *", 30)]
        windows = [MaintenanceWindow("weekend", "0 0 * * SAT,SUN", 1440)]
        report = simulate_schedules(jobs, self.start, self.end, windows)
        self.assertEqual(report.collisions, ())

    def test_window_opened_before_horizon_still_collides(self) -> None:
        jobs = [ScheduledJob("early", "15 0 * * *", 10)]
        windows = [MaintenanceWindow("overnight", "0 23 * * SUN", 120)]
        report = simulate_schedules(jobs, self.start, self.end, windows)
        self.assertEqual(len(report.collisions), 1)
        self.assertEqual(report.collisions[0].window_start, utc(2027, 1, 3, 23))

    def test_minimum_gap_violations(self) -> None:
        jobs = [
            ScheduledJob("poller", "0,20 * * * *", 15, min_gap_minutes=10),
            ScheduledJob("hourly", "0 * * * *", 30, min_gap_minutes=30),
        ]
        report = simulate_schedules(jobs, self.start, utc(2027, 1, 4, 1))
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "poller")
        self.assertEqual(violation.previous_end, utc(2027, 1, 4, 0, 15))
        self.assertEqual(violation.next_start, utc(2027, 1, 4, 0, 20))
        self.assertEqual(violation.gap_minutes, 5)
        self.assertEqual(violation.required_minutes, 10)

    def test_self_overlap_is_a_gap_violation(self) -> None:
        jobs = [ScheduledJob("slow", "*/10 * * * *", 15)]
        report = simulate_schedules(jobs, self.start, utc(2027, 1, 4, 0, 30))
        self.assertEqual([v.gap_minutes for v in report.gap_violations], [-5, -5])
        self.assertEqual(report.peak.count, 2)

    def test_invalid_job_expression_raises_parse_error(self) -> None:
        with self.assertRaises(CronParseError):
            simulate_schedules([ScheduledJob("bad", "* * * * 9", 5)], self.start, self.end)

    def test_invalid_simulation_arguments(self) -> None:
        job = ScheduledJob("job", "* * * * *", 5)
        with self.assertRaises(ValueError):
            simulate_schedules([job], self.end, self.start)
        with self.assertRaises(ValueError):
            simulate_schedules([job, job], self.start, self.end)
        with self.assertRaises(ValueError):
            simulate_schedules([ScheduledJob("zero", "* * * * *", 0)], self.start, self.end)
        with self.assertRaises(ValueError):
            simulate_schedules([job], self.start, self.end, max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
