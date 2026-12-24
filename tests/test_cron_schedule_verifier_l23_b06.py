import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    ConcurrencyPeak,
    Job,
    MaintenanceWindow,
    verify_schedules,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParser(unittest.TestCase):
    def test_wildcards_ranges_steps_and_lists(self) -> None:
        schedule = parse_cron("*/15 9-17/4 1,15,31 * *")
        self.assertEqual(schedule.minutes, (0, 15, 30, 45))
        self.assertEqual(schedule.hours, (9, 13, 17))
        self.assertEqual(schedule.days_of_month, (1, 15, 31))
        self.assertEqual(schedule.months, tuple(range(1, 13)))
        self.assertEqual(schedule.days_of_week, tuple(range(7)))
        self.assertTrue(schedule.dom_restricted)
        self.assertFalse(schedule.dow_restricted)

    def test_single_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, (50, 55))

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        schedule = parse_cron("0 0 * jan-MAR,Dec MON-fri")
        self.assertEqual(schedule.months, (1, 2, 3, 12))
        self.assertEqual(schedule.days_of_week, (1, 2, 3, 4, 5))

    def test_sunday_as_seven_folds_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))
        self.assertEqual(parse_cron("0 0 * * SUN,7").days_of_week, (0,))

    def test_extra_whitespace_is_normalized(self) -> None:
        self.assertEqual(parse_cron("  0   12 * * *  ").source, "0 12 * * *")


class TestInvalidSyntax(unittest.TestCase):
    def assert_parse_error(self, expression: str, field: str, reason_part: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason_part, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_wrong_field_count(self) -> None:
        self.assert_parse_error("* * * *", "expression", "expected 5 fields")
        self.assert_parse_error("* * * * * *", "expression", "expected 5 fields")
        self.assert_parse_error("", "expression", "expected 5 fields")

    def test_non_string_expression(self) -> None:
        self.assert_parse_error(None, "expression", "must be a string")  # type: ignore[arg-type]

    def test_reversed_range(self) -> None:
        self.assert_parse_error("0 17-9 * * *", "hour", "range start exceeds range end")
        self.assert_parse_error("0 0 * * FRI-MON", "day_of_week", "range start exceeds")

    def test_out_of_range_values(self) -> None:
        self.assert_parse_error("60 * * * *", "minute", "out of range")
        self.assert_parse_error("* 24 * * *", "hour", "out of range")
        self.assert_parse_error("* * 0 * *", "day_of_month", "out of range")
        self.assert_parse_error("* * * 13 *", "month", "out of range")
        self.assert_parse_error("* * * * 8", "day_of_week", "out of range")

    def test_zero_step(self) -> None:
        self.assert_parse_error("*/0 * * * *", "minute", "step must not be zero")
        self.assert_parse_error("* 1-5/0 * * *", "hour", "step must not be zero")

    def test_malformed_steps(self) -> None:
        self.assert_parse_error("*/ * * * *", "minute", "positive integer")
        self.assert_parse_error("*/-2 * * * *", "minute", "positive integer")
        self.assert_parse_error("*/x * * * *", "minute", "positive integer")
        self.assert_parse_error("*/2/3 * * * *", "minute", "positive integer")

    def test_malformed_values(self) -> None:
        self.assert_parse_error("1,,2 * * * *", "minute", "empty list item")
        self.assert_parse_error("1, * * * *", "minute", "empty list item")
        self.assert_parse_error("a * * * *", "minute", "malformed value")
        self.assert_parse_error("1-2-3 * * * *", "minute", "malformed value")
        self.assert_parse_error("-5 * * * *", "minute", "malformed value")
        self.assert_parse_error("** * * * *", "minute", "malformed value")
        self.assert_parse_error("² * * * *", "minute", "malformed value")
        self.assert_parse_error("0 0 * MON *", "month", "malformed value")
        self.assert_parse_error("0 0 * * JAN", "day_of_week", "malformed value")
        self.assert_parse_error("0 0 JAN * *", "day_of_month", "malformed value")

    def test_unreachable_day_of_month(self) -> None:
        self.assert_parse_error("0 0 30 FEB *", "day_of_month", "never occurs")
        self.assert_parse_error("0 0 31 4,6,9,11 *", "day_of_month", "never occurs")

    def test_unreachable_day_allowed_when_weekday_union_applies(self) -> None:
        self.assertEqual(parse_cron("0 0 30 FEB MON").days_of_month, (30,))

    def test_error_message_is_structured(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("*/0 * * * *")
        self.assertEqual(ctx.exception.token, "*/0")
        self.assertEqual(str(ctx.exception), "minute: step must not be zero ('*/0')")


class TestFireTimes(unittest.TestCase):
    def test_fire_times_are_strictly_after_start(self) -> None:
        times = next_fire_times("*/20 * * * *", utc(2024, 1, 1, 10, 20), 3)
        self.assertEqual(times, [utc(2024, 1, 1, 10, 40), utc(2024, 1, 1, 11), utc(2024, 1, 1, 11, 20)])

    def test_seconds_are_truncated(self) -> None:
        times = next_fire_times("* * * * *", utc(2024, 1, 1, 10, 0, 59, 999), 1)
        self.assertEqual(times, [utc(2024, 1, 1, 10, 1)])

    def test_rolls_over_day_month_and_year(self) -> None:
        times = next_fire_times("30 23 * * *", utc(2024, 12, 31, 23, 30), 2)
        self.assertEqual(times, [utc(2025, 1, 1, 23, 30), utc(2025, 1, 2, 23, 30)])

    def test_month_lengths_skip_short_months(self) -> None:
        times = next_fire_times("0 0 31 * *", utc(2024, 1, 31), 4)
        self.assertEqual(
            times, [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31), utc(2024, 8, 31)]
        )

    def test_leap_day_schedule(self) -> None:
        times = next_fire_times("0 12 29 FEB *", utc(2023, 1, 1), 3)
        self.assertEqual(times, [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)])

    def test_leap_day_skips_non_leap_century(self) -> None:
        times = next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 1)
        self.assertEqual(times, [utc(2104, 2, 29)])

    def test_last_day_of_february_in_leap_and_common_years(self) -> None:
        times = next_fire_times("0 0 28,29 FEB *", utc(2023, 1, 1), 3)
        self.assertEqual(times, [utc(2023, 2, 28), utc(2024, 2, 28), utc(2024, 2, 29)])

    def test_named_weekdays(self) -> None:
        # 2024-01-01 is a Monday.
        times = next_fire_times("0 9 * * MON,WED,FRI", utc(2024, 1, 1), 4)
        self.assertEqual(
            times, [utc(2024, 1, 1, 9), utc(2024, 1, 3, 9), utc(2024, 1, 5, 9), utc(2024, 1, 8, 9)]
        )

    def test_weekend_range_with_sunday_seven(self) -> None:
        times = next_fire_times("0 0 * * SAT-7", utc(2024, 1, 1), 3)
        self.assertEqual(times, [utc(2024, 1, 6), utc(2024, 1, 7), utc(2024, 1, 13)])

    def test_dom_dow_union_when_both_restricted(self) -> None:
        # Fires on the 13th of any month OR on any Friday.
        times = next_fire_times("0 0 13 * FRI", utc(2024, 1, 1), 4)
        self.assertEqual(times, [utc(2024, 1, 5), utc(2024, 1, 12), utc(2024, 1, 13), utc(2024, 1, 19)])

    def test_dom_dow_intersection_when_dom_starts_with_wildcard(self) -> None:
        # Odd days that are also Mondays.
        times = next_fire_times("0 0 */2 * MON", utc(2024, 1, 1), 3)
        self.assertEqual(times, [utc(2024, 1, 15), utc(2024, 1, 29), utc(2024, 2, 5)])

    def test_naive_and_aware_starts_are_utc(self) -> None:
        aware = datetime(2024, 1, 1, 5, 0, tzinfo=timezone(timedelta(hours=5)))
        self.assertEqual(next_fire_times("0 1 * * *", aware, 1), [utc(2024, 1, 1, 1)])
        self.assertEqual(next_fire_times("0 1 * * *", datetime(2024, 1, 1), 1), [utc(2024, 1, 1, 1)])

    def test_deterministic_and_matches(self) -> None:
        schedule = parse_cron("5,35 */6 * JAN-JUN TUE")
        first = next_fire_times(schedule, utc(2024, 1, 1), 20)
        self.assertEqual(first, next_fire_times(schedule, utc(2024, 1, 1), 20))
        self.assertEqual(first, sorted(set(first)))
        self.assertTrue(all(schedule.matches(moment) for moment in first))
        self.assertFalse(schedule.matches(utc(2024, 1, 2, 0, 6)))

    def test_count_validation(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)


class TestScheduleVerifier(unittest.TestCase):
    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 * * * *", timedelta(minutes=30)),
            Job("report", "15 * * * *", timedelta(minutes=30)),
            Job("sync", "*/20 * * * *", timedelta(minutes=5)),
        ]
        report = verify_schedules(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1))
        # At 00:00 backup+sync = 2; at 00:20 backup+report+sync = 3.
        self.assertEqual(
            report.peak, ConcurrencyPeak(3, utc(2024, 1, 1, 0, 20), ("backup", "report", "sync"))
        )
        self.assertEqual(report.concurrency_violations, ())

    def test_concurrency_limit_violations(self) -> None:
        jobs = [
            Job("a", "0 * * * *", timedelta(minutes=10)),
            Job("b", "5 * * * *", timedelta(minutes=10)),
        ]
        report = verify_schedules(
            jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2), max_concurrency=1
        )
        self.assertEqual(report.peak.count, 2)
        self.assertEqual(
            [(v.at, v.count, v.jobs) for v in report.concurrency_violations],
            [
                (utc(2024, 1, 1, 0, 5), 2, ("a", "b")),
                (utc(2024, 1, 1, 1, 5), 2, ("a", "b")),
            ],
        )
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job("a", "0 * * * *", timedelta(minutes=30)),
            Job("b", "30 * * * *", timedelta(minutes=30)),
        ]
        report = verify_schedules(jobs, utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=1)
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, utc(2024, 1, 1))
        self.assertTrue(report.ok)
        self.assertEqual(len(report.runs), 48)

    def test_self_overlap_counts_towards_peak(self) -> None:
        jobs = [Job("slow", "*/10 * * * *", timedelta(minutes=25))]
        report = verify_schedules(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1))
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.jobs, ("slow", "slow", "slow"))

    def test_maintenance_collisions(self) -> None:
        jobs = [
            Job("nightly", "0 2 * * *", timedelta(hours=1)),
            Job("hourly", "45 * * * *", timedelta(minutes=10)),
        ]
        windows = [MaintenanceWindow("patching", utc(2024, 1, 1, 1, 50), utc(2024, 1, 1, 2, 30))]
        report = verify_schedules(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 6), windows=windows)
        self.assertEqual(
            [(c.job, c.run_start, c.window) for c in report.maintenance_collisions],
            [("hourly", utc(2024, 1, 1, 1, 45), "patching"), ("nightly", utc(2024, 1, 1, 2), "patching")],
        )
        self.assertFalse(report.ok)

    def test_run_touching_window_boundary_is_not_a_collision(self) -> None:
        jobs = [Job("job", "0 * * * *", timedelta(minutes=30))]
        windows = [MaintenanceWindow("mw", utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 1))]
        report = verify_schedules(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3), windows=windows)
        self.assertEqual(report.maintenance_collisions, ())
        self.assertTrue(report.ok)

    def test_minimum_gap_violations(self) -> None:
        jobs = [Job("etl", "0,20 * * * *", timedelta(minutes=15))]
        report = verify_schedules(
            jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1), min_gap=timedelta(minutes=10)
        )
        # Runs [0:00,0:15) and [0:20,0:35) are only 5 minutes apart; the next
        # run at 1:00 is outside the horizon.
        self.assertEqual(
            [(g.job, g.previous_end, g.next_start, g.gap) for g in report.gap_violations],
            [("etl", utc(2024, 1, 1, 0, 15), utc(2024, 1, 1, 0, 20), timedelta(minutes=5))],
        )

    def test_self_overlap_is_a_negative_gap(self) -> None:
        jobs = [Job("slow", "*/10 * * * *", timedelta(minutes=15))]
        report = verify_schedules(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
        self.assertEqual([g.gap for g in report.gap_violations], [timedelta(minutes=-5)] * 2)

    def test_horizon_is_half_open_and_utc(self) -> None:
        jobs = [Job("job", parse_cron("0 * * * *"), timedelta(minutes=1))]
        report = verify_schedules(jobs, datetime(2024, 1, 1, 1), datetime(2024, 1, 1, 3))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 1, 1, 1), utc(2024, 1, 1, 2)])

    def test_leap_day_job_in_simulation(self) -> None:
        jobs = [Job("leap", "0 0 29 FEB *", timedelta(hours=1))]
        report = verify_schedules(jobs, utc(2023, 1, 1), utc(2029, 1, 1))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 2, 29), utc(2028, 2, 29)])

    def test_empty_simulation(self) -> None:
        report = verify_schedules([], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak, ConcurrencyPeak(0, None, ()))
        self.assertTrue(report.ok)

    def test_invalid_inputs(self) -> None:
        job = Job("job", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            verify_schedules([job], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            verify_schedules([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            verify_schedules([Job("z", "* * * * *", timedelta(0))], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            verify_schedules([job], utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=0)
        with self.assertRaises(ValueError):
            verify_schedules([job], utc(2024, 1, 1), utc(2024, 1, 2), min_gap=timedelta(-1))
        bad_window = MaintenanceWindow("mw", utc(2024, 1, 1, 2), utc(2024, 1, 1, 1))
        with self.assertRaises(ValueError):
            verify_schedules([job], utc(2024, 1, 1), utc(2024, 1, 2), windows=[bad_window])
        with self.assertRaises(CronParseError):
            verify_schedules([Job("bad", "*/0 * * * *", timedelta(minutes=1))], utc(2024, 1, 1), utc(2024, 1, 2))


if __name__ == "__main__":
    unittest.main()
