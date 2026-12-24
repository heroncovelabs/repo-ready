import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_d06 import CronParseError, parse_cron
from repo_ready.schedule_verifier_l23_d06 import (
    MaintenanceWindow,
    ScheduledJob,
    ScheduleError,
    verify_schedule,
)


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


class TestCronParser(unittest.TestCase):
    def test_star_covers_full_range(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.minutes, tuple(range(60)))
        self.assertEqual(expr.hours, tuple(range(24)))
        self.assertEqual(expr.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(expr.months, frozenset(range(1, 13)))
        self.assertEqual(expr.days_of_week, frozenset(range(7)))

    def test_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(expr.minutes, (0, 15, 30, 45))
        self.assertEqual(expr.hours, (9, 13, 17))
        self.assertEqual(expr.days_of_month, frozenset({1, 15, 20, 21, 22}))

    def test_single_value_with_step_runs_to_field_max(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, (50, 55))

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan,Mar-MAY mon-fri")
        self.assertEqual(expr.months, frozenset({1, 3, 4, 5}))
        self.assertEqual(expr.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_sunday_as_seven_is_normalised(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))

    def test_source_is_whitespace_normalised(self) -> None:
        self.assertEqual(parse_cron("  0   12 * *\tSUN ").source, "0 12 * * SUN")


class TestCronParseErrors(unittest.TestCase):
    def assert_error(self, expression, field, reason_fragment):
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason_fragment, ctx.exception.reason)
        return ctx.exception

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", None, "expected 5 fields, got 4")
        self.assert_error("* * * * * *", None, "expected 5 fields, got 6")
        self.assert_error("", None, "expected 5 fields, got 0")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "outside 0-59")
        self.assert_error("* 24 * * *", "hour", "outside 0-23")
        self.assert_error("* * 0 * *", "day_of_month", "outside 1-31")
        self.assert_error("* * * 13 *", "month", "outside 1-12")
        self.assert_error("* * * * 8", "day_of_week", "outside 0-7")

    def test_reversed_range(self) -> None:
        error = self.assert_error("30-10 * * * *", "minute", "greater than end")
        self.assertEqual(error.token, "30-10")
        self.assert_error("* * * * FRI-MON", "day_of_week", "greater than end")

    def test_zero_and_malformed_steps(self) -> None:
        error = self.assert_error("*/0 * * * *", "minute", "must not be zero")
        self.assertEqual(error.token, "*/0")
        self.assert_error("* */ * * *", "hour", "positive integer")
        self.assert_error("* */-2 * * *", "hour", "positive integer")
        self.assert_error("* * * */x *", "month", "positive integer")

    def test_malformed_tokens(self) -> None:
        self.assert_error("1,,2 * * * *", "minute", "empty list item")
        self.assert_error("a * * * *", "minute", "unrecognised value")
        self.assert_error("1-2-3 * * * *", "minute", "unrecognised value")
        self.assert_error("* * * * MONDAY", "day_of_week", "unrecognised value")
        self.assert_error("* * * * JAN", "day_of_week", "unrecognised value")
        self.assert_error("* * * MON *", "month", "unrecognised value")
        self.assert_error("? * * * *", "minute", "unrecognised value")

    def test_impossible_day_of_month(self) -> None:
        self.assert_error("0 0 30 2 *", "day_of_month", "never occurs")
        self.assert_error("0 0 31 APR,JUN *", "day_of_month", "never occurs")

    def test_error_is_value_error_with_readable_message(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_cron("*/0 * * * *")
        self.assertEqual(str(ctx.exception), "invalid cron minute field '*/0': step must not be zero")

    def test_non_string_expression(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)


class TestFireTimes(unittest.TestCase):
    def test_next_times_are_strictly_after_start(self) -> None:
        expr = parse_cron("*/20 * * * *")
        self.assertEqual(
            expr.next_fire_times(utc(2025, 1, 1, 10, 20), 3),
            [utc(2025, 1, 1, 10, 40), utc(2025, 1, 1, 11, 0), utc(2025, 1, 1, 11, 20)],
        )

    def test_seconds_round_up_to_next_minute(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.next_fire_times(utc(2025, 1, 1, 0, 0, 30), 1), [utc(2025, 1, 1, 0, 1)])

    def test_inclusive_iteration_includes_start(self) -> None:
        expr = parse_cron("0 * * * *")
        self.assertEqual(next(expr.iter_fire_times(utc(2025, 1, 1, 5), inclusive=True)), utc(2025, 1, 1, 5))

    def test_leap_day_schedule(self) -> None:
        expr = parse_cron("0 12 29 FEB *")
        self.assertEqual(
            expr.next_fire_times(utc(2023, 6, 1), 3),
            [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        expr = parse_cron("0 0 29 2 *")
        self.assertEqual(expr.next_fire_times(utc(2096, 3, 1), 1), [utc(2104, 2, 29)])

    def test_day_31_skips_short_months(self) -> None:
        expr = parse_cron("0 0 31 * *")
        self.assertEqual(
            expr.next_fire_times(utc(2025, 1, 31), 3),
            [utc(2025, 3, 31), utc(2025, 5, 31), utc(2025, 7, 31)],
        )

    def test_month_and_year_rollover(self) -> None:
        expr = parse_cron("59 23 31 * *")
        self.assertEqual(expr.next_fire_times(utc(2024, 12, 31, 23, 59), 1), [utc(2025, 1, 31, 23, 59)])

    def test_named_weekdays(self) -> None:
        expr = parse_cron("30 9 * * MON,WED,FRI")
        times = expr.next_fire_times(utc(2025, 1, 1), 4)  # 2025-01-01 is a Wednesday
        self.assertEqual(
            times,
            [utc(2025, 1, 1, 9, 30), utc(2025, 1, 3, 9, 30), utc(2025, 1, 6, 9, 30), utc(2025, 1, 8, 9, 30)],
        )
        self.assertEqual([t.strftime("%a") for t in times], ["Wed", "Fri", "Mon", "Wed"])

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        expr = parse_cron("0 0 13 * FRI")
        times = expr.next_fire_times(utc(2025, 6, 1), 4)
        # Fridays of June 2025 (6, 13, 20, 27); the 13th is also a Friday.
        self.assertEqual(times, [utc(2025, 6, 6), utc(2025, 6, 13), utc(2025, 6, 20), utc(2025, 6, 27)])
        self.assertEqual(expr.next_fire_times(utc(2025, 7, 1), 2), [utc(2025, 7, 4), utc(2025, 7, 11)])
        self.assertEqual(expr.next_fire_times(utc(2025, 7, 11), 1), [utc(2025, 7, 13)])

    def test_dom_star_means_only_dow_applies(self) -> None:
        expr = parse_cron("0 0 * * SUN")
        self.assertEqual(expr.next_fire_times(utc(2025, 1, 1), 2), [utc(2025, 1, 5), utc(2025, 1, 12)])

    def test_stepped_star_dom_is_unrestricted(self) -> None:
        expr = parse_cron("0 0 */2 * MON")
        # Only odd days that are also Mondays match: 2025-01-13, 2025-01-27.
        self.assertEqual(expr.next_fire_times(utc(2025, 1, 1), 2), [utc(2025, 1, 13), utc(2025, 1, 27)])

    def test_naive_and_offset_datetimes_are_utc(self) -> None:
        expr = parse_cron("0 * * * *")
        self.assertEqual(expr.next_fire_times(datetime(2025, 1, 1, 0, 30), 1), [utc(2025, 1, 1, 1)])
        plus_two = timezone(timedelta(hours=2))
        self.assertEqual(
            expr.next_fire_times(datetime(2025, 1, 1, 2, 30, tzinfo=plus_two), 1), [utc(2025, 1, 1, 1)]
        )

    def test_matches(self) -> None:
        expr = parse_cron("0 12 29 2 *")
        self.assertTrue(expr.matches(utc(2024, 2, 29, 12, 0, 45)))
        self.assertFalse(expr.matches(utc(2024, 2, 29, 12, 1)))

    def test_deterministic_and_count_validation(self) -> None:
        expr = parse_cron("*/7 */5 * * *")
        start = utc(2025, 3, 1)
        self.assertEqual(expr.next_fire_times(start, 50), expr.next_fire_times(start, 50))
        self.assertEqual(expr.next_fire_times(start, 0), [])
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                expr.next_fire_times(start, bad)


class TestScheduleVerifier(unittest.TestCase):
    def test_runs_are_simulated_in_half_open_window(self) -> None:
        report = verify_schedule(
            [ScheduledJob("hourly", "0 * * * *", 10)], utc(2025, 1, 1, 0), utc(2025, 1, 1, 3)
        )
        self.assertEqual([run.start for run in report.runs], [utc(2025, 1, 1, h) for h in range(3)])
        self.assertEqual(report.runs[0].end, utc(2025, 1, 1, 0, 10))
        self.assertTrue(report.ok)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            ScheduledJob("backup", "0 2 * * *", 60),
            ScheduledJob("reindex", "30 2 * * *", 45),
            ScheduledJob("report", "45 2 * * *", 10),
            ScheduledJob("cleanup", "*/30 * * * *", 5),
        ]
        report = verify_schedule(jobs, utc(2025, 1, 1), utc(2025, 1, 2), max_concurrency=2)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2025, 1, 1, 2, 30))
        self.assertEqual(report.peak.jobs, ("backup", "cleanup", "reindex"))
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [ScheduledJob("a", "0 * * * *", 30), ScheduledJob("b", "30 * * * *", 30)]
        report = verify_schedule(jobs, utc(2025, 1, 1), utc(2025, 1, 1, 6), max_concurrency=1)
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, utc(2025, 1, 1))
        self.assertTrue(report.ok)

    def test_empty_schedule_has_zero_peak(self) -> None:
        report = verify_schedule(
            [ScheduledJob("leap", "0 0 29 2 *", 5)], utc(2025, 1, 1), utc(2025, 12, 31)
        )
        self.assertEqual(report.runs, ())
        self.assertEqual((report.peak.count, report.peak.at, report.peak.jobs), (0, None, ()))

    def test_maintenance_collisions(self) -> None:
        window = MaintenanceWindow("db-upgrade", utc(2025, 1, 1, 3), utc(2025, 1, 1, 4))
        jobs = [
            ScheduledJob("long", "30 2 * * *", 31),  # 02:30-03:01 overlaps the window start
            ScheduledJob("touching", "0 2 * * *", 60),  # ends exactly at 03:00
            ScheduledJob("inside", "15 3 * * *", 5),
            ScheduledJob("after", "0 4 * * *", 5),  # starts exactly at window end
        ]
        report = verify_schedule(jobs, utc(2025, 1, 1), utc(2025, 1, 2), maintenance_windows=[window])
        self.assertEqual(
            [(c.window, c.run.job, c.run.start) for c in report.collisions],
            [("db-upgrade", "long", utc(2025, 1, 1, 2, 30)), ("db-upgrade", "inside", utc(2025, 1, 1, 3, 15))],
        )
        self.assertFalse(report.ok)

    def test_leap_day_maintenance_collision(self) -> None:
        window = MaintenanceWindow("leap-freeze", utc(2024, 2, 29), utc(2024, 3, 1))
        jobs = [ScheduledJob("monthly-close", "0 23 28-31 * *", 30)]
        report = verify_schedule(jobs, utc(2024, 2, 1), utc(2024, 3, 2), maintenance_windows=[window])
        self.assertEqual([c.run.start for c in report.collisions], [utc(2024, 2, 29, 23)])

    def test_min_gap_violations(self) -> None:
        jobs = [ScheduledJob("sync", "0,20 * * * *", 15), ScheduledJob("ok", "0 */6 * * *", 5)]
        report = verify_schedule(jobs, utc(2025, 1, 1), utc(2025, 1, 1, 2), min_gap_minutes=10)
        self.assertEqual(
            [(v.job, v.previous.start, v.following.start, v.gap_minutes) for v in report.gap_violations],
            [("sync", utc(2025, 1, 1, 0), utc(2025, 1, 1, 0, 20), 5), ("sync", utc(2025, 1, 1, 1), utc(2025, 1, 1, 1, 20), 5)],
        )
        self.assertFalse(report.ok)

    def test_self_overlapping_job_has_negative_gap(self) -> None:
        report = verify_schedule(
            [ScheduledJob("slow", "*/10 * * * *", 15)], utc(2025, 1, 1), utc(2025, 1, 1, 0, 20)
        )
        self.assertEqual([v.gap_minutes for v in report.gap_violations], [-5])
        self.assertEqual(report.peak.count, 2)

    def test_report_is_independent_of_job_order(self) -> None:
        jobs = [ScheduledJob("a", "*/7 * * * *", 9), ScheduledJob("b", "*/11 * * * *", 4)]
        window = [MaintenanceWindow("w", utc(2025, 1, 1, 1), utc(2025, 1, 1, 2))]
        args = (utc(2025, 1, 1), utc(2025, 1, 1, 4))
        self.assertEqual(
            verify_schedule(jobs, *args, maintenance_windows=window, min_gap_minutes=3),
            verify_schedule(jobs[::-1], *args, maintenance_windows=window, min_gap_minutes=3),
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            ScheduledJob("bad", "*/0 * * * *", 5)
        with self.assertRaises(ScheduleError):
            ScheduledJob("zero", "* * * * *", 0)
        with self.assertRaises(ScheduleError):
            ScheduledJob(" ", "* * * * *", 1)
        with self.assertRaises(ScheduleError):
            MaintenanceWindow("w", utc(2025, 1, 2), utc(2025, 1, 1))
        job = ScheduledJob("a", "* * * * *", 1)
        with self.assertRaises(ScheduleError):
            verify_schedule([job], utc(2025, 1, 2), utc(2025, 1, 1))
        with self.assertRaises(ScheduleError):
            verify_schedule([job, ScheduledJob("a", "0 * * * *", 1)], utc(2025, 1, 1), utc(2025, 1, 2))
        with self.assertRaises(ScheduleError):
            verify_schedule([job], utc(2025, 1, 1), utc(2025, 1, 2), min_gap_minutes=-1)
        with self.assertRaises(ScheduleError):
            verify_schedule([job], utc(2025, 1, 1), utc(2025, 1, 2), max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
