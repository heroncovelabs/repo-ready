import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_a06 import CronParseError, parse_cron
from repo_ready.schedule_verifier_l23_a06 import (
    ConcurrencyPeak,
    Job,
    MaintenanceWindow,
    Run,
    simulate,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParseFields(unittest.TestCase):
    def test_star_range_step_and_list(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,31 * *")
        self.assertEqual(expr.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(expr.hours, frozenset({9, 13, 17}))
        self.assertEqual(expr.days_of_month, frozenset({1, 15, 31}))
        self.assertEqual(expr.months, frozenset(range(1, 13)))
        self.assertEqual(expr.days_of_week, frozenset(range(7)))

    def test_value_with_step_runs_to_field_max(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, frozenset({50, 55}))

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * JAN-mar,Dec Mon-FRI")
        self.assertEqual(expr.months, frozenset({1, 2, 3, 12}))
        self.assertEqual(expr.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({5, 6, 0}))

    def test_restriction_flags(self) -> None:
        expr = parse_cron("0 0 */2 * mon")
        self.assertFalse(expr.dom_restricted)
        self.assertTrue(expr.dow_restricted)


class TestParseErrors(unittest.TestCase):
    def assert_error(self, expression: str, field: str, reason_fragment: str) -> CronParseError:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason_fragment, ctx.exception.reason)
        return ctx.exception

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", "expression", "expected 5 fields, got 4")
        self.assert_error("* * * * * *", "expression", "expected 5 fields, got 6")
        self.assert_error("@daily", "expression", "expected 5 fields, got 1")

    def test_inverted_range(self) -> None:
        error = self.assert_error("0 17-9 * * *", "hour", "range start 17 exceeds range end 9")
        self.assertEqual(error.value, "17-9")

    def test_zero_step(self) -> None:
        self.assert_error("*/0 * * * *", "minute", "step must be positive")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "out of range 0-59")
        self.assert_error("0 24 * * *", "hour", "out of range 0-23")
        self.assert_error("0 0 0 * *", "day_of_month", "out of range 1-31")
        self.assert_error("0 0 * 13 *", "month", "out of range 1-12")
        self.assert_error("0 0 * * 8", "day_of_week", "out of range 0-7")

    def test_malformed_items(self) -> None:
        self.assert_error("1,,2 * * * *", "minute", "empty list item")
        self.assert_error("abc * * * *", "minute", "malformed value")
        self.assert_error("-5 * * * *", "minute", "malformed value")
        self.assert_error("1-2-3 * * * *", "minute", "malformed value")
        self.assert_error("*/x * * * *", "minute", "malformed step")
        self.assert_error("0 0 * * funday", "day_of_week", "malformed value")
        self.assert_error("0 0 * * mon-fri/0", "day_of_week", "step must be positive")

    def test_day_that_never_exists(self) -> None:
        self.assert_error("0 0 30 feb *", "day_of_month", "no listed day exists")
        self.assert_error("0 0 31 4,6,9,11 *", "day_of_month", "no listed day exists")

    def test_error_message_is_readable(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("*/0 * * * *")
        self.assertEqual(str(ctx.exception), "minute field '*/0': step must be positive")


class TestFireTimes(unittest.TestCase):
    def test_next_times_are_strictly_after_start(self) -> None:
        expr = parse_cron("*/30 * * * *")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 1, 1, 10, 0, 30), 3),
            [utc(2024, 1, 1, 10, 30), utc(2024, 1, 1, 11, 0), utc(2024, 1, 1, 11, 30)],
        )
        self.assertEqual(expr.next_fire_times(utc(2024, 1, 1, 10, 0), 1), [utc(2024, 1, 1, 10, 30)])

    def test_leap_day_schedule(self) -> None:
        expr = parse_cron("0 12 29 feb *")
        self.assertEqual(
            expr.next_fire_times(utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        expr = parse_cron("0 0 29 2 *")
        self.assertEqual(
            expr.next_fire_times(utc(2096, 3, 1), 1),
            [utc(2104, 2, 29)],
        )

    def test_month_lengths_skip_short_months(self) -> None:
        expr = parse_cron("0 0 31 * *")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 1, 31), 4),
            [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31), utc(2024, 8, 31)],
        )

    def test_year_rollover(self) -> None:
        expr = parse_cron("59 23 31 dec *")
        self.assertEqual(expr.next_fire_times(utc(2024, 12, 31, 23, 59), 1), [utc(2025, 12, 31, 23, 59)])

    def test_named_weekdays(self) -> None:
        # 2024-01-05 is a Friday.
        expr = parse_cron("30 9 * * mon-fri")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 1, 5, 10), 2),
            [utc(2024, 1, 8, 9, 30), utc(2024, 1, 9, 9, 30)],
        )
        sundays = parse_cron("0 0 * * sun").next_fire_times(utc(2024, 1, 1), 2)
        self.assertEqual(sundays, [utc(2024, 1, 7), utc(2024, 1, 14)])

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # 2024-09-01 is a Sunday; fires on every Friday and on every 13th.
        expr = parse_cron("0 0 13 * fri")
        self.assertEqual(
            expr.next_fire_times(utc(2024, 9, 1), 7),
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

    def test_dom_and_dow_intersect_when_one_is_star(self) -> None:
        expr = parse_cron("0 0 */10 * mon")
        self.assertFalse(expr.dom_restricted)
        # Only Mondays falling on the 1st, 11th, 21st or 31st fire.
        self.assertEqual(
            expr.next_fire_times(utc(2023, 12, 31), 3),
            [utc(2024, 1, 1), utc(2024, 3, 11), utc(2024, 4, 1)],
        )

    def test_matches_and_timezone_conversion(self) -> None:
        expr = parse_cron("0 12 * * *")
        plus_two = timezone(timedelta(hours=2))
        self.assertTrue(expr.matches(datetime(2024, 6, 1, 14, 0, tzinfo=plus_two)))
        self.assertFalse(expr.matches(utc(2024, 6, 1, 14, 0)))
        self.assertEqual(expr.next_fire_times(datetime(2024, 6, 1, 13, 0, tzinfo=plus_two), 1)[0].tzinfo, timezone.utc)

    def test_rejects_naive_datetimes_and_negative_count(self) -> None:
        expr = parse_cron("* * * * *")
        with self.assertRaises(ValueError):
            expr.next_fire_times(datetime(2024, 1, 1), 1)
        with self.assertRaises(ValueError):
            expr.next_fire_times(utc(2024, 1, 1), -1)
        self.assertEqual(expr.next_fire_times(utc(2024, 1, 1), 0), [])

    def test_iteration_is_deterministic(self) -> None:
        expr = parse_cron("7 */5 1-3 * *")
        start = utc(2024, 2, 27)
        self.assertEqual(expr.next_fire_times(start, 20), expr.next_fire_times(start, 20))


class TestSimulator(unittest.TestCase):
    def test_runs_include_horizon_start_and_exclude_end(self) -> None:
        job = Job("tick", "0 * * * *", timedelta(minutes=5))
        report = simulate([job], utc(2024, 1, 1, 0), utc(2024, 1, 1, 3))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 1, 1, h) for h in range(3)])

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 2 * * *", timedelta(minutes=60)),
            Job("reindex", "30 2 * * *", timedelta(minutes=45)),
            Job("report", "45 2 * * *", timedelta(minutes=10)),
            Job("cleanup", "0 4 * * *", timedelta(minutes=10)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), concurrency_limit=2)
        self.assertEqual(report.max_concurrency, 3)
        self.assertEqual(
            report.peaks,
            (
                ConcurrencyPeak(
                    utc(2024, 1, 1, 2, 45), utc(2024, 1, 1, 2, 55), 3, ("backup", "reindex", "report")
                ),
            ),
        )
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_are_not_concurrent(self) -> None:
        jobs = [
            Job("first", "0 1 * * *", timedelta(minutes=30)),
            Job("second", "30 1 * * *", timedelta(minutes=30)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), concurrency_limit=1)
        self.assertEqual(report.max_concurrency, 1)
        self.assertEqual(len(report.peaks), 2)
        self.assertTrue(report.ok)

    def test_maintenance_collisions(self) -> None:
        window = MaintenanceWindow("patching", utc(2024, 1, 7, 3), utc(2024, 1, 7, 4))
        jobs = [
            Job("sunday-backup", "30 2 * * sun", timedelta(minutes=45)),
            Job("hourly", "0 * * * *", timedelta(minutes=1)),
        ]
        report = simulate(jobs, utc(2024, 1, 7), utc(2024, 1, 7, 6), windows=[window])
        collided = [(c.run.job, c.run.start) for c in report.collisions]
        self.assertEqual(
            collided,
            [("sunday-backup", utc(2024, 1, 7, 2, 30)), ("hourly", utc(2024, 1, 7, 3))],
        )
        self.assertTrue(all(c.window is window for c in report.collisions))
        self.assertFalse(report.ok)

    def test_run_ending_at_window_start_does_not_collide(self) -> None:
        window = MaintenanceWindow("patching", utc(2024, 1, 1, 3), utc(2024, 1, 1, 4))
        job = Job("nightly", "0 2 * * *", timedelta(hours=1))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 2), windows=[window])
        self.assertEqual(report.collisions, ())
        self.assertTrue(report.ok)

    def test_minimum_gap_violations(self) -> None:
        job = Job("sync", "0,20 * * * *", timedelta(minutes=15), min_gap=timedelta(minutes=10))
        report = simulate([job], utc(2024, 1, 1, 0), utc(2024, 1, 1, 1))
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.previous, Run("sync", utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 15)))
        self.assertEqual(violation.following.start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(violation.gap, timedelta(minutes=5))
        self.assertEqual(violation.required, timedelta(minutes=10))
        self.assertFalse(report.ok)

    def test_self_overlap_reports_negative_gap(self) -> None:
        job = Job("slow", "*/10 * * * *", timedelta(minutes=25), min_gap=timedelta(0))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-15)] * 2)
        self.assertEqual(report.max_concurrency, 3)

    def test_leap_day_job_in_simulation(self) -> None:
        job = Job("leap", "0 0 29 2 *", timedelta(minutes=1))
        report = simulate([job], utc(2023, 1, 1), utc(2029, 1, 1))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 2, 29), utc(2028, 2, 29)])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            Job("bad", "0 0 * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            Job("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ValueError):
            MaintenanceWindow("backwards", utc(2024, 1, 2), utc(2024, 1, 1))
        job = Job("dup", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            simulate([job], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            simulate([job], datetime(2024, 1, 1), utc(2024, 1, 2))


if __name__ == "__main__":
    unittest.main()
