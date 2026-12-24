import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_d06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_d06 import (
    CronJob,
    MaintenanceWindow,
    simulate_schedule,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_wildcards_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,31 * *")
        self.assertEqual(expr.minutes, (0, 15, 30, 45))
        self.assertEqual(expr.hours, (9, 13, 17))
        self.assertEqual(expr.days_of_month, (1, 15, 31))
        self.assertEqual(expr.months, tuple(range(1, 13)))
        self.assertEqual(expr.days_of_week, tuple(range(7)))
        self.assertTrue(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
        self.assertEqual(expr.months, (1, 3, 4, 5))
        self.assertEqual(expr.days_of_week, (1, 2, 3, 4, 5))

    def test_sunday_as_seven_is_normalized(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))
        self.assertEqual(parse_cron("0 0 * * 7,SUN").days_of_week, (0,))

    def test_matches(self) -> None:
        expr = parse_cron("30 12 * * MON")
        self.assertTrue(expr.matches(utc(2026, 12, 21, 12, 30, 45)))
        self.assertFalse(expr.matches(utc(2026, 12, 22, 12, 30)))


class TestParseErrors(unittest.TestCase):
    def assert_error(self, expression: str, field: str | None, reason: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason, ctx.exception.reason)

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", None, "expected 5 fields")
        self.assert_error("* * * * * *", None, "expected 5 fields")
        self.assert_error("@daily", None, "expected 5 fields")

    def test_zero_step(self) -> None:
        self.assert_error("*/0 * * * *", "minute", "step must not be zero")
        self.assert_error("* 1-5/0 * * *", "hour", "step must not be zero")

    def test_bad_step(self) -> None:
        self.assert_error("*/x * * * *", "minute", "positive integer")
        self.assert_error("*/ * * * *", "minute", "positive integer")
        self.assert_error("5/10 * * * *", "minute", "requires '*' or a range")

    def test_reversed_range(self) -> None:
        self.assert_error("* 17-9 * * *", "hour", "exceeds end")
        self.assert_error("* * * * FRI-MON", "dow", "exceeds end")

    def test_out_of_bounds_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "outside allowed range")
        self.assert_error("* 24 * * *", "hour", "outside allowed range")
        self.assert_error("* * 0 * *", "dom", "outside allowed range")
        self.assert_error("* * * 13 *", "month", "outside allowed range")
        self.assert_error("* * * * 8", "dow", "outside allowed range")

    def test_malformed_items(self) -> None:
        self.assert_error("1,,2 * * * *", "minute", "empty list item")
        self.assert_error("* * * * MON,", "dow", "empty list item")
        self.assert_error("-5 * * * *", "minute", "invalid value")
        self.assert_error("1-2-3 * * * *", "minute", "invalid value")
        self.assert_error("* * ? * *", "dom", "invalid value")
        self.assert_error("* * L * *", "dom", "invalid value")
        self.assert_error("JAN * * * *", "minute", "invalid value")
        self.assert_error("* * * FOO *", "month", "invalid value")

    def test_impossible_day(self) -> None:
        self.assert_error("0 0 30 2 *", "dom", "never occurs")
        self.assert_error("0 0 31 APR,JUN *", "dom", "never occurs")

    def test_error_message_is_structured(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("*/0 * * * *")
        self.assertEqual(ctx.exception.token, "*/0")
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertEqual(str(ctx.exception), "minute: step must not be zero ('*/0')")


class TestNextFireTimes(unittest.TestCase):
    def test_strictly_after_start(self) -> None:
        self.assertEqual(
            next_fire_times("*/30 * * * *", utc(2026, 1, 1, 10, 0), 3),
            [utc(2026, 1, 1, 10, 30), utc(2026, 1, 1, 11, 0), utc(2026, 1, 1, 11, 30)],
        )

    def test_seconds_are_truncated(self) -> None:
        self.assertEqual(
            next_fire_times("* * * * *", utc(2026, 1, 1, 10, 0, 59, 999), 1),
            [utc(2026, 1, 1, 10, 1)],
        )

    def test_leap_day_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 29 FEB *", utc(2025, 1, 1), 3),
            [utc(2028, 2, 29, 12), utc(2032, 2, 29, 12), utc(2036, 2, 29, 12)],
        )

    def test_leap_day_skips_century_non_leap_year(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 1),
            [utc(2104, 2, 29)],
        )

    def test_day_31_skips_short_months(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2026, 1, 31), 3),
            [utc(2026, 3, 31), utc(2026, 5, 31), utc(2026, 7, 31)],
        )

    def test_last_february_day_in_leap_and_common_years(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 28,29 2 *", utc(2027, 1, 1), 3),
            [utc(2027, 2, 28), utc(2028, 2, 28), utc(2028, 2, 29)],
        )

    def test_named_weekdays(self) -> None:
        # 2026-12-24 is a Thursday.
        self.assertEqual(
            next_fire_times("0 9 * * MON,WED", utc(2026, 12, 24), 3),
            [utc(2026, 12, 28, 9), utc(2026, 12, 30, 9), utc(2027, 1, 4, 9)],
        )

    def test_dom_dow_union_when_both_restricted(self) -> None:
        # Fires on the 1st of the month *or* on any Friday.
        self.assertEqual(
            next_fire_times("0 0 1 * FRI", utc(2026, 12, 24), 4),
            [utc(2026, 12, 25), utc(2027, 1, 1), utc(2027, 1, 8), utc(2027, 1, 15)],
        )

    def test_dom_dow_intersection_when_one_is_wildcard(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 */10 * FRI", utc(2026, 12, 24), 1),
            [utc(2027, 1, 1)],
        )
        self.assertEqual(
            next_fire_times("0 0 13 * *", utc(2026, 12, 24), 1),
            [utc(2027, 1, 13)],
        )

    def test_year_rollover(self) -> None:
        self.assertEqual(
            next_fire_times("59 23 31 DEC *", utc(2026, 12, 31, 23, 59), 1),
            [utc(2027, 12, 31, 23, 59)],
        )

    def test_naive_and_offset_inputs_are_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        expected = [utc(2026, 6, 1, 1, 0)]
        self.assertEqual(
            next_fire_times("0 * * * *", datetime(2026, 6, 1, 0, 30), 1), expected
        )
        self.assertEqual(
            next_fire_times("0 * * * *", datetime(2026, 6, 1, 2, 30, tzinfo=plus_two), 1),
            expected,
        )

    def test_deterministic_and_count_validation(self) -> None:
        expr = parse_cron("7 */5 * * *")
        start = utc(2026, 2, 27)
        self.assertEqual(next_fire_times(expr, start, 20), next_fire_times(expr, start, 20))
        self.assertEqual(next_fire_times(expr, start, 0), [])
        with self.assertRaises(ValueError):
            next_fire_times(expr, start, -1)


class TestSimulateSchedule(unittest.TestCase):
    def test_runs_include_start_and_exclude_end(self) -> None:
        job = CronJob("tick", "0 * * * *", timedelta(minutes=5))
        report = simulate_schedule([job], utc(2026, 1, 1, 0), utc(2026, 1, 1, 3))
        self.assertEqual(
            [run.start for run in report.runs],
            [utc(2026, 1, 1, 0), utc(2026, 1, 1, 1), utc(2026, 1, 1, 2)],
        )
        self.assertTrue(report.ok)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            CronJob("backup", "0 2 * * *", timedelta(minutes=90)),
            CronJob("reindex", "30 2 * * *", timedelta(minutes=30)),
            CronJob("report", "45 2 * * *", timedelta(minutes=10)),
        ]
        report = simulate_schedule(
            jobs, utc(2026, 1, 1), utc(2026, 1, 2), max_concurrency=2
        )
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2026, 1, 1, 2, 45))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            CronJob("a", "0 1 * * *", timedelta(hours=1)),
            CronJob("b", "0 2 * * *", timedelta(hours=1)),
        ]
        report = simulate_schedule(jobs, utc(2026, 1, 1), utc(2026, 1, 2))
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, utc(2026, 1, 1, 1))
        self.assertEqual(report.peak.jobs, ("a",))

    def test_empty_schedule_has_zero_peak(self) -> None:
        job = CronJob("yearly", "0 0 1 JAN *", timedelta(minutes=1))
        report = simulate_schedule([job], utc(2026, 2, 1), utc(2026, 3, 1))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.at)

    def test_maintenance_collisions(self) -> None:
        window = MaintenanceWindow("patching", utc(2026, 1, 3, 1), utc(2026, 1, 3, 3))
        jobs = [
            CronJob("overlaps-start", "30 0 * * SAT", timedelta(minutes=45)),
            CronJob("inside", "0 2 * * SAT", timedelta(minutes=10)),
            CronJob("ends-at-start", "0 0 * * SAT", timedelta(hours=1)),
            CronJob("starts-at-end", "0 3 * * SAT", timedelta(minutes=10)),
        ]
        report = simulate_schedule(
            jobs, utc(2026, 1, 1), utc(2026, 1, 8), maintenance_windows=[window]
        )
        self.assertEqual(
            [(c.run.job, c.run.start, c.window.name) for c in report.collisions],
            [
                ("overlaps-start", utc(2026, 1, 3, 0, 30), "patching"),
                ("inside", utc(2026, 1, 3, 2), "patching"),
            ],
        )
        self.assertFalse(report.ok)

    def test_leap_day_maintenance_collision(self) -> None:
        window = MaintenanceWindow("leap", utc(2028, 2, 29), utc(2028, 3, 1))
        job = CronJob("leap-job", "0 6 29 FEB *", timedelta(minutes=5))
        report = simulate_schedule(
            [job], utc(2027, 1, 1), utc(2029, 1, 1), maintenance_windows=[window]
        )
        self.assertEqual([run.start for run in report.runs], [utc(2028, 2, 29, 6)])
        self.assertEqual(len(report.collisions), 1)

    def test_min_gap_violations(self) -> None:
        jobs = [
            CronJob("sync", "0,20 * * * *", timedelta(minutes=15)),
            CronJob("hourly", "0 * * * *", timedelta(minutes=15)),
        ]
        report = simulate_schedule(
            jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 2), min_gap=timedelta(minutes=10)
        )
        self.assertEqual(
            [(v.job, v.following.start, v.gap) for v in report.gap_violations],
            [
                ("sync", utc(2026, 1, 1, 0, 20), timedelta(minutes=5)),
                ("sync", utc(2026, 1, 1, 1, 20), timedelta(minutes=5)),
            ],
        )
        self.assertFalse(report.ok)

    def test_self_overlap_is_negative_gap(self) -> None:
        job = CronJob("slow", "*/10 * * * *", timedelta(minutes=25))
        report = simulate_schedule(
            [job], utc(2026, 1, 1, 0), utc(2026, 1, 1, 0, 30), min_gap=timedelta(0)
        )
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(
            [v.gap for v in report.gap_violations], [timedelta(minutes=-15)] * 2
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            CronJob("bad", "*/0 * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            CronJob("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ValueError):
            MaintenanceWindow("backwards", utc(2026, 1, 2), utc(2026, 1, 1))
        job = CronJob("dup", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate_schedule([job, job], utc(2026, 1, 1), utc(2026, 1, 2))
        with self.assertRaises(ValueError):
            simulate_schedule([job], utc(2026, 1, 2), utc(2026, 1, 1))


if __name__ == "__main__":
    unittest.main()
