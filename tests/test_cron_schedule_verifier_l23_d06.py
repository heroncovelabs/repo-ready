import unittest
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.cron_parser_l23_d06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_d06 import (
    MaintenanceWindow,
    ScheduledJob,
    simulate_schedule,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_parses_star_ranges_steps_lists_and_names(self) -> None:
        expr = parse_cron("*/15 0-6/2 1,15 JAN-MAR mon-fri")
        self.assertEqual(expr.minutes, (0, 15, 30, 45))
        self.assertEqual(expr.hours, (0, 2, 4, 6))
        self.assertEqual(expr.days_of_month, (1, 15))
        self.assertEqual(expr.months, (1, 2, 3))
        self.assertEqual(expr.days_of_week, (1, 2, 3, 4, 5))
        self.assertTrue(expr.day_of_month_restricted)
        self.assertTrue(expr.day_of_week_restricted)

    def test_star_fields_cover_full_range(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(len(expr.minutes), 60)
        self.assertEqual(len(expr.hours), 24)
        self.assertEqual(expr.days_of_month, tuple(range(1, 32)))
        self.assertEqual(expr.months, tuple(range(1, 13)))
        self.assertEqual(expr.days_of_week, tuple(range(7)))
        self.assertFalse(expr.day_of_month_restricted)
        self.assertFalse(expr.day_of_week_restricted)

    def test_sunday_seven_folds_into_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, (0,))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))
        self.assertEqual(parse_cron("0 0 * * SAT,SUN").days_of_week, (0, 6))

    def test_stepped_single_value_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, (50, 55))

    def test_named_months_are_case_insensitive(self) -> None:
        self.assertEqual(parse_cron("0 0 1 jan,Jul,DEC *").months, (1, 7, 12))

    def test_matches(self) -> None:
        expr = parse_cron("30 9 * * MON")
        self.assertTrue(expr.matches(utc(2026, 1, 5, 9, 30)))
        self.assertFalse(expr.matches(utc(2026, 1, 6, 9, 30)))


class TestCronParseErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, field: str | None, reason: str) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron(expression)
        self.assertEqual(caught.exception.field, field)
        self.assertIn(reason, caught.exception.reason)

    def test_wrong_field_count(self) -> None:
        self.assert_rejected("* * * *", None, "expected 5 fields, got 4")
        self.assert_rejected("* * * * * *", None, "expected 5 fields, got 6")
        self.assert_rejected("", None, "expected 5 fields, got 0")

    def test_reversed_range(self) -> None:
        self.assert_rejected("10-5 * * * *", "minute", "start after end")
        self.assert_rejected("0 0 * * FRI-MON", "day_of_week", "start after end")

    def test_zero_step(self) -> None:
        self.assert_rejected("*/0 * * * *", "minute", "greater than zero")
        self.assert_rejected("0 1-5/0 * * *", "hour", "greater than zero")

    def test_out_of_range_values(self) -> None:
        self.assert_rejected("60 * * * *", "minute", "outside 0-59")
        self.assert_rejected("0 24 * * *", "hour", "outside 0-23")
        self.assert_rejected("0 0 0 * *", "day_of_month", "outside 1-31")
        self.assert_rejected("0 0 1 13 *", "month", "outside 1-12")
        self.assert_rejected("0 0 * * 8", "day_of_week", "outside 0-7")

    def test_unknown_or_misplaced_names(self) -> None:
        self.assert_rejected("0 0 1 FOO *", "month", "unrecognised value 'FOO'")
        self.assert_rejected("0 0 1 MON *", "month", "unrecognised value 'MON'")
        self.assert_rejected("0 0 * * JAN", "day_of_week", "unrecognised value 'JAN'")

    def test_malformed_items(self) -> None:
        self.assert_rejected("1,,2 * * * *", "minute", "malformed item ''")
        self.assert_rejected("1-2-3 * * * *", "minute", "malformed item")
        self.assert_rejected("-1 * * * *", "minute", "malformed item")
        self.assert_rejected("*/2/3 * * * *", "minute", "malformed item")
        self.assert_rejected("*/x * * * *", "minute", "not a number")
        self.assert_rejected("0 0 1, * *", "day_of_month", "malformed item")

    def test_error_is_structured(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("*/0 * * * *")
        error = caught.exception
        self.assertIsInstance(error, ValueError)
        self.assertEqual(
            error.to_dict(),
            {"field": "minute", "text": "*/0", "reason": "step must be greater than zero"},
        )
        self.assertIn("minute field", str(error))


class TestFireTimes(unittest.TestCase):
    def test_leap_day_schedule_skips_non_leap_years(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 29 2 *", utc(2025, 1, 1), 3),
            [utc(2028, 2, 29, 12), utc(2032, 2, 29, 12), utc(2036, 2, 29, 12)],
        )
        self.assertEqual(next_fire_times("0 12 29 2 *", utc(2024, 1, 1), 1), [utc(2024, 2, 29, 12)])

    def test_century_non_leap_year_is_skipped(self) -> None:
        self.assertEqual(next_fire_times("0 0 29 2 *", utc(2097, 1, 1), 1), [utc(2104, 2, 29)])

    def test_month_lengths(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2025, 1, 1), 4),
            [utc(2025, 1, 31), utc(2025, 3, 31), utc(2025, 5, 31), utc(2025, 7, 31)],
        )

    def test_named_weekday_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("30 9 * * MON", utc(2026, 1, 1), 3),
            [utc(2026, 1, 5, 9, 30), utc(2026, 1, 12, 9, 30), utc(2026, 1, 19, 9, 30)],
        )

    def test_weekday_range_skips_weekend(self) -> None:
        # 2026-01-02 is a Friday.
        self.assertEqual(
            next_fire_times("0 8 * * MON-FRI", utc(2026, 1, 2, 9), 2),
            [utc(2026, 1, 5, 8), utc(2026, 1, 6, 8)],
        )

    def test_restricted_dom_and_dow_use_union(self) -> None:
        # Fridays plus the 13th (a Tuesday in January 2026).
        self.assertEqual(
            next_fire_times("0 0 13 * FRI", utc(2026, 1, 1), 4),
            [utc(2026, 1, 2), utc(2026, 1, 9), utc(2026, 1, 13), utc(2026, 1, 16)],
        )

    def test_starred_dom_with_dow_uses_intersection(self) -> None:
        # Days 1, 11, 21, 31 that are also Sundays.
        self.assertEqual(
            next_fire_times("0 0 */10 * SUN", utc(2026, 1, 1), 3),
            [utc(2026, 1, 11), utc(2026, 2, 1), utc(2026, 3, 1)],
        )

    def test_year_rollover(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 1 JAN *", utc(2025, 12, 31, 23, 59), 2),
            [utc(2026, 1, 1), utc(2027, 1, 1)],
        )

    def test_start_is_exclusive_unless_inclusive(self) -> None:
        start = utc(2026, 3, 1, 10, 0)
        self.assertEqual(next_fire_times("0 10 * * *", start, 1), [utc(2026, 3, 2, 10)])
        self.assertEqual(next_fire_times("0 10 * * *", start, 1, inclusive=True), [start])

    def test_seconds_round_up_to_next_minute(self) -> None:
        start = utc(2026, 3, 1, 10, 0, 30)
        self.assertEqual(
            next_fire_times("* * * * *", start, 1, inclusive=True), [utc(2026, 3, 1, 10, 1)]
        )

    def test_aware_and_naive_starts_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        self.assertEqual(
            next_fire_times("0 * * * *", datetime(2026, 3, 1, 12, 30, tzinfo=plus_two), 1),
            [utc(2026, 3, 1, 11)],
        )
        self.assertEqual(
            next_fire_times("0 * * * *", datetime(2026, 3, 1, 12, 30), 1), [utc(2026, 3, 1, 13)]
        )

    def test_iteration_is_deterministic(self) -> None:
        first = next_fire_times("*/7 */5 * * *", utc(2026, 6, 1), 50)
        second = next_fire_times(parse_cron("*/7 */5 * * *"), utc(2026, 6, 1), 50)
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(set(first)))

    def test_iterator_is_lazy(self) -> None:
        iterator = iter_fire_times("0 0 * * *", utc(2026, 1, 1))
        self.assertEqual(next(iterator), utc(2026, 1, 2))
        self.assertEqual(next(iterator), utc(2026, 1, 3))

    def test_impossible_schedule_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "never fires"):
            next_fire_times("0 0 30 2 *", utc(2026, 1, 1), 1)
        self.assertEqual(next_fire_times("0 0 30 2 *", utc(2026, 1, 1), 0), [])

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2026, 1, 1), -1)


class TestSimulateSchedule(unittest.TestCase):
    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            ScheduledJob("backup", "0 * * * *", timedelta(minutes=30)),
            ScheduledJob("report", "15 * * * *", timedelta(minutes=30)),
            ScheduledJob("cleanup", "20 * * * *", timedelta(minutes=5)),
        ]
        report = simulate_schedule(jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 1))
        self.assertEqual(len(report.runs), 3)
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(len(report.peak_intervals), 1)
        peak = report.peak_intervals[0]
        self.assertEqual((peak.start, peak.end), (utc(2026, 1, 1, 0, 20), utc(2026, 1, 1, 0, 25)))
        self.assertEqual(peak.jobs, ("backup", "cleanup", "report"))
        self.assertEqual(report.concurrency_violations, ())
        self.assertTrue(report.ok)

    def test_concurrency_limit_violations(self) -> None:
        jobs = [
            ScheduledJob("backup", "0 * * * *", timedelta(minutes=30)),
            ScheduledJob("report", "15 * * * *", timedelta(minutes=30)),
            ScheduledJob("cleanup", "20 * * * *", timedelta(minutes=5)),
        ]
        report = simulate_schedule(
            jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 2), max_concurrency=2
        )
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(
            [(v.start, v.end) for v in report.concurrency_violations],
            [
                (utc(2026, 1, 1, 0, 20), utc(2026, 1, 1, 0, 25)),
                (utc(2026, 1, 1, 1, 20), utc(2026, 1, 1, 1, 25)),
            ],
        )
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [ScheduledJob("hourly", "0 * * * *", timedelta(hours=1))]
        report = simulate_schedule(jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 3))
        self.assertEqual(report.peak_concurrency, 1)

    def test_maintenance_window_collisions(self) -> None:
        jobs = [
            ScheduledJob("sync", "*/30 * * * *", timedelta(minutes=10)),
            ScheduledJob("prewarm", "55 1 * * *", timedelta(minutes=10)),
            ScheduledJob("touching", "50 1 * * *", timedelta(minutes=10)),
        ]
        window = MaintenanceWindow("db-upgrade", utc(2026, 1, 1, 2), utc(2026, 1, 1, 3))
        report = simulate_schedule(
            jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 4), maintenance_windows=[window]
        )
        self.assertEqual(
            [(c.job, c.window, c.run_start) for c in report.maintenance_collisions],
            [
                ("prewarm", "db-upgrade", utc(2026, 1, 1, 1, 55)),
                ("sync", "db-upgrade", utc(2026, 1, 1, 2, 0)),
                ("sync", "db-upgrade", utc(2026, 1, 1, 2, 30)),
            ],
        )
        self.assertFalse(report.ok)

    def test_min_gap_violations(self) -> None:
        jobs = [
            ScheduledJob("poll", "*/10 * * * *", timedelta(minutes=8), min_gap=timedelta(minutes=5)),
            ScheduledJob("relaxed", "0 * * * *", timedelta(minutes=8), min_gap=timedelta(minutes=5)),
        ]
        report = simulate_schedule(jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 0, 30))
        self.assertEqual(len(report.gap_violations), 2)
        first = report.gap_violations[0]
        self.assertEqual(first.job, "poll")
        self.assertEqual(first.previous_end, utc(2026, 1, 1, 0, 8))
        self.assertEqual(first.next_start, utc(2026, 1, 1, 0, 10))
        self.assertEqual(first.gap, timedelta(minutes=2))
        self.assertEqual(first.required, timedelta(minutes=5))

    def test_self_overlap_reports_negative_gap(self) -> None:
        jobs = [ScheduledJob("slow", "*/10 * * * *", timedelta(minutes=15), min_gap=timedelta(0))]
        report = simulate_schedule(jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 0, 20))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)])
        self.assertEqual(report.peak_concurrency, 2)

    def test_horizon_is_start_inclusive_end_exclusive(self) -> None:
        jobs = [ScheduledJob("hourly", "0 * * * *", timedelta(minutes=1))]
        report = simulate_schedule(jobs, utc(2026, 1, 1, 0), utc(2026, 1, 1, 2))
        self.assertEqual([run.start for run in report.runs], [utc(2026, 1, 1, 0), utc(2026, 1, 1, 1)])

    def test_no_runs_reports_zero_peak(self) -> None:
        jobs = [ScheduledJob("yearly", "0 0 1 1 *", timedelta(minutes=1))]
        report = simulate_schedule(jobs, utc(2026, 3, 1), utc(2026, 4, 1))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak_concurrency, 0)
        self.assertEqual(report.peak_intervals, ())

    def test_invalid_inputs_rejected(self) -> None:
        start, end = utc(2026, 1, 1), utc(2026, 1, 2)
        job = ScheduledJob("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaisesRegex(ValueError, "after start"):
            simulate_schedule([job], end, start)
        with self.assertRaisesRegex(ValueError, "unique"):
            simulate_schedule([job, job], start, end)
        with self.assertRaisesRegex(ValueError, "positive duration"):
            simulate_schedule([ScheduledJob("z", "* * * * *", timedelta(0))], start, end)
        with self.assertRaisesRegex(ValueError, "must end after"):
            simulate_schedule([job], start, end, maintenance_windows=[MaintenanceWindow("w", end, start)])
        with self.assertRaises(CronParseError):
            simulate_schedule([ScheduledJob("bad", "*/0 * * * *", timedelta(minutes=1))], start, end)


if __name__ == "__main__":
    unittest.main()
