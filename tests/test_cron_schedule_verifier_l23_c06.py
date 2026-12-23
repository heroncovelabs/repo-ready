import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_c06 import (
    Job,
    MaintenanceWindow,
    simulate,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_star_matches_full_range(self) -> None:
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

    def test_single_value_with_step_runs_to_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, frozenset({50, 55}))

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan-Mar,DEC mon-FRI")
        self.assertEqual(cron.months, frozenset({1, 2, 3, 12}))
        self.assertEqual(cron.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertTrue(cron.dow_restricted)

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_whitespace_between_fields_is_flexible(self) -> None:
        self.assertEqual(parse_cron("  5\t4  * * *  ").minutes, frozenset({5}))


class TestParseErrors(unittest.TestCase):
    def assert_error(self, expression: str, field: str, reason_fragment: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason_fragment, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", "expression", "expected 5 fields, found 4")
        self.assert_error("* * * * * *", "expression", "expected 5 fields, found 6")
        self.assert_error("", "expression", "found 0")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "outside 0-59")
        self.assert_error("* 24 * * *", "hour", "outside 0-23")
        self.assert_error("* * 0 * *", "day_of_month", "outside 1-31")
        self.assert_error("* * * 13 *", "month", "outside 1-12")
        self.assert_error("* * * * 8", "day_of_week", "outside 0-7")

    def test_reversed_range(self) -> None:
        self.assert_error("30-10 * * * *", "minute", "range start 30 exceeds end 10")
        self.assert_error("* * * * FRI-MON", "day_of_week", "range start 5 exceeds end 1")

    def test_zero_step(self) -> None:
        self.assert_error("*/0 * * * *", "minute", "step must not be zero")
        self.assert_error("* 1-5/0 * * *", "hour", "step must not be zero")

    def test_malformed_fields(self) -> None:
        cases = {
            "1,,2 * * * *": ("minute", "empty list element"),
            "1, * * * *": ("minute", "empty list element"),
            "1- * * * *": ("minute", "malformed value"),
            "-5 * * * *": ("minute", "malformed value"),
            "1-2-3 * * * *": ("minute", "malformed value"),
            "*/x * * * *": ("minute", "step must be a positive integer"),
            "5/ * * * *": ("minute", "step must be a positive integer"),
            "*/-1 * * * *": ("minute", "step must be a positive integer"),
            "? * * * *": ("minute", "malformed value"),
            "* * L * *": ("day_of_month", "malformed value"),
            "* * * JANUARY *": ("month", "malformed value"),
            "* * * * MON#2": ("day_of_week", "malformed value"),
            "* * * MON *": ("month", "malformed value"),
        }
        for expression, (field, reason) in cases.items():
            with self.subTest(expression=expression):
                self.assert_error(expression, field, reason)

    def test_error_message_names_field_and_text(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("* * * * */0")
        self.assertEqual(ctx.exception.text, "*/0")
        self.assertIn("day_of_week", str(ctx.exception))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)  # type: ignore[arg-type]


class TestNextFireTimes(unittest.TestCase):
    def test_every_fifteen_minutes_strictly_after_start(self) -> None:
        self.assertEqual(
            next_fire_times("*/15 * * * *", utc(2024, 1, 1, 0, 0), 3),
            [utc(2024, 1, 1, 0, 15), utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 0, 45)],
        )

    def test_seconds_are_rounded_up_to_next_minute(self) -> None:
        self.assertEqual(
            next_fire_times("* * * * *", utc(2024, 1, 1, 0, 0, 30), 1),
            [utc(2024, 1, 1, 0, 1)],
        )

    def test_inclusive_start(self) -> None:
        fires = iter_fire_times("0 * * * *", utc(2024, 1, 1, 5, 0), inclusive=True)
        self.assertEqual(next(fires), utc(2024, 1, 1, 5, 0))

    def test_year_rollover(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 1 * *", utc(2024, 12, 15), 2),
            [utc(2025, 1, 1), utc(2025, 2, 1)],
        )

    def test_day_31_skips_short_months(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2023, 1, 31, 12), 4),
            [utc(2023, 3, 31), utc(2023, 5, 31), utc(2023, 7, 31), utc(2023, 8, 31)],
        )

    def test_leap_day_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("30 12 29 FEB *", utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 12, 30), utc(2028, 2, 29, 12, 30), utc(2032, 2, 29, 12, 30)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 2),
            [utc(2104, 2, 29), utc(2108, 2, 29)],
        )

    def test_last_day_of_february_in_leap_year(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 28,29 2 *", utc(2024, 1, 1), 3),
            [utc(2024, 2, 28), utc(2024, 2, 29), utc(2025, 2, 28)],
        )

    def test_named_weekdays(self) -> None:
        # 2024-01-05 is a Friday.
        self.assertEqual(
            next_fire_times("0 9 * * MON-FRI", utc(2024, 1, 5, 9, 0), 2),
            [utc(2024, 1, 8, 9), utc(2024, 1, 9, 9)],
        )
        self.assertEqual(
            next_fire_times("0 0 * * SUN", utc(2024, 1, 1), 2),
            [utc(2024, 1, 7), utc(2024, 1, 14)],
        )

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # 13th of the month OR any Friday.
        self.assertEqual(
            next_fire_times("0 0 13 * FRI", utc(2024, 9, 1), 4),
            [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)],
        )

    def test_dom_and_dow_intersection_when_one_is_star(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 * * FRI", utc(2024, 9, 1), 2),
            [utc(2024, 9, 6), utc(2024, 9, 13)],
        )
        self.assertEqual(
            next_fire_times("0 0 */10 * *", utc(2024, 9, 1), 3),
            [utc(2024, 9, 11), utc(2024, 9, 21), utc(2024, 10, 1)],
        )

    def test_leap_day_on_weekday_union(self) -> None:
        # Feb 29 OR any Monday in February.
        fires = next_fire_times("0 0 29 2 MON", utc(2024, 2, 20), 3)
        self.assertEqual(fires, [utc(2024, 2, 26), utc(2024, 2, 29), utc(2025, 2, 3)])

    def test_non_utc_and_naive_inputs_normalised(self) -> None:
        tz = timezone(timedelta(hours=5))
        aware = next_fire_times("0 0 * * *", datetime(2024, 1, 1, 6, 0, tzinfo=tz), 1)
        naive = next_fire_times("0 0 * * *", datetime(2024, 1, 1, 1, 0), 1)
        self.assertEqual(aware, [utc(2024, 1, 2)])
        self.assertEqual(naive, [utc(2024, 1, 2)])
        self.assertIs(aware[0].tzinfo, UTC)

    def test_deterministic(self) -> None:
        expression = "7,37 */3 * * 1-5"
        start = utc(2024, 2, 27)
        self.assertEqual(
            next_fire_times(expression, start, 20), next_fire_times(expression, start, 20)
        )

    def test_count_zero_and_negative(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)

    def test_impossible_date_never_fires(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("0 0 30 2 *", utc(2024, 1, 1), 1)

    def test_until_bounds_iteration(self) -> None:
        fires = list(iter_fire_times("0 0 30 2 *", utc(2024, 1, 1), until=utc(2025, 1, 1)))
        self.assertEqual(fires, [])
        fires = list(iter_fire_times("0 */6 * * *", utc(2024, 1, 1), until=utc(2024, 1, 2)))
        self.assertEqual(fires, [utc(2024, 1, 1, 6), utc(2024, 1, 1, 12), utc(2024, 1, 1, 18)])


class TestSimulate(unittest.TestCase):
    start = utc(2024, 1, 1)
    end = utc(2024, 1, 2)

    def test_runs_within_half_open_horizon(self) -> None:
        report = simulate([Job("hourly", "0 * * * *", 10)], self.start, self.end)
        self.assertEqual(len(report.runs), 24)
        self.assertEqual(report.runs[0].start, self.start)
        self.assertEqual(report.runs[-1].start, utc(2024, 1, 1, 23))
        self.assertEqual(report.runs[0].end, utc(2024, 1, 1, 0, 10))

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 2 * * *", 60),
            Job("reindex", "30 2 * * *", 20),
            Job("report", "*/15 * * * *", 5),
        ]
        report = simulate(jobs, self.start, self.end)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2024, 1, 1, 2, 30))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [Job("a", "0 1 * * *", 30), Job("b", "30 1 * * *", 30)]
        report = simulate(jobs, self.start, self.end)
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, utc(2024, 1, 1, 1, 0))

    def test_no_runs_gives_empty_peak(self) -> None:
        report = simulate([Job("leap", "0 0 29 2 *", 5)], self.start, self.end)
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.at)
        self.assertTrue(report.ok)

    def test_max_concurrency_exceeded(self) -> None:
        jobs = [Job("a", "0 3 * * *", 30), Job("b", "10 3 * * *", 30)]
        self.assertFalse(simulate(jobs, self.start, self.end, max_concurrency=1).ok)
        report = simulate(jobs, self.start, self.end, max_concurrency=2)
        self.assertFalse(report.concurrency_exceeded)
        self.assertTrue(report.ok)

    def test_maintenance_window_collisions(self) -> None:
        window = MaintenanceWindow("db-patch", utc(2024, 1, 1, 3, 0), utc(2024, 1, 1, 4, 0))
        jobs = [
            Job("overlaps-start", "45 2 * * *", 30),
            Job("inside", "15 3 * * *", 5),
            Job("touches-end", "0 4 * * *", 10),
            Job("ends-at-start", "30 2 * * *", 30),
        ]
        report = simulate(jobs, self.start, self.end, windows=[window])
        self.assertEqual(
            [(c.job, c.run_start, c.window) for c in report.collisions],
            [
                ("overlaps-start", utc(2024, 1, 1, 2, 45), "db-patch"),
                ("inside", utc(2024, 1, 1, 3, 15), "db-patch"),
            ],
        )
        self.assertFalse(report.ok)

    def test_collisions_on_leap_day_window(self) -> None:
        window = MaintenanceWindow("leap", utc(2024, 2, 29), utc(2024, 3, 1))
        job = Job("weekly", "0 12 * * THU", 30)
        report = simulate([job], utc(2024, 2, 1), utc(2024, 3, 31), windows=[window])
        self.assertEqual([c.run_start for c in report.collisions], [utc(2024, 2, 29, 12)])

    def test_min_gap_violations(self) -> None:
        job = Job("sync", "0,20 * * * *", 15)
        report = simulate(
            [job], self.start, utc(2024, 1, 1, 1), min_gap=timedelta(minutes=10)
        )
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "sync")
        self.assertEqual(violation.previous_end, utc(2024, 1, 1, 0, 15))
        self.assertEqual(violation.next_start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(violation.gap, timedelta(minutes=5))

    def test_self_overlap_is_gap_violation_by_default(self) -> None:
        report = simulate([Job("slow", "*/10 * * * *", 15)], self.start, utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)] * 2)
        self.assertEqual(report.peak.count, 2)

    def test_clean_schedule_is_ok(self) -> None:
        window = MaintenanceWindow("night", utc(2024, 1, 1, 1), utc(2024, 1, 1, 2))
        jobs = [Job("a", "0 6 * * *", 30), Job("b", "0 18 * * *", 30)]
        report = simulate(jobs, self.start, self.end, windows=[window], min_gap=timedelta(hours=1))
        self.assertTrue(report.ok)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            Job("bad", "*/0 * * * *", 5)
        with self.assertRaises(ValueError):
            Job("bad", "* * * * *", 0)
        with self.assertRaises(ValueError):
            MaintenanceWindow("w", utc(2024, 1, 2), utc(2024, 1, 1))
        job = Job("a", "* * * * *", 1)
        with self.assertRaises(ValueError):
            simulate([job, Job("a", "0 * * * *", 1)], self.start, self.end)
        with self.assertRaises(ValueError):
            simulate([job], self.end, self.start)
        with self.assertRaises(ValueError):
            simulate([job], self.start, self.end, min_gap=timedelta(minutes=-1))
        with self.assertRaises(ValueError):
            simulate([job], self.start, self.end, max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
