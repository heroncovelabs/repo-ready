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
    expand_runs,
    simulate,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParser(unittest.TestCase):
    def test_wildcards(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, frozenset(range(60)))
        self.assertEqual(cron.hours, frozenset(range(24)))
        self.assertEqual(cron.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(cron.months, frozenset(range(1, 13)))
        self.assertEqual(cron.days_of_week, frozenset(range(7)))
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_ranges_steps_lists(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(cron.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(cron.hours, frozenset({9, 13, 17}))
        self.assertEqual(cron.days_of_month, frozenset({1, 15, 20, 21, 22}))
        self.assertTrue(cron.dom_restricted)

    def test_value_with_step_runs_to_max(self) -> None:
        self.assertEqual(parse_cron("50/3 * * * *").minutes, frozenset({50, 53, 56, 59}))

    def test_named_months_and_weekdays(self) -> None:
        cron = parse_cron("0 0 * jan,Mar-MAY mon-fri")
        self.assertEqual(cron.months, frozenset({1, 3, 4, 5}))
        self.assertEqual(cron.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertTrue(cron.dow_restricted)

    def test_sunday_as_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))

    def test_extra_whitespace_normalized(self) -> None:
        self.assertEqual(parse_cron("  0   12 * *  SUN ").source, "0 12 * * SUN")


class TestParseErrors(unittest.TestCase):
    def assertParseError(self, expression: str, reason: str, field: str | None) -> CronParseError:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.reason, reason)
        self.assertEqual(ctx.exception.field, field)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_field_count(self) -> None:
        self.assertParseError("* * * *", "field_count", None)
        self.assertParseError("* * * * * *", "field_count", None)
        self.assertParseError("", "field_count", None)

    def test_zero_step(self) -> None:
        error = self.assertParseError("*/0 * * * *", "zero_step", "minute")
        self.assertEqual(error.token, "*/0")
        self.assertEqual(error.to_dict()["reason"], "zero_step")

    def test_inverted_range(self) -> None:
        self.assertParseError("0 0 * * FRI-MON", "invalid_range", "day_of_week")
        self.assertParseError("0 20-10 * * *", "invalid_range", "hour")

    def test_out_of_range(self) -> None:
        self.assertParseError("60 * * * *", "out_of_range", "minute")
        self.assertParseError("0 24 * * *", "out_of_range", "hour")
        self.assertParseError("0 0 0 * *", "out_of_range", "day_of_month")
        self.assertParseError("0 0 32 * *", "out_of_range", "day_of_month")
        self.assertParseError("0 0 * 13 *", "out_of_range", "month")
        self.assertParseError("0 0 * * 8", "out_of_range", "day_of_week")

    def test_malformed(self) -> None:
        self.assertParseError("a * * * *", "malformed_value", "minute")
        self.assertParseError("0 0 * * MONDAY", "malformed_value", "day_of_week")
        self.assertParseError("0 0 * MON *", "malformed_value", "month")
        self.assertParseError("1,,2 * * * *", "empty_item", "minute")
        self.assertParseError("1- * * * *", "malformed_range", "minute")
        self.assertParseError("*/x * * * *", "malformed_step", "minute")
        self.assertParseError("*/ * * * *", "malformed_step", "minute")
        self.assertParseError("-5 * * * *", "malformed_range", "minute")
        self.assertParseError("/5 * * * *", "malformed_value", "minute")

    def test_non_string(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)  # type: ignore[arg-type]


class TestFireTimes(unittest.TestCase):
    def test_next_is_strictly_after(self) -> None:
        times = next_fire_times("*/15 * * * *", utc(2024, 1, 1, 0, 0), 3)
        self.assertEqual(times, [utc(2024, 1, 1, 0, 15), utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 0, 45)])

    def test_inclusive(self) -> None:
        times = next_fire_times("*/15 * * * *", utc(2024, 1, 1, 0, 0), 1, inclusive=True)
        self.assertEqual(times, [utc(2024, 1, 1, 0, 0)])

    def test_seconds_truncated(self) -> None:
        start = utc(2024, 1, 1, 0, 0, 30)
        self.assertEqual(next_fire_times("* * * * *", start, 1), [utc(2024, 1, 1, 0, 1)])
        self.assertEqual(next_fire_times("* * * * *", start, 1, inclusive=True), [utc(2024, 1, 1, 0, 1)])

    def test_rollover_year(self) -> None:
        self.assertEqual(next_fire_times("59 23 31 12 *", utc(2023, 12, 31, 23, 59), 1), [utc(2024, 12, 31, 23, 59)])

    def test_month_lengths(self) -> None:
        times = next_fire_times("0 0 31 * *", utc(2023, 1, 1), 4)
        self.assertEqual(times, [utc(2023, 1, 31), utc(2023, 3, 31), utc(2023, 5, 31), utc(2023, 7, 31)])

    def test_leap_day(self) -> None:
        times = next_fire_times("0 12 29 FEB *", utc(2023, 1, 1), 3)
        self.assertEqual(times, [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)])

    def test_leap_century_rules(self) -> None:
        times = next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 2)
        self.assertEqual(times, [utc(2104, 2, 29), utc(2108, 2, 29)])

    def test_named_weekdays(self) -> None:
        times = next_fire_times("30 9 * * MON,wed", utc(2024, 5, 1, 10), 3)  # 2024-05-01 is a Wednesday
        self.assertEqual(times, [utc(2024, 5, 6, 9, 30), utc(2024, 5, 8, 9, 30), utc(2024, 5, 13, 9, 30)])
        for moment in times:
            self.assertIn(moment.weekday(), (0, 2))

    def test_dom_dow_union(self) -> None:
        # Restricted dom and dow: fire on the 13th OR on Fridays.
        times = next_fire_times("0 0 13 * FRI", utc(2024, 9, 1), 4)
        self.assertEqual(times, [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)])
        times = next_fire_times("0 0 13 * FRI", utc(2024, 10, 5), 2)
        self.assertEqual(times, [utc(2024, 10, 11), utc(2024, 10, 13)])

    def test_star_dow_means_intersection(self) -> None:
        self.assertEqual(next_fire_times("0 0 13 * *", utc(2024, 9, 1), 1), [utc(2024, 9, 13)])
        # */2 starts with "*" so dom is unrestricted: odd days that are also Fridays.
        self.assertEqual(next_fire_times("0 0 */2 * FRI", utc(2024, 9, 1), 1), [utc(2024, 9, 13)])

    def test_leap_day_dow_union(self) -> None:
        times = next_fire_times("0 0 29 2 SUN", utc(2024, 2, 20), 3)
        self.assertEqual(times, [utc(2024, 2, 25), utc(2024, 2, 29), utc(2025, 2, 2)])

    def test_impossible_schedule_terminates(self) -> None:
        self.assertEqual(next_fire_times("0 0 30 2 *", utc(2024, 1, 1), 1), [])

    def test_naive_and_offset_inputs(self) -> None:
        naive = next_fire_times("0 * * * *", datetime(2024, 1, 1, 0, 0), 1)
        offset = next_fire_times(
            "0 * * * *", datetime(2024, 1, 1, 2, 0, tzinfo=timezone(timedelta(hours=2))), 1
        )
        self.assertEqual(naive, [utc(2024, 1, 1, 1)])
        self.assertEqual(offset, [utc(2024, 1, 1, 1)])
        self.assertEqual(naive[0].tzinfo, UTC)

    def test_deterministic_and_iterator_matches(self) -> None:
        start = utc(2024, 2, 27)
        first = next_fire_times("*/7 */5 * * *", start, 50)
        self.assertEqual(first, next_fire_times("*/7 */5 * * *", start, 50))
        self.assertEqual(first, sorted(set(first)))
        iterator = iter_fire_times(parse_cron("*/7 */5 * * *"), start)
        self.assertEqual([next(iterator) for _ in range(50)], first)
        cron = parse_cron("*/7 */5 * * *")
        self.assertTrue(all(cron.matches(m) for m in first))

    def test_invalid_count(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])


class TestSimulator(unittest.TestCase):
    def test_expand_runs_half_open(self) -> None:
        runs = expand_runs([Job.create("a", "0 * * * *", 10)], utc(2024, 1, 1, 0), utc(2024, 1, 1, 3))
        self.assertEqual([r.start for r in runs], [utc(2024, 1, 1, h) for h in range(3)])
        self.assertEqual(runs[0].end, utc(2024, 1, 1, 0, 10))

    def test_concurrency_peak(self) -> None:
        jobs = [
            Job.create("backup", "0 2 * * *", 60),
            Job.create("reindex", "30 2 * * *", 45),
            Job.create("report", "45 2 * * *", 10),
            Job.create("cleanup", "0 4 * * *", 5),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak.level, 3)
        self.assertEqual(report.peak.at, utc(2024, 1, 1, 2, 45))
        self.assertEqual(report.peak.until, utc(2024, 1, 1, 2, 55))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))
        self.assertTrue(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [Job.create("a", "0 * * * *", 30), Job.create("b", "30 * * * *", 30)]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 6))
        self.assertEqual(report.peak.level, 1)

    def test_max_concurrency_violations(self) -> None:
        jobs = [Job.create("a", "0 */6 * * *", 30), Job.create("b", "10 */6 * * *", 30)]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=1)
        self.assertEqual(len(report.over_limit), 4)
        self.assertEqual(report.over_limit[0].at, utc(2024, 1, 1, 0, 10))
        self.assertEqual(report.over_limit[0].until, utc(2024, 1, 1, 0, 30))
        self.assertFalse(report.ok)
        self.assertEqual(simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=2).over_limit, ())

    def test_maintenance_collisions(self) -> None:
        jobs = [Job.create("etl", "50 1 * * *", 20), Job.create("ping", "*/30 * * * *", 1)]
        window = MaintenanceWindow.create("db-upgrade", utc(2024, 3, 1, 2), utc(2024, 3, 1, 3))
        report = simulate(jobs, utc(2024, 3, 1), utc(2024, 3, 2), windows=[window])
        found = [(c.job, c.run_start, c.overlap_minutes) for c in report.collisions]
        self.assertEqual(
            found,
            [
                ("etl", utc(2024, 3, 1, 1, 50), 10),
                ("ping", utc(2024, 3, 1, 2, 0), 1),
                ("ping", utc(2024, 3, 1, 2, 30), 1),
            ],
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.to_dict()["collisions"][0]["window"], "db-upgrade")

    def test_run_ending_at_window_start_is_not_collision(self) -> None:
        window = MaintenanceWindow.create("w", utc(2024, 3, 1, 2), utc(2024, 3, 1, 3))
        report = simulate([Job.create("a", "30 1 * * *", 30)], utc(2024, 3, 1), utc(2024, 3, 2), windows=[window])
        self.assertEqual(report.collisions, ())

    def test_leap_day_collision(self) -> None:
        window = MaintenanceWindow.create("leap", utc(2024, 2, 29), utc(2024, 3, 1))
        job = Job.create("monthly", "0 3 29 * *", 15)
        report = simulate([job], utc(2024, 1, 1), utc(2024, 4, 1), windows=[window])
        self.assertEqual([r.start for r in report.runs], [utc(2024, 1, 29, 3), utc(2024, 2, 29, 3), utc(2024, 3, 29, 3)])
        self.assertEqual([c.run_start for c in report.collisions], [utc(2024, 2, 29, 3)])

    def test_min_gap_violations(self) -> None:
        job = Job.create("sync", "0,20 * * * *", 15)
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 2), min_gap_minutes=10)
        gaps = [(v.next_start, v.gap_minutes) for v in report.gap_violations]
        self.assertEqual(gaps, [(utc(2024, 1, 1, 0, 20), 5), (utc(2024, 1, 1, 1, 20), 5)])
        self.assertFalse(report.ok)
        relaxed = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 2), min_gap_minutes=5)
        self.assertEqual(relaxed.gap_violations, ())

    def test_per_job_gap_overrides_default(self) -> None:
        job = Job.create("sync", "0,20 * * * *", 15, min_gap_minutes=0)
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 2), min_gap_minutes=30)
        self.assertEqual(report.gap_violations, ())

    def test_self_overlap_is_gap_violation(self) -> None:
        report = simulate([Job.create("slow", "*/10 * * * *", 15)], utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap_minutes for v in report.gap_violations], [-5, -5])
        self.assertEqual(report.peak.level, 2)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            Job.create("a", "* * * * *", 0)
        with self.assertRaises(CronParseError):
            Job.create("a", "* * * *", 5)
        with self.assertRaises(ValueError):
            MaintenanceWindow.create("w", utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            simulate([], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            simulate([Job.create("a", "* * * * *", 1), Job.create("a", "* * * * *", 1)], utc(2024, 1, 1), utc(2024, 1, 2))

    def test_empty_simulation(self) -> None:
        report = simulate([], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak.level, 0)
        self.assertTrue(report.ok)
        self.assertEqual(report.to_dict()["run_count"], 0)


if __name__ == "__main__":
    unittest.main()
