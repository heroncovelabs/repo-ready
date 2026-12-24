import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_c06 import (
    ConcurrencyPeak,
    Job,
    MaintenanceWindow,
    simulate,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_cover_full_ranges(self) -> None:
        expr = parse_cron("* * * * *")
        self.assertEqual(expr.minutes, frozenset(range(60)))
        self.assertEqual(expr.hours, frozenset(range(24)))
        self.assertEqual(expr.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(expr.months, frozenset(range(1, 13)))
        self.assertEqual(expr.days_of_week, frozenset(range(7)))
        self.assertFalse(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(expr.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(expr.hours, frozenset({9, 13, 17}))
        self.assertEqual(expr.days_of_month, frozenset({1, 15, 20, 21, 22}))
        self.assertTrue(expr.dom_restricted)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, frozenset({50, 55}))

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * jan-Mar,DEC mon-FRI")
        self.assertEqual(expr.months, frozenset({1, 2, 3, 12}))
        self.assertEqual(expr.days_of_week, frozenset({1, 2, 3, 4, 5}))

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({0, 5, 6}))


class TestInvalidSyntax(unittest.TestCase):
    def assert_error(self, expression: str, field: str, reason: str) -> CronParseError:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertEqual(ctx.exception.reason, reason)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", "expression", "field_count")
        self.assert_error("* * * * * *", "expression", "field_count")
        self.assert_error("", "expression", "field_count")

    def test_zero_step(self) -> None:
        error = self.assert_error("*/0 * * * *", "minute", "zero_step")
        self.assertEqual(error.value, "*/0")
        self.assert_error("* 1-5/0 * * *", "hour", "zero_step")

    def test_invalid_step(self) -> None:
        self.assert_error("*/x * * * *", "minute", "invalid_step")
        self.assert_error("*/ * * * *", "minute", "invalid_step")
        self.assert_error("*/-1 * * * *", "minute", "invalid_step")

    def test_reversed_range(self) -> None:
        self.assert_error("* 17-9 * * *", "hour", "invalid_range")
        self.assert_error("* * * * FRI-MON", "dow", "invalid_range")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "out_of_range")
        self.assert_error("* 24 * * *", "hour", "out_of_range")
        self.assert_error("* * 0 * *", "dom", "out_of_range")
        self.assert_error("* * * 13 *", "month", "out_of_range")
        self.assert_error("* * * * 8", "dow", "out_of_range")

    def test_malformed_items(self) -> None:
        self.assert_error("1,,2 * * * *", "minute", "empty_item")
        self.assert_error("1, * * * *", "minute", "empty_item")
        self.assert_error("abc * * * *", "minute", "invalid_value")
        self.assert_error("-5 * * * *", "minute", "invalid_value")
        self.assert_error("1-2-3 * * * *", "minute", "invalid_value")
        self.assert_error("* * * JANUARY *", "month", "invalid_value")
        self.assert_error("* * * * MON-", "dow", "invalid_value")
        self.assert_error("* * * MON *", "month", "invalid_value")

    def test_never_firing_day_of_month(self) -> None:
        self.assert_error("0 0 30 2 *", "dom", "never_fires")
        self.assert_error("0 0 31 APR,JUN,SEP,NOV *", "dom", "never_fires")


class TestNextFireTimes(unittest.TestCase):
    def test_strictly_after_start_and_truncates_seconds(self) -> None:
        start = utc(2024, 1, 1, 0, 0, 30)
        self.assertEqual(
            next_fire_times("*/30 * * * *", start, 3),
            [utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 1, 0), utc(2024, 1, 1, 1, 30)],
        )
        self.assertEqual(next_fire_times("0 0 * * *", utc(2024, 1, 1), 1), [utc(2024, 1, 2)])

    def test_leap_day_schedule(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 29 FEB *", utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 1), [utc(2104, 2, 29)]
        )

    def test_month_lengths_for_day_31(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2024, 1, 31), 4),
            [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31), utc(2024, 8, 31)],
        )

    def test_end_of_february_in_leap_and_common_years(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 28,29 2 *", utc(2023, 1, 1), 3),
            [utc(2023, 2, 28), utc(2024, 2, 28), utc(2024, 2, 29)],
        )

    def test_named_weekdays(self) -> None:
        # 2024-01-01 is a Monday.
        times = next_fire_times("30 8 * * MON,WED,FRI", utc(2024, 1, 1), 4)
        self.assertEqual(
            times,
            [utc(2024, 1, 1, 8, 30), utc(2024, 1, 3, 8, 30),
             utc(2024, 1, 5, 8, 30), utc(2024, 1, 8, 8, 30)],
        )
        self.assertEqual(
            next_fire_times("0 0 * * SUN", utc(2024, 1, 1), 1),
            next_fire_times("0 0 * * 7", utc(2024, 1, 1), 1),
        )

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # The 13th, or any Friday; 2024-09-06 and 2024-09-13 are Fridays.
        self.assertEqual(
            next_fire_times("0 0 13 * FRI", utc(2024, 9, 1), 4),
            [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)],
        )

    def test_dom_and_dow_intersection_when_one_is_wildcard(self) -> None:
        # A dom starting with "*" counts as unrestricted, so both fields must match.
        self.assertEqual(
            next_fire_times("0 0 */10 * MON", utc(2024, 1, 1), 2),
            [utc(2024, 3, 11), utc(2024, 4, 1)],
        )
        self.assertEqual(
            next_fire_times("0 0 * * MON", utc(2024, 1, 1), 2),
            [utc(2024, 1, 8), utc(2024, 1, 15)],
        )
        self.assertEqual(
            next_fire_times("0 0 13 * *", utc(2024, 1, 1), 2),
            [utc(2024, 1, 13), utc(2024, 2, 13)],
        )

    def test_skips_unselected_months_and_crosses_year(self) -> None:
        self.assertEqual(
            next_fire_times("15 6 1 JAN,JUL *", utc(2024, 7, 1, 6, 15), 2),
            [utc(2025, 1, 1, 6, 15), utc(2025, 7, 1, 6, 15)],
        )

    def test_naive_and_offset_datetimes_are_normalised_to_utc(self) -> None:
        offset = timezone(timedelta(hours=5))
        aware = datetime(2024, 1, 1, 5, 0, tzinfo=offset)
        naive = datetime(2024, 1, 1, 0, 0)
        expected = [utc(2024, 1, 1, 1, 0)]
        self.assertEqual(next_fire_times("0 * * * *", aware, 1), expected)
        self.assertEqual(next_fire_times("0 * * * *", naive, 1), expected)

    def test_deterministic_and_zero_count(self) -> None:
        start = utc(2024, 1, 1)
        self.assertEqual(
            next_fire_times("*/7 */5 * * *", start, 50),
            next_fire_times("*/7 */5 * * *", start, 50),
        )
        self.assertEqual(next_fire_times("* * * * *", start, 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", start, -1)


class TestSimulate(unittest.TestCase):
    START = utc(2024, 1, 1)
    END = utc(2024, 1, 2)

    def test_expands_runs_within_horizon(self) -> None:
        job = Job("hourly", "0 */6 * * *", timedelta(minutes=10))
        report = simulate([job], self.START, self.END)
        self.assertEqual(
            [run.start for run in report.runs],
            [utc(2024, 1, 1, h) for h in (0, 6, 12, 18)],
        )
        self.assertEqual(report.runs[0].end, utc(2024, 1, 1, 0, 10))
        self.assertTrue(report.ok)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 2 * * *", timedelta(minutes=60)),
            Job("reindex", "30 2 * * *", timedelta(minutes=45)),
            Job("report", "45 2 * * *", timedelta(minutes=10)),
            Job("cleanup", "0 5 * * *", timedelta(minutes=5)),
        ]
        report = simulate(jobs, self.START, self.END, max_concurrency=2)
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(
            report.peaks,
            (ConcurrencyPeak(utc(2024, 1, 1, 2, 45), utc(2024, 1, 1, 2, 55),
                             ("backup", "reindex", "report")),),
        )
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job("a", "0 1 * * *", timedelta(minutes=30)),
            Job("b", "30 1 * * *", timedelta(minutes=30)),
        ]
        report = simulate(jobs, self.START, self.END, max_concurrency=1)
        self.assertEqual(report.peak_concurrency, 1)
        self.assertEqual(
            report.peaks,
            (ConcurrencyPeak(utc(2024, 1, 1, 1), utc(2024, 1, 1, 1, 30), ("a",)),
             ConcurrencyPeak(utc(2024, 1, 1, 1, 30), utc(2024, 1, 1, 2), ("b",))),
        )
        self.assertTrue(report.ok)

    def test_multiple_peak_intervals_are_all_reported(self) -> None:
        jobs = [
            Job("a", "0 1,3 * * *", timedelta(minutes=20)),
            Job("b", "10 1,3 * * *", timedelta(minutes=20)),
        ]
        report = simulate(jobs, self.START, self.END)
        self.assertEqual(report.peak_concurrency, 2)
        self.assertEqual(
            [(p.start, p.end) for p in report.peaks],
            [(utc(2024, 1, 1, 1, 10), utc(2024, 1, 1, 1, 20)),
             (utc(2024, 1, 1, 3, 10), utc(2024, 1, 1, 3, 20))],
        )

    def test_no_runs_means_zero_peak(self) -> None:
        job = Job("leap", "0 0 29 2 *", timedelta(minutes=1))
        report = simulate([job], self.START, self.END)
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak_concurrency, 0)
        self.assertEqual(report.peaks, ())

    def test_maintenance_window_collisions(self) -> None:
        jobs = [
            Job("etl", "50 2 * * *", timedelta(minutes=20)),
            Job("sync", "0 4 * * *", timedelta(minutes=5)),
            Job("ping", "0 3 * * *", timedelta(minutes=1)),
            Job("late", "0 5 * * *", timedelta(minutes=5)),
        ]
        window = MaintenanceWindow("db-upgrade", utc(2024, 1, 1, 3), utc(2024, 1, 1, 5))
        report = simulate(jobs, self.START, self.END, windows=[window])
        self.assertEqual(
            [(c.run.job, c.run.start, c.window) for c in report.collisions],
            [("etl", utc(2024, 1, 1, 2, 50), "db-upgrade"),
             ("ping", utc(2024, 1, 1, 3), "db-upgrade"),
             ("sync", utc(2024, 1, 1, 4), "db-upgrade")],
        )
        self.assertFalse(report.ok)

    def test_run_ending_at_window_start_does_not_collide(self) -> None:
        job = Job("etl", "0 2 * * *", timedelta(minutes=60))
        window = MaintenanceWindow("patch", utc(2024, 1, 1, 3), utc(2024, 1, 1, 4))
        report = simulate([job], self.START, self.END, windows=[window])
        self.assertEqual(report.collisions, ())

    def test_minimum_gap_violations(self) -> None:
        job = Job("poller", "0,20 * * * *", timedelta(minutes=15), min_gap=timedelta(minutes=10))
        report = simulate([job], self.START, utc(2024, 1, 1, 2))
        # Each run ends at :15 or :35, so the :20 run follows after only 5 minutes.
        self.assertEqual(len(report.gap_violations), 2)
        first = report.gap_violations[0]
        self.assertEqual(first.previous.start, utc(2024, 1, 1, 0, 0))
        self.assertEqual(first.following.start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(first.gap, timedelta(minutes=5))
        self.assertEqual(first.required, timedelta(minutes=10))
        self.assertFalse(report.ok)

    def test_self_overlap_is_a_gap_violation_even_without_min_gap(self) -> None:
        job = Job("slow", "*/10 0 * * *", timedelta(minutes=15))
        report = simulate([job], self.START, utc(2024, 1, 1, 1))
        self.assertEqual(len(report.gap_violations), 5)
        self.assertEqual(report.gap_violations[0].gap, timedelta(minutes=-5))
        self.assertEqual(report.peak_concurrency, 2)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(CronParseError):
            Job("bad", "*/0 * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            Job("bad", "* * * * *", timedelta(0))
        with self.assertRaises(ValueError):
            Job("bad", "* * * * *", timedelta(minutes=1), min_gap=timedelta(minutes=-1))
        with self.assertRaises(ValueError):
            MaintenanceWindow("w", utc(2024, 1, 1, 2), utc(2024, 1, 1, 1))
        job = Job("a", "0 * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate([job], self.END, self.START)
        with self.assertRaises(ValueError):
            simulate([job, job], self.START, self.END)


if __name__ == "__main__":
    unittest.main()
