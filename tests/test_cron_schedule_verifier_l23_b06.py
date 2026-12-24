import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    ConcurrencyPeak,
    Job,
    MaintenanceWindow,
    simulate_schedule,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParser(unittest.TestCase):
    def test_wildcards_ranges_steps_and_lists(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15 * *")
        self.assertEqual(cron.minutes, {0, 15, 30, 45})
        self.assertEqual(cron.hours, {9, 13, 17})
        self.assertEqual(cron.days_of_month, {1, 15})
        self.assertEqual(cron.months, set(range(1, 13)))
        self.assertEqual(cron.days_of_week, set(range(7)))
        self.assertTrue(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_start_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, {50, 55})

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan,Mar-MAY mon-fri")
        self.assertEqual(cron.months, {1, 3, 4, 5})
        self.assertEqual(cron.days_of_week, {1, 2, 3, 4, 5})

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, {5, 6, 0})
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, {0})


class TestParseErrors(unittest.TestCase):
    def assert_error(self, expression: str, field: str) -> CronParseError:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertTrue(ctx.exception.reason)
        return ctx.exception

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", "expression")
        self.assert_error("* * * * * *", "expression")
        self.assert_error("", "expression")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute")
        self.assert_error("* 24 * * *", "hour")
        self.assert_error("* * 0 * *", "day_of_month")
        self.assert_error("* * * 13 *", "month")
        self.assert_error("* * * * 8", "day_of_week")

    def test_reversed_range(self) -> None:
        error = self.assert_error("* 10-5 * * *", "hour")
        self.assertIn("exceeds", error.reason)

    def test_zero_step(self) -> None:
        error = self.assert_error("*/0 * * * *", "minute")
        self.assertIn("positive", error.reason)

    def test_malformed_items(self) -> None:
        self.assert_error("1,,2 * * * *", "minute")
        self.assert_error("*/x * * * *", "minute")
        self.assert_error("*/ * * * *", "minute")
        self.assert_error("-5 * * * *", "minute")
        self.assert_error("1-2-3 * * * *", "minute")
        self.assert_error("* * * FOO *", "month")
        self.assert_error("* * * * MONDAY", "day_of_week")
        self.assert_error("* * * MON *", "month")
        self.assert_error("² * * * *", "minute")
        self.assert_error("*/² * * * *", "minute")

    def test_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("a b c d e")


class TestFireTimes(unittest.TestCase):
    def test_every_minute_is_strictly_after_start(self) -> None:
        times = next_fire_times("* * * * *", utc(2024, 1, 1, 0, 0, 30), 2)
        self.assertEqual(times, [utc(2024, 1, 1, 0, 1), utc(2024, 1, 1, 0, 2)])

    def test_leap_day_schedule_skips_non_leap_years(self) -> None:
        times = next_fire_times("0 12 29 2 *", utc(2023, 1, 1), 3)
        self.assertEqual(times, [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)])

    def test_leap_day_skips_century_non_leap_year(self) -> None:
        times = next_fire_times("0 0 29 FEB *", utc(2096, 3, 1), 1)
        self.assertEqual(times, [utc(2104, 2, 29)])

    def test_day_31_skips_short_months(self) -> None:
        times = next_fire_times("0 0 31 * *", utc(2024, 1, 31), 3)
        self.assertEqual(times, [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31)])

    def test_named_weekdays(self) -> None:
        # 2024-01-01 is a Monday.
        times = next_fire_times("30 8 * * MON,WED,FRI", utc(2024, 1, 1), 4)
        self.assertEqual(
            times,
            [utc(2024, 1, 1, 8, 30), utc(2024, 1, 3, 8, 30), utc(2024, 1, 5, 8, 30), utc(2024, 1, 8, 8, 30)],
        )

    def test_dom_and_dow_union_when_both_restricted(self) -> None:
        # 13th of the month OR any Friday.
        times = next_fire_times("0 0 13 * FRI", utc(2024, 9, 1), 4)
        self.assertEqual(
            times, [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)]
        )

    def test_dom_and_dow_intersection_when_dow_is_star(self) -> None:
        times = next_fire_times("0 0 */10 * *", utc(2024, 9, 1), 3)
        self.assertEqual(times, [utc(2024, 9, 11), utc(2024, 9, 21), utc(2024, 10, 1)])

    def test_starred_dom_step_uses_intersection(self) -> None:
        # dom starts with "*" so only Mondays that are odd days match.
        times = next_fire_times("0 0 */2 * MON", utc(2024, 1, 1), 3)
        self.assertEqual(times, [utc(2024, 1, 15), utc(2024, 1, 29), utc(2024, 2, 5)])

    def test_year_rollover(self) -> None:
        times = next_fire_times("59 23 31 DEC *", utc(2024, 12, 31, 23, 59), 1)
        self.assertEqual(times, [utc(2025, 12, 31, 23, 59)])

    def test_timezone_aware_input_is_converted_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        times = next_fire_times("0 * * * *", datetime(2024, 1, 1, 2, 30, tzinfo=plus_two), 1)
        self.assertEqual(times, [utc(2024, 1, 1, 1)])
        self.assertEqual(times[0].tzinfo, timezone.utc)

    def test_naive_input_is_treated_as_utc(self) -> None:
        self.assertEqual(next_fire_times("0 0 * * *", datetime(2024, 1, 1), 1), [utc(2024, 1, 2)])

    def test_impossible_schedule_yields_nothing(self) -> None:
        self.assertEqual(list(iter_fire_times("0 0 30 2 *", utc(2024, 1, 1))), [])

    def test_deterministic_and_count_validation(self) -> None:
        start = utc(2024, 6, 1)
        self.assertEqual(
            next_fire_times("*/7 */5 * * *", start, 20), next_fire_times("*/7 */5 * * *", start, 20)
        )
        self.assertEqual(next_fire_times("* * * * *", start, 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", start, -1)

    def test_matches(self) -> None:
        cron = parse_cron("0 0 29 2 *")
        self.assertTrue(cron.matches(utc(2024, 2, 29)))
        self.assertFalse(cron.matches(utc(2024, 2, 28)))


class TestSimulator(unittest.TestCase):
    START = utc(2024, 1, 1)
    END = utc(2024, 1, 2)

    def test_runs_are_ordered_and_bounded(self) -> None:
        report = simulate_schedule(
            [Job("b", "0 */6 * * *", timedelta(minutes=5)), Job("a", "0 0 * * *", timedelta(minutes=5))],
            self.START,
            self.END,
        )
        self.assertEqual(
            [(run.job, run.start.hour) for run in report.runs],
            [("a", 0), ("b", 0), ("b", 6), ("b", 12), ("b", 18)],
        )
        self.assertTrue(report.ok)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job("backup", "0 2 * * *", timedelta(hours=2)),
            Job("reindex", "30 2 * * *", timedelta(hours=1)),
            Job("report", "0 3 * * *", timedelta(minutes=10)),
            Job("cleanup", "0 4 * * *", timedelta(minutes=10)),
        ]
        report = simulate_schedule(jobs, self.START, self.END, max_concurrency=2)
        self.assertEqual(
            report.peak, ConcurrencyPeak(3, utc(2024, 1, 1, 3), ("backup", "reindex", "report"))
        )
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        report = simulate_schedule(
            [Job("first", "0 1 * * *", timedelta(hours=1)), Job("second", "0 2 * * *", timedelta(hours=1))],
            self.START,
            self.END,
            max_concurrency=1,
        )
        self.assertEqual(report.peak.count, 1)
        self.assertTrue(report.ok)

    def test_self_overlap_counts_toward_peak(self) -> None:
        report = simulate_schedule(
            [Job("slow", "*/10 0 * * *", timedelta(minutes=25))], self.START, utc(2024, 1, 1, 1)
        )
        self.assertEqual(report.peak, ConcurrencyPeak(3, utc(2024, 1, 1, 0, 20), ("slow",)))

    def test_empty_schedule_has_zero_peak(self) -> None:
        report = simulate_schedule([], self.START, self.END)
        self.assertEqual(report.peak, ConcurrencyPeak(0, None, ()))
        self.assertTrue(report.ok)

    def test_maintenance_collisions(self) -> None:
        window = MaintenanceWindow("patching", utc(2024, 1, 1, 3), utc(2024, 1, 1, 4))
        jobs = [
            Job("overlaps_start", "30 2 * * *", timedelta(hours=1)),
            Job("inside", "15 3 * * *", timedelta(minutes=5)),
            Job("ends_at_window", "0 2 * * *", timedelta(hours=1)),
            Job("starts_at_end", "0 4 * * *", timedelta(minutes=5)),
        ]
        report = simulate_schedule(jobs, self.START, self.END, maintenance_windows=[window])
        self.assertEqual(
            [(c.run.job, c.window) for c in report.collisions],
            [("overlaps_start", "patching"), ("inside", "patching")],
        )
        self.assertFalse(report.ok)

    def test_min_gap_violations(self) -> None:
        jobs = [
            Job("tight", "0,20 0 * * *", timedelta(minutes=15)),
            Job("loose", "0 */12 * * *", timedelta(minutes=15)),
        ]
        report = simulate_schedule(jobs, self.START, self.END, min_gap=timedelta(minutes=10))
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "tight")
        self.assertEqual(violation.previous_end, utc(2024, 1, 1, 0, 15))
        self.assertEqual(violation.next_start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(violation.gap, timedelta(minutes=5))
        self.assertFalse(report.ok)

    def test_overlapping_runs_report_negative_gap(self) -> None:
        report = simulate_schedule(
            [Job("slow", "0,10 0 * * *", timedelta(minutes=15))],
            self.START,
            self.END,
            min_gap=timedelta(0),
        )
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)])

    def test_start_is_inclusive_and_end_exclusive(self) -> None:
        report = simulate_schedule(
            [Job("hourly", "0 * * * *", timedelta(minutes=1))], self.START, utc(2024, 1, 1, 3)
        )
        self.assertEqual([run.start.hour for run in report.runs], [0, 1, 2])

    def test_invalid_inputs(self) -> None:
        job = Job("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate_schedule([job], self.END, self.START)
        with self.assertRaises(ValueError):
            simulate_schedule([job, job], self.START, self.END)
        with self.assertRaises(ValueError):
            simulate_schedule([Job("z", "* * * * *", timedelta(0))], self.START, self.END)
        with self.assertRaises(ValueError):
            simulate_schedule(
                [job],
                self.START,
                self.END,
                maintenance_windows=[MaintenanceWindow("w", self.END, self.START)],
            )
        with self.assertRaises(CronParseError):
            simulate_schedule([Job("bad", "* * * *", timedelta(minutes=1))], self.START, self.END)


if __name__ == "__main__":
    unittest.main()
