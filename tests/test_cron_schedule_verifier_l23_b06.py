import unittest
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_b06 import (
    Job,
    MaintenanceWindow,
    find_concurrency_peak,
    simulate_runs,
    verify_schedule,
)


def utc(*args):
    return datetime(*args, tzinfo=UTC)


class TestParser(unittest.TestCase):
    def test_wildcards_cover_full_ranges(self):
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, frozenset(range(60)))
        self.assertEqual(cron.hours, frozenset(range(24)))
        self.assertEqual(cron.days, frozenset(range(1, 32)))
        self.assertEqual(cron.months, frozenset(range(1, 13)))
        self.assertEqual(cron.weekdays, frozenset(range(7)))
        self.assertFalse(cron.dom_restricted)
        self.assertFalse(cron.dow_restricted)

    def test_ranges_steps_and_lists(self):
        cron = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(cron.minutes, {0, 15, 30, 45})
        self.assertEqual(cron.hours, {9, 13, 17})
        self.assertEqual(cron.days, {1, 15, 20, 21, 22})

    def test_single_value_with_step_runs_to_field_maximum(self):
        self.assertEqual(parse_cron("50/5 * * * *").minutes, {50, 55})

    def test_named_months_and_weekdays_are_case_insensitive(self):
        cron = parse_cron("0 0 * jan-Mar,DEC mon-fri")
        self.assertEqual(cron.months, {1, 2, 3, 12})
        self.assertEqual(cron.weekdays, {1, 2, 3, 4, 5})

    def test_weekday_seven_is_sunday(self):
        self.assertEqual(parse_cron("0 0 * * 5-7").weekdays, {5, 6, 0})
        self.assertEqual(parse_cron("0 0 * * 7").weekdays, {0})

    def test_surrounding_whitespace_is_tolerated(self):
        self.assertEqual(parse_cron("  0  12 * * *  ").hours, {12})


class TestParseErrors(unittest.TestCase):
    def assert_rejected(self, expression, field, reason_fragment):
        with self.assertRaises(CronParseError) as caught:
            parse_cron(expression)
        error = caught.exception
        self.assertEqual(error.field, field)
        self.assertIn(reason_fragment, error.reason)
        self.assertEqual(error.to_dict(), {"field": error.field, "value": error.value, "reason": error.reason})
        return error

    def test_wrong_field_count(self):
        self.assert_rejected("* * * *", "expression", "expected 5 fields")
        self.assert_rejected("* * * * * *", "expression", "expected 5 fields")
        self.assert_rejected("", "expression", "expected 5 fields")

    def test_out_of_range_values(self):
        self.assert_rejected("60 * * * *", "minute", "out of range")
        self.assert_rejected("* 24 * * *", "hour", "out of range")
        self.assert_rejected("* * 0 * *", "dom", "out of range")
        self.assert_rejected("* * * 13 *", "month", "out of range")
        self.assert_rejected("* * * * 8", "dow", "out of range")

    def test_inverted_range(self):
        error = self.assert_rejected("* 17-9 * * *", "hour", "range start exceeds")
        self.assertEqual(error.value, "17-9")

    def test_zero_step(self):
        self.assert_rejected("*/0 * * * *", "minute", "step must be positive")

    def test_malformed_fields(self):
        self.assert_rejected("*/x * * * *", "minute", "malformed step")
        self.assert_rejected("1/ * * * *", "minute", "malformed step")
        self.assert_rejected("a * * * *", "minute", "malformed value")
        self.assert_rejected("-5 * * * *", "minute", "malformed value")
        self.assert_rejected("1-2-3 * * * *", "minute", "malformed value")
        self.assert_rejected("1,,2 * * * *", "minute", "empty list item")
        self.assert_rejected("* * * * MONDAY", "dow", "malformed value")
        self.assert_rejected("* * * * JAN", "dow", "malformed value")
        self.assert_rejected("* * * MON *", "month", "malformed value")

    def test_day_that_never_occurs(self):
        self.assert_rejected("0 0 30 2 *", "dom", "never occurs")
        self.assert_rejected("0 0 31 4,6,9,11 *", "dom", "never occurs")

    def test_error_is_a_value_error(self):
        with self.assertRaises(ValueError):
            parse_cron("bogus")


class TestFireTimes(unittest.TestCase):
    def test_next_fire_times_are_strictly_after_start(self):
        times = next_fire_times("*/20 * * * *", utc(2025, 1, 1, 0, 0), 3)
        self.assertEqual(times, [utc(2025, 1, 1, 0, 20), utc(2025, 1, 1, 0, 40), utc(2025, 1, 1, 1, 0)])

    def test_inclusive_iteration_includes_matching_start(self):
        first = next(iter_fire_times("0 * * * *", utc(2025, 1, 1, 5, 0), inclusive=True))
        self.assertEqual(first, utc(2025, 1, 1, 5, 0))

    def test_seconds_are_truncated(self):
        times = next_fire_times("* * * * *", utc(2025, 1, 1, 0, 0, 30), 1)
        self.assertEqual(times, [utc(2025, 1, 1, 0, 1)])

    def test_naive_and_offset_inputs_are_normalised_to_utc(self):
        naive = next_fire_times("0 12 * * *", datetime(2025, 1, 1), 1)
        self.assertEqual(naive, [utc(2025, 1, 1, 12, 0)])
        plus_two = timezone(timedelta(hours=2))
        aware = next_fire_times("0 12 * * *", datetime(2025, 1, 1, 13, 0, tzinfo=plus_two), 1)
        self.assertEqual(aware, [utc(2025, 1, 1, 12, 0)])
        self.assertIs(aware[0].tzinfo, UTC)

    def test_leap_day_schedule_skips_non_leap_years(self):
        times = next_fire_times("0 0 29 2 *", utc(2023, 1, 1), 3)
        self.assertEqual(times, [utc(2024, 2, 29), utc(2028, 2, 29), utc(2032, 2, 29)])

    def test_leap_day_skips_century_non_leap_year(self):
        times = next_fire_times("0 0 29 FEB *", utc(2097, 1, 1), 2)
        self.assertEqual(times, [utc(2104, 2, 29), utc(2108, 2, 29)])

    def test_day_31_skips_short_months(self):
        times = next_fire_times("0 0 31 * *", utc(2025, 1, 31, 12), 3)
        self.assertEqual(times, [utc(2025, 3, 31), utc(2025, 5, 31), utc(2025, 7, 31)])

    def test_rollover_across_year_end(self):
        times = next_fire_times("30 23 31 12 *", utc(2025, 12, 31, 23, 30), 1)
        self.assertEqual(times, [utc(2026, 12, 31, 23, 30)])

    def test_named_weekdays(self):
        # 2025-01-01 is a Wednesday.
        times = next_fire_times("0 9 * * MON,FRI", utc(2025, 1, 1), 4)
        self.assertEqual(times, [utc(2025, 1, 3, 9), utc(2025, 1, 6, 9), utc(2025, 1, 10, 9), utc(2025, 1, 13, 9)])
        self.assertEqual({t.strftime("%a") for t in times}, {"Mon", "Fri"})

    def test_sunday_as_zero_and_seven_agree(self):
        start = utc(2025, 1, 1)
        self.assertEqual(next_fire_times("0 0 * * 0", start, 3), next_fire_times("0 0 * * SUN", start, 3))
        self.assertEqual(next_fire_times("0 0 * * 7", start, 3), next_fire_times("0 0 * * SUN", start, 3))

    def test_dom_and_dow_restricted_use_union(self):
        # Fires on the 13th of each month and on every Friday.
        times = next_fire_times("0 0 13 * FRI", utc(2025, 1, 1), 4)
        self.assertEqual(times, [utc(2025, 1, 3), utc(2025, 1, 10), utc(2025, 1, 13), utc(2025, 1, 17)])

    def test_wildcard_dom_with_dow_restricts_to_weekday(self):
        times = next_fire_times("0 0 * * TUE", utc(2025, 1, 1), 2)
        self.assertEqual(times, [utc(2025, 1, 7), utc(2025, 1, 14)])

    def test_leap_day_or_weekday_union(self):
        # 2024-02-29 is a Thursday; Mondays in Feb 2024 also match.
        times = next_fire_times("0 0 29 2 MON", utc(2024, 2, 20), 3)
        self.assertEqual(times, [utc(2024, 2, 26), utc(2024, 2, 29), utc(2025, 2, 3)])

    def test_iteration_is_deterministic(self):
        start = utc(2025, 6, 1)
        self.assertEqual(next_fire_times("*/7 */5 * * *", start, 50), next_fire_times("*/7 */5 * * *", start, 50))

    def test_zero_and_negative_counts(self):
        self.assertEqual(next_fire_times("* * * * *", utc(2025, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2025, 1, 1), -1)


class TestScheduleVerifier(unittest.TestCase):
    START = utc(2025, 1, 1)
    END = utc(2025, 1, 2)

    def test_simulate_runs_includes_window_start_and_excludes_end(self):
        runs = simulate_runs([Job("hourly", "0 * * * *", 10)], self.START, self.END)
        self.assertEqual(len(runs), 24)
        self.assertEqual(runs[0].start, self.START)
        self.assertEqual(runs[0].end, self.START + timedelta(minutes=10))
        self.assertEqual(runs[-1].start, utc(2025, 1, 1, 23))

    def test_concurrency_peak_detection(self):
        jobs = [
            Job("backup", "0 2 * * *", 90),
            Job("reindex", "30 2 * * *", 60),
            Job("report", "0 3 * * *", 15),
        ]
        report = verify_schedule(jobs, self.START, self.END, max_concurrency=2)
        self.assertEqual(report.peak.level, 3)
        self.assertEqual(report.peak.start, utc(2025, 1, 1, 3, 0))
        self.assertEqual(report.peak.end, utc(2025, 1, 1, 3, 15))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self):
        jobs = [Job("a", "0 1 * * *", 60), Job("b", "0 2 * * *", 60)]
        peak = find_concurrency_peak(simulate_runs(jobs, self.START, self.END))
        self.assertEqual(peak.level, 1)
        self.assertEqual(peak.start, utc(2025, 1, 1, 1))

    def test_empty_schedule_has_zero_peak(self):
        peak = find_concurrency_peak([])
        self.assertEqual((peak.level, peak.start, peak.end, peak.jobs), (0, None, None, ()))

    def test_maintenance_collisions(self):
        jobs = [Job("backup", "0 1 * * *", 90), Job("cleanup", "0 4 * * *", 30), Job("sync", "0 3 * * *", 60)]
        window = MaintenanceWindow("db-patch", utc(2025, 1, 1, 2), utc(2025, 1, 1, 3))
        report = verify_schedule(jobs, self.START, self.END, [window])
        self.assertEqual([(c.job, c.window) for c in report.collisions], [("backup", "db-patch")])
        self.assertEqual(report.collisions[0].run_start, utc(2025, 1, 1, 1))
        self.assertEqual(report.collisions[0].run_end, utc(2025, 1, 1, 2, 30))
        self.assertFalse(report.ok)

    def test_maintenance_window_touching_run_is_not_collision(self):
        jobs = [Job("sync", "0 3 * * *", 60)]
        windows = [
            MaintenanceWindow("before", utc(2025, 1, 1, 2), utc(2025, 1, 1, 3)),
            MaintenanceWindow("after", utc(2025, 1, 1, 4), utc(2025, 1, 1, 5)),
        ]
        report = verify_schedule(jobs, self.START, self.END, windows)
        self.assertEqual(report.collisions, ())
        self.assertTrue(report.ok)

    def test_maintenance_window_on_leap_day(self):
        jobs = [Job("leap", "0 0 29 2 *", 30)]
        window = MaintenanceWindow("leap-freeze", utc(2024, 2, 29), utc(2024, 3, 1))
        report = verify_schedule(jobs, utc(2023, 1, 1), utc(2025, 1, 1), [window])
        self.assertEqual(len(report.runs), 1)
        self.assertEqual(len(report.collisions), 1)

    def test_minimum_gap_violations(self):
        jobs = [Job("poll", "0,20 * * * *", 15, min_gap_minutes=10)]
        report = verify_schedule(jobs, self.START, utc(2025, 1, 1, 2))
        # Runs at :00 and :20 leave a 5 minute gap; :20 to the next :00 leaves 25.
        self.assertEqual(len(report.gap_violations), 2)
        violation = report.gap_violations[0]
        self.assertEqual(violation.job, "poll")
        self.assertEqual(violation.previous_end, utc(2025, 1, 1, 0, 15))
        self.assertEqual(violation.next_start, utc(2025, 1, 1, 0, 20))
        self.assertEqual(violation.gap_minutes, 5)
        self.assertEqual(violation.required_minutes, 10)
        self.assertFalse(report.ok)

    def test_self_overlap_reports_negative_gap(self):
        jobs = [Job("slow", "*/10 * * * *", 15, min_gap_minutes=1)]
        report = verify_schedule(jobs, self.START, utc(2025, 1, 1, 0, 30))
        self.assertEqual([v.gap_minutes for v in report.gap_violations], [-5, -5])

    def test_clean_schedule_is_ok(self):
        jobs = [Job("a", "0 1 * * *", 30, min_gap_minutes=60), Job("b", "0 2 * * *", 30)]
        report = verify_schedule(jobs, self.START, utc(2025, 1, 8), max_concurrency=1)
        self.assertEqual(report.peak.level, 1)
        self.assertEqual(report.gap_violations, ())
        self.assertTrue(report.ok)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(CronParseError):
            Job("bad", "61 * * * *", 5)
        with self.assertRaises(ValueError):
            Job("zero", "* * * * *", 0)
        with self.assertRaises(ValueError):
            Job("gap", "* * * * *", 1, min_gap_minutes=-1)
        with self.assertRaises(ValueError):
            MaintenanceWindow("empty", self.START, self.START)
        with self.assertRaises(ValueError):
            simulate_runs([Job("a", "* * * * *", 1)], self.END, self.START)
        with self.assertRaises(ValueError):
            simulate_runs([Job("a", "* * * * *", 1), Job("a", "0 * * * *", 1)], self.START, self.END)


if __name__ == "__main__":
    unittest.main()
