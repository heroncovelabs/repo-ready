import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_a06 import CronParseError, parse_cron
from repo_ready.schedule_verifier_l23_a06 import (
    MaintenanceWindow,
    ScheduledJob,
    ScheduleError,
    simulate,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParseCron(unittest.TestCase):
    def test_star_covers_whole_field(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.minutes, frozenset(range(60)))
        self.assertEqual(cron.hours, frozenset(range(24)))
        self.assertEqual(cron.days_of_month, frozenset(range(1, 32)))
        self.assertEqual(cron.months, frozenset(range(1, 13)))
        self.assertEqual(cron.days_of_week, frozenset(range(7)))
        self.assertFalse(cron.day_of_month_restricted)
        self.assertFalse(cron.day_of_week_restricted)

    def test_ranges_steps_and_lists(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15,20-22 * *")
        self.assertEqual(cron.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(cron.hours, frozenset({9, 13, 17}))
        self.assertEqual(cron.days_of_month, frozenset({1, 15, 20, 21, 22}))
        self.assertTrue(cron.day_of_month_restricted)

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan-Mar,DEC mon-fri")
        self.assertEqual(cron.months, frozenset({1, 2, 3, 12}))
        self.assertEqual(cron.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertTrue(cron.day_of_week_restricted)

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, frozenset({5, 6, 0}))

    def test_star_step_counts_as_unrestricted_day(self) -> None:
        cron = parse_cron("0 0 */2 * MON")
        self.assertFalse(cron.day_of_month_restricted)
        self.assertTrue(cron.day_of_week_restricted)


class TestParseErrors(unittest.TestCase):
    def assert_parse_error(self, expression: str, code: str, field: str | None = None) -> CronParseError:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.code, code)
        self.assertEqual(ctx.exception.field, field)
        self.assertEqual(ctx.exception.expression, expression)
        return ctx.exception

    def test_wrong_field_count(self) -> None:
        self.assert_parse_error("* * * *", "field_count")
        self.assert_parse_error("* * * * * *", "field_count")
        self.assert_parse_error("", "field_count")

    def test_reversed_range(self) -> None:
        error = self.assert_parse_error("30-10 * * * *", "invalid_range", "minute")
        self.assertEqual(error.token, "30-10")

    def test_named_reversed_range(self) -> None:
        self.assert_parse_error("0 0 * * FRI-MON", "invalid_range", "day_of_week")

    def test_zero_step(self) -> None:
        error = self.assert_parse_error("*/0 * * * *", "zero_step", "minute")
        self.assertEqual(error.token, "*/0")
        self.assert_parse_error("0 1-5/0 * * *", "zero_step", "hour")

    def test_out_of_range_values(self) -> None:
        self.assert_parse_error("60 * * * *", "out_of_range", "minute")
        self.assert_parse_error("0 24 * * *", "out_of_range", "hour")
        self.assert_parse_error("0 0 0 * *", "out_of_range", "day_of_month")
        self.assert_parse_error("0 0 * 13 *", "out_of_range", "month")
        self.assert_parse_error("0 0 * * 8", "out_of_range", "day_of_week")

    def test_malformed_tokens(self) -> None:
        self.assert_parse_error("1,,2 * * * *", "malformed", "minute")
        self.assert_parse_error("a * * * *", "malformed", "minute")
        self.assert_parse_error("1-2-3 * * * *", "malformed", "minute")
        self.assert_parse_error("-1 * * * *", "malformed", "minute")
        self.assert_parse_error("5/10 * * * *", "malformed", "minute")
        self.assert_parse_error("*/x * * * *", "malformed", "minute")
        self.assert_parse_error("0 0 * MON *", "malformed", "month")
        self.assert_parse_error("0 0 * * JAN", "malformed", "day_of_week")

    def test_impossible_date(self) -> None:
        self.assert_parse_error("0 0 30 2 *", "impossible_date", "day_of_month")
        self.assert_parse_error("0 0 31 APR,JUN,SEP,NOV *", "impossible_date", "day_of_month")

    def test_message_names_field_and_token(self) -> None:
        error = self.assert_parse_error("0 25 * * *", "out_of_range", "hour")
        self.assertIn("hour field", str(error))
        self.assertIn("'25'", str(error))


class TestFireTimes(unittest.TestCase):
    def test_next_fire_times_are_strictly_after_start(self) -> None:
        cron = parse_cron("*/20 * * * *")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 1, 1, 10, 20), 3),
            [utc(2024, 1, 1, 10, 40), utc(2024, 1, 1, 11, 0), utc(2024, 1, 1, 11, 20)],
        )

    def test_inclusive_start_and_seconds_rounding(self) -> None:
        cron = parse_cron("*/20 * * * *")
        start = utc(2024, 1, 1, 10, 20)
        self.assertEqual(cron.next_fire_times(start, 1, inclusive=True), [start])
        later = utc(2024, 1, 1, 10, 20, 30)
        self.assertEqual(cron.next_fire_times(later, 1, inclusive=True), [utc(2024, 1, 1, 10, 40)])

    def test_leap_day_schedule(self) -> None:
        cron = parse_cron("0 12 29 FEB *")
        self.assertEqual(
            cron.next_fire_times(utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        cron = parse_cron("0 0 29 2 *")
        self.assertEqual(cron.next_fire_times(utc(2096, 3, 1), 1), [utc(2104, 2, 29)])

    def test_day_31_skips_short_months(self) -> None:
        cron = parse_cron("0 0 31 * *")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 1, 31), 3),
            [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31)],
        )

    def test_rolls_over_year_boundary(self) -> None:
        cron = parse_cron("59 23 31 12 *")
        self.assertEqual(cron.next_fire_times(utc(2024, 12, 31, 23, 59), 1), [utc(2025, 12, 31, 23, 59)])

    def test_named_weekdays(self) -> None:
        cron = parse_cron("30 9 * * MON,WED,FRI")
        fires = cron.next_fire_times(utc(2024, 1, 1), 4)  # 2024-01-01 is a Monday
        self.assertEqual(
            fires,
            [utc(2024, 1, 1, 9, 30), utc(2024, 1, 3, 9, 30), utc(2024, 1, 5, 9, 30), utc(2024, 1, 8, 9, 30)],
        )

    def test_dom_and_dow_restricted_use_union(self) -> None:
        cron = parse_cron("0 0 13 * FRI")
        fires = cron.next_fire_times(utc(2024, 9, 1), 4)
        self.assertEqual(fires, [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)])
        self.assertTrue(cron.matches(utc(2024, 10, 13)))  # a Sunday, matched by day of month

    def test_star_dom_with_weekday_uses_intersection(self) -> None:
        cron = parse_cron("0 0 */2 * SUN")
        self.assertFalse(cron.matches(utc(2024, 9, 3)))  # odd day, Tuesday
        self.assertFalse(cron.matches(utc(2024, 9, 8)))  # Sunday, but */2 matches odd days only
        self.assertTrue(cron.matches(utc(2024, 9, 15)))

    def test_non_utc_input_is_normalized(self) -> None:
        cron = parse_cron("0 0 * * *")
        plus_two = timezone(timedelta(hours=2))
        fires = cron.next_fire_times(datetime(2024, 1, 1, 1, 0, tzinfo=plus_two), 1)
        self.assertEqual(fires, [utc(2024, 1, 1)])
        self.assertEqual(fires[0].tzinfo, timezone.utc)

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("* * * * *").next_fire_times(datetime(2024, 1, 1), 1)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("* * * * *").next_fire_times(utc(2024, 1, 1), -1)

    def test_iteration_is_deterministic(self) -> None:
        cron = parse_cron("7,37 */5 * JAN,JUL SAT")
        start = utc(2024, 1, 1)
        self.assertEqual(cron.next_fire_times(start, 20), cron.next_fire_times(start, 20))


class TestSimulate(unittest.TestCase):
    def job(self, name: str, expression: str, minutes: int, min_gap: int | None = None) -> ScheduledJob:
        gap = None if min_gap is None else timedelta(minutes=min_gap)
        return ScheduledJob(name, parse_cron(expression), timedelta(minutes=minutes), gap)

    def test_concurrency_peak(self) -> None:
        jobs = [
            self.job("backup", "0 2 * * *", 60),
            self.job("reindex", "30 2 * * *", 45),
            self.job("report", "45 2 * * *", 10),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(len(report.runs), 3)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.start, utc(2024, 1, 1, 2, 45))
        self.assertEqual(report.peak.end, utc(2024, 1, 1, 2, 55))
        self.assertEqual(report.peak.jobs, ("backup", "reindex", "report"))

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [self.job("a", "0 1 * * *", 30), self.job("b", "30 1 * * *", 30)]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.jobs, ("a",))

    def test_max_concurrency_exceeded(self) -> None:
        jobs = [self.job("a", "0 * * * *", 20), self.job("b", "10 * * * *", 20)]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3), max_concurrency=1)
        self.assertEqual(report.peak.count, 2)
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)
        relaxed = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3), max_concurrency=2)
        self.assertTrue(relaxed.ok)

    def test_empty_simulation(self) -> None:
        report = simulate([self.job("yearly", "0 0 1 1 *", 5)], utc(2024, 3, 1), utc(2024, 4, 1))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.start)
        self.assertTrue(report.ok)

    def test_maintenance_collisions(self) -> None:
        window = MaintenanceWindow("db-upgrade", utc(2024, 1, 1, 3), utc(2024, 1, 1, 4))
        jobs = [
            self.job("backup", "30 2 * * *", 45),  # runs into the window
            self.job("cleanup", "0 4 * * *", 15),  # starts exactly at the window end
            self.job("sync", "15 3 * * *", 5),  # entirely inside
            self.job("early", "0 2 * * *", 60),  # ends exactly at the window start
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), windows=[window])
        self.assertEqual([c.run.job for c in report.collisions], ["backup", "sync"])
        self.assertTrue(all(c.window is window for c in report.collisions))
        self.assertFalse(report.ok)

    def test_minimum_gap_violations(self) -> None:
        jobs = [
            self.job("etl", "0,40 * * * *", 30, min_gap=15),
            self.job("relaxed", "0 * * * *", 30, min_gap=15),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2))
        self.assertEqual(len(report.gap_violations), 3)
        self.assertTrue(all(v.job == "etl" for v in report.gap_violations))
        first = report.gap_violations[0]
        self.assertEqual(first.previous.start, utc(2024, 1, 1, 0, 0))
        self.assertEqual(first.following.start, utc(2024, 1, 1, 0, 40))
        self.assertEqual(first.gap, timedelta(minutes=10))
        self.assertEqual(first.required, timedelta(minutes=15))

    def test_self_overlap_reports_negative_gap(self) -> None:
        jobs = [self.job("slow", "*/10 * * * *", 15, min_gap=0)]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)] * 2)
        self.assertEqual(report.peak.count, 2)

    def test_leap_day_job_in_simulation(self) -> None:
        jobs = [self.job("leap", "0 0 29 2 *", 10)]
        report = simulate(jobs, utc(2023, 1, 1), utc(2029, 1, 1))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 2, 29), utc(2028, 2, 29)])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ScheduleError):
            self.job("zero", "* * * * *", 0)
        with self.assertRaises(ScheduleError):
            MaintenanceWindow("backwards", utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ScheduleError):
            simulate([], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ScheduleError):
            simulate([], datetime(2024, 1, 1), datetime(2024, 1, 2))
        with self.assertRaises(ScheduleError):
            jobs = [self.job("dup", "* * * * *", 1), self.job("dup", "* * * * *", 1)]
            simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2))


if __name__ == "__main__":
    unittest.main()
