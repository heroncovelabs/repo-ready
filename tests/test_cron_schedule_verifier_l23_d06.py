import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_d06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_d06 import (
    CronJob,
    MaintenanceWindow,
    Run,
    simulate_schedule,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParser(unittest.TestCase):
    def test_wildcards_ranges_steps_and_lists(self) -> None:
        cron = parse_cron("*/15 9-17/4 1,15,31 * *")
        self.assertEqual(cron.minutes, {0, 15, 30, 45})
        self.assertEqual(cron.hours, {9, 13, 17})
        self.assertEqual(cron.days_of_month, {1, 15, 31})
        self.assertEqual(cron.months, set(range(1, 13)))
        self.assertEqual(cron.days_of_week, set(range(7)))

    def test_stepped_start_runs_to_field_max(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, {50, 55})

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
        self.assertEqual(cron.months, {1, 3, 4, 5})
        self.assertEqual(cron.days_of_week, {1, 2, 3, 4, 5})

    def test_sunday_as_seven_normalised_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, {0})
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, {0, 5, 6})

    def test_restriction_flags(self) -> None:
        cron = parse_cron("0 0 */2 * MON")
        self.assertFalse(cron.dom_restricted)
        self.assertTrue(cron.dow_restricted)


class TestInvalidSyntax(unittest.TestCase):
    def assert_error(self, expression: str, field: str, reason_part: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(expression)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason_part, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", "expression", "expected 5 fields")
        self.assert_error("* * * * * *", "expression", "expected 5 fields")
        self.assert_error("", "expression", "expected 5 fields")

    def test_zero_step(self) -> None:
        self.assert_error("*/0 * * * *", "minute", "zero")
        self.assert_error("* 1-5/0 * * *", "hour", "zero")

    def test_invalid_ranges(self) -> None:
        self.assert_error("* 20-5 * * *", "hour", "after end")
        self.assert_error("* * * * FRI-MON", "day_of_week", "after end")
        self.assert_error("60 * * * *", "minute", "outside 0-59")
        self.assert_error("* 24 * * *", "hour", "outside 0-23")
        self.assert_error("* * 0 * *", "day_of_month", "outside 1-31")
        self.assert_error("* * * 13 *", "month", "outside 1-12")
        self.assert_error("* * * * 8", "day_of_week", "outside 0-7")

    def test_malformed_fields(self) -> None:
        self.assert_error("1,,2 * * * *", "minute", "empty list item")
        self.assert_error("a * * * *", "minute", "invalid value")
        self.assert_error("-5 * * * *", "minute", "invalid value")
        self.assert_error("1-2-3 * * * *", "minute", "invalid value")
        self.assert_error("*/x * * * *", "minute", "step")
        self.assert_error("*/-1 * * * *", "minute", "step")
        self.assert_error("*/² * * * *", "minute", "step")
        self.assert_error("² * * * *", "minute", "invalid value")
        self.assert_error("* * * MON *", "month", "invalid value")
        self.assert_error("* * * * JAN", "day_of_week", "invalid value")

    def test_impossible_day_rejected(self) -> None:
        self.assert_error("0 0 30 2 *", "day_of_month", "never occurs")
        self.assert_error("0 0 31 APR,JUN *", "day_of_month", "never occurs")

    def test_error_message_is_structured(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("*/0 * * * *")
        self.assertEqual(ctx.exception.token, "*/0")
        self.assertIn("minute", str(ctx.exception))


class TestFireTimes(unittest.TestCase):
    def test_leap_day_schedule(self) -> None:
        times = next_fire_times("30 6 29 FEB *", utc(2023, 1, 1), 3)
        self.assertEqual(times, [utc(2024, 2, 29, 6, 30), utc(2028, 2, 29, 6, 30), utc(2032, 2, 29, 6, 30)])

    def test_leap_day_skips_century_non_leap_year(self) -> None:
        times = next_fire_times("0 0 29 2 *", utc(2096, 3, 1), 2)
        self.assertEqual(times, [utc(2104, 2, 29), utc(2108, 2, 29)])

    def test_month_lengths_skip_short_months(self) -> None:
        times = next_fire_times("0 0 31 * *", utc(2024, 1, 31), 4)
        self.assertEqual(times, [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31), utc(2024, 8, 31)])

    def test_named_weekdays(self) -> None:
        # 2024-03-01 is a Friday.
        times = next_fire_times("0 9 * * MON,WED", utc(2024, 3, 1), 4)
        self.assertEqual(times, [utc(2024, 3, 4, 9), utc(2024, 3, 6, 9), utc(2024, 3, 11, 9), utc(2024, 3, 13, 9)])
        self.assertTrue(all(t.weekday() in (0, 2) for t in times))

    def test_dom_dow_union_when_both_restricted(self) -> None:
        # Fires on the 13th or on any Friday.
        times = next_fire_times("0 0 13 * FRI", utc(2024, 1, 1), 4)
        self.assertEqual(times, [utc(2024, 1, 5), utc(2024, 1, 12), utc(2024, 1, 13), utc(2024, 1, 19)])

    def test_star_dom_uses_dow_only(self) -> None:
        times = next_fire_times("0 0 */2 * SUN", utc(2024, 1, 1), 2)
        self.assertEqual(times, [utc(2024, 1, 7), utc(2024, 1, 21)])

    def test_exclusive_and_inclusive_start(self) -> None:
        self.assertEqual(next_fire_times("0 * * * *", utc(2024, 1, 1, 5), 1), [utc(2024, 1, 1, 6)])
        self.assertEqual(
            next_fire_times("0 * * * *", utc(2024, 1, 1, 5), 1, inclusive=True), [utc(2024, 1, 1, 5)]
        )
        # Seconds past the minute never count as the minute itself.
        self.assertEqual(
            next_fire_times("0 * * * *", utc(2024, 1, 1, 5, 0, 1), 1, inclusive=True),
            [utc(2024, 1, 1, 6)],
        )

    def test_year_rollover(self) -> None:
        self.assertEqual(next_fire_times("59 23 31 12 *", utc(2024, 12, 31, 23, 59), 1), [utc(2025, 12, 31, 23, 59)])

    def test_naive_and_aware_inputs_return_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        aware = next_fire_times("0 12 * * *", datetime(2024, 1, 1, 13, 0, tzinfo=plus_two), 1)
        naive = next_fire_times("0 12 * * *", datetime(2024, 1, 1, 11, 0), 1)
        self.assertEqual(aware, naive)
        self.assertEqual(aware[0].tzinfo, UTC)

    def test_deterministic_and_iterator_agrees(self) -> None:
        first = next_fire_times("*/7 */5 * * *", utc(2024, 2, 28), 50)
        self.assertEqual(first, next_fire_times("*/7 */5 * * *", utc(2024, 2, 28), 50))
        iterator = iter_fire_times("*/7 */5 * * *", utc(2024, 2, 28))
        self.assertEqual(first, [next(iterator) for _ in range(50)])
        self.assertEqual(first, sorted(set(first)))

    def test_matches(self) -> None:
        cron = parse_cron("0 12 29 2 *")
        self.assertTrue(cron.matches(utc(2024, 2, 29, 12)))
        self.assertFalse(cron.matches(utc(2024, 2, 29, 12, 1)))

    def test_invalid_count(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])


class TestScheduleSimulator(unittest.TestCase):
    start = utc(2024, 3, 4)  # a Monday
    end = utc(2024, 3, 5)

    def test_runs_expanded_within_horizon(self) -> None:
        job = CronJob("hourly", "0 */6 * * *", timedelta(minutes=10))
        report = simulate_schedule([job], self.start, self.end)
        self.assertEqual([r.start.hour for r in report.runs], [0, 6, 12, 18])
        self.assertEqual(report.peak_concurrency, 1)
        self.assertTrue(report.ok)

    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            CronJob("backup", "0 2 * * *", timedelta(minutes=60)),
            CronJob("reindex", "30 2 * * *", timedelta(minutes=45)),
            CronJob("report", "45 2 * * MON", timedelta(minutes=10)),
        ]
        report = simulate_schedule(jobs, self.start, self.end)
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(len(report.peaks), 1)
        peak = report.peaks[0]
        self.assertEqual((peak.start, peak.end), (utc(2024, 3, 4, 2, 45), utc(2024, 3, 4, 2, 55)))
        self.assertEqual(peak.jobs, ("backup", "reindex", "report"))

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            CronJob("a", "0 1 * * *", timedelta(minutes=30)),
            CronJob("b", "30 1 * * *", timedelta(minutes=30)),
        ]
        report = simulate_schedule(jobs, self.start, self.end)
        self.assertEqual(report.peak_concurrency, 1)
        self.assertEqual(len(report.peaks), 2)

    def test_self_overlap_counts_towards_peak(self) -> None:
        job = CronJob("slow", "*/10 3 * * *", timedelta(minutes=25))
        report = simulate_schedule([job], self.start, self.end)
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(report.peaks[0].jobs, ("slow", "slow", "slow"))

    def test_no_runs(self) -> None:
        job = CronJob("leap", "0 0 29 2 *", timedelta(minutes=5))
        report = simulate_schedule([job], self.start, self.end)
        self.assertEqual((report.runs, report.peak_concurrency, report.peaks), ((), 0, ()))

    def test_maintenance_collisions(self) -> None:
        jobs = [
            CronJob("backup", "50 3 * * *", timedelta(minutes=20)),
            CronJob("cleanup", "0 5 * * *", timedelta(minutes=5)),
            CronJob("before", "0 3 * * *", timedelta(minutes=30)),
        ]
        window = MaintenanceWindow("db-upgrade", utc(2024, 3, 4, 4), utc(2024, 3, 4, 5))
        report = simulate_schedule(jobs, self.start, self.end, windows=[window])
        self.assertFalse(report.ok)
        self.assertEqual(len(report.collisions), 1)
        collision = report.collisions[0]
        self.assertEqual(collision.window, "db-upgrade")
        self.assertEqual(collision.run, Run(utc(2024, 3, 4, 3, 50), utc(2024, 3, 4, 4, 10), "backup"))

    def test_leap_day_maintenance_collision(self) -> None:
        job = CronJob("leap-audit", "0 12 29 FEB *", timedelta(hours=1))
        window = MaintenanceWindow("leap-freeze", utc(2028, 2, 29, 12, 30), utc(2028, 2, 29, 14))
        report = simulate_schedule([job], utc(2024, 3, 1), utc(2029, 1, 1), windows=[window])
        self.assertEqual([r.start for r in report.runs], [utc(2028, 2, 29, 12)])
        self.assertEqual(len(report.collisions), 1)

    def test_minimum_gap_violations(self) -> None:
        job = CronJob("sync", "0,20 * * * *", timedelta(minutes=15))
        report = simulate_schedule([job], self.start, utc(2024, 3, 4, 2), min_gap=timedelta(minutes=10))
        # 00:00-00:15 then 00:20 (gap 5m) violates; 00:35 -> 01:00 (gap 25m) is fine.
        self.assertEqual(len(report.gap_violations), 2)
        violation = report.gap_violations[0]
        self.assertEqual(violation.gap, timedelta(minutes=5))
        self.assertEqual(violation.previous.start, utc(2024, 3, 4, 0, 0))
        self.assertEqual(violation.following.start, utc(2024, 3, 4, 0, 20))

    def test_overlapping_runs_give_negative_gap(self) -> None:
        job = CronJob("slow", "*/10 3 * * *", timedelta(minutes=25))
        report = simulate_schedule([job], self.start, self.end, min_gap=timedelta(0))
        self.assertEqual(report.gap_violations[0].gap, timedelta(minutes=-15))

    def test_input_validation(self) -> None:
        with self.assertRaises(CronParseError):
            CronJob("bad", "*/0 * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            CronJob("zero", "* * * * *", timedelta(0))
        with self.assertRaises(ValueError):
            MaintenanceWindow("backwards", utc(2024, 1, 2), utc(2024, 1, 1))
        job = CronJob("dup", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate_schedule([job, job], self.start, self.end)
        with self.assertRaises(ValueError):
            simulate_schedule([job], self.end, self.start)

    def test_max_runs_guard(self) -> None:
        job = CronJob("every-minute", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate_schedule([job], self.start, self.end, max_runs=100)


if __name__ == "__main__":
    unittest.main()
