import unittest
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.cron_parser_l23_a06 import CronParseError, parse_cron
from repo_ready.schedule_verifier_l23_a06 import (
    Job,
    JobRun,
    MaintenanceWindow,
    simulate,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_star_covers_whole_field(self) -> None:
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
        self.assertEqual(cron.minutes, {0, 15, 30, 45})
        self.assertEqual(cron.hours, {9, 13, 17})
        self.assertEqual(cron.days_of_month, {1, 15, 20, 21, 22})
        self.assertTrue(cron.dom_restricted)

    def test_named_months_and_weekdays_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * jan,Mar-MAY mon-fri")
        self.assertEqual(cron.months, {1, 3, 4, 5})
        self.assertEqual(cron.days_of_week, {1, 2, 3, 4, 5})

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, {0})
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, {5, 6, 0})

    def test_star_step_counts_as_unrestricted(self) -> None:
        cron = parse_cron("0 0 */2 * MON")
        self.assertFalse(cron.dom_restricted)
        self.assertTrue(cron.dow_restricted)

    def test_extra_whitespace_is_accepted(self) -> None:
        self.assertEqual(parse_cron("  5\t4  * * *  ").minutes, {5})


class TestParseErrors(unittest.TestCase):
    def assert_error(self, expression: str, field: str | None, reason: str) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron(expression)
        self.assertEqual(caught.exception.field, field)
        self.assertIn(reason, caught.exception.reason)
        self.assertIsInstance(caught.exception, ValueError)

    def test_wrong_field_count(self) -> None:
        for expression in ("", "* * * *", "* * * * * *", "@daily"):
            with self.subTest(expression=expression):
                self.assert_error(expression, None, "expected 5 fields")

    def test_reversed_range(self) -> None:
        self.assert_error("30-10 * * * *", "minute", "range start exceeds range end")
        self.assert_error("0 0 * DEC-JAN *", "month", "range start exceeds range end")

    def test_zero_step(self) -> None:
        self.assert_error("*/0 * * * *", "minute", "step must be positive")
        self.assert_error("0 1-5/0 * * *", "hour", "step must be positive")

    def test_step_on_single_value(self) -> None:
        self.assert_error("5/10 * * * *", "minute", "step requires")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "outside 0-59")
        self.assert_error("0 24 * * *", "hour", "outside 0-23")
        self.assert_error("0 0 0 * *", "dom", "outside 1-31")
        self.assert_error("0 0 * 13 *", "month", "outside 1-12")
        self.assert_error("0 0 * * 8", "dow", "outside 0-7")

    def test_malformed_items(self) -> None:
        cases = [
            ("1,,2 * * * *", "minute", "empty list item"),
            ("0 0 * * FUNDAY", "dow", "invalid value"),
            ("0 0 * MON *", "month", "invalid value"),
            ("1-2-3 * * * *", "minute", "invalid value"),
            ("-5 * * * *", "minute", "invalid value"),
            ("*/x * * * *", "minute", "step must be a number"),
            ("0 0 * * */", "dow", "step must be a number"),
            ("a * * * *", "minute", "invalid value"),
        ]
        for expression, field, reason in cases:
            with self.subTest(expression=expression):
                self.assert_error(expression, field, reason)

    def test_impossible_day_is_rejected(self) -> None:
        self.assert_error("0 0 30 2 *", "dom", "never occurs")
        self.assert_error("0 0 31 APR,JUN *", "dom", "never occurs")

    def test_error_message_names_field_and_value(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("*/0 * * * *")
        self.assertEqual(str(caught.exception), "minute field: step must be positive: '*/0'")


class TestFireTimes(unittest.TestCase):
    def test_next_times_are_strictly_after_start(self) -> None:
        cron = parse_cron("*/20 * * * *")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 1, 1, 10, 20, 30), 3),
            [utc(2024, 1, 1, 10, 40), utc(2024, 1, 1, 11, 0), utc(2024, 1, 1, 11, 20)],
        )
        self.assertEqual(cron.next_fire_times(utc(2024, 1, 1, 10, 0), 1), [utc(2024, 1, 1, 10, 20)])

    def test_rolls_over_year_end(self) -> None:
        cron = parse_cron("30 23 31 DEC *")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 12, 31, 23, 30), 2),
            [utc(2025, 12, 31, 23, 30), utc(2026, 12, 31, 23, 30)],
        )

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
            cron.next_fire_times(utc(2024, 1, 31), 4),
            [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31), utc(2024, 8, 31)],
        )

    def test_named_weekdays(self) -> None:
        cron = parse_cron("0 9 * * MON-FRI")
        # 2024-03-01 is a Friday.
        times = cron.next_fire_times(utc(2024, 3, 1, 9), 3)
        self.assertEqual(times, [utc(2024, 3, 4, 9), utc(2024, 3, 5, 9), utc(2024, 3, 6, 9)])
        self.assertTrue(all(t.strftime("%a") in {"Mon", "Tue", "Wed"} for t in times))

    def test_dom_and_dow_are_unioned_when_both_restricted(self) -> None:
        cron = parse_cron("0 0 13 * FRI")
        # March 2024: Fridays are 1, 8, 15, 22, 29; the 13th is a Wednesday.
        self.assertEqual(
            cron.next_fire_times(utc(2024, 3, 1), 4),
            [utc(2024, 3, 8), utc(2024, 3, 13), utc(2024, 3, 15), utc(2024, 3, 22)],
        )

    def test_star_step_dom_intersects_with_dow(self) -> None:
        cron = parse_cron("0 0 */2 * SUN")
        # A "*"-prefixed day field is not unioned: only odd-dated Sundays match.
        self.assertEqual(
            cron.next_fire_times(utc(2024, 3, 1), 2), [utc(2024, 3, 3), utc(2024, 3, 17)]
        )

    def test_aware_and_naive_starts_are_utc(self) -> None:
        cron = parse_cron("0 * * * *")
        plus_two = timezone(timedelta(hours=2))
        self.assertEqual(
            cron.next_fire_times(datetime(2024, 1, 1, 12, 30, tzinfo=plus_two), 1),
            [utc(2024, 1, 1, 11)],
        )
        self.assertEqual(cron.next_fire_times(datetime(2024, 1, 1, 12, 30), 1), [utc(2024, 1, 1, 13)])

    def test_matches(self) -> None:
        cron = parse_cron("15 3 * * SAT")
        self.assertTrue(cron.matches(utc(2024, 3, 2, 3, 15, 59)))
        self.assertFalse(cron.matches(utc(2024, 3, 3, 3, 15)))

    def test_count_validation(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.next_fire_times(utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            cron.next_fire_times(utc(2024, 1, 1), -1)


class TestSimulate(unittest.TestCase):
    def test_expands_runs_inside_period(self) -> None:
        job = Job.from_cron("backup", "0 */6 * * *", timedelta(minutes=30))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 12))
        self.assertEqual(
            report.runs,
            (
                JobRun("backup", utc(2024, 1, 1, 0), utc(2024, 1, 1, 0, 30)),
                JobRun("backup", utc(2024, 1, 1, 6), utc(2024, 1, 1, 6, 30)),
            ),
        )
        self.assertTrue(report.ok)

    def test_concurrency_peak(self) -> None:
        jobs = [
            Job.from_cron("a", "0 * * * *", timedelta(minutes=40)),
            Job.from_cron("b", "20 * * * *", timedelta(minutes=30)),
            Job.from_cron("c", "30 2 * * *", timedelta(minutes=5)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 6), max_concurrency=2)
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2024, 1, 1, 2, 30))
        self.assertEqual(report.peak.jobs, ("a", "b", "c"))
        self.assertTrue(report.concurrency_exceeded)
        self.assertFalse(report.ok)

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job.from_cron("first", "0 * * * *", timedelta(minutes=30)),
            Job.from_cron("second", "30 * * * *", timedelta(minutes=30)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3), max_concurrency=1)
        self.assertEqual(report.peak.count, 1)
        self.assertEqual(report.peak.at, utc(2024, 1, 1))
        self.assertTrue(report.ok)

    def test_empty_simulation_has_zero_peak(self) -> None:
        job = Job.from_cron("yearly", "0 0 1 JAN *", timedelta(hours=1))
        report = simulate([job], utc(2024, 3, 1), utc(2024, 4, 1))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.at)

    def test_maintenance_window_collisions(self) -> None:
        jobs = [
            Job.from_cron("etl", "50 1 * * *", timedelta(minutes=20)),
            Job.from_cron("report", "0 3 * * *", timedelta(minutes=10)),
            Job.from_cron("touching", "30 1 * * *", timedelta(minutes=30)),
        ]
        window = MaintenanceWindow("db-upgrade", utc(2024, 1, 1, 2), utc(2024, 1, 1, 3))
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), windows=[window])
        self.assertEqual(len(report.collisions), 1)
        collision = report.collisions[0]
        self.assertEqual(collision.run, JobRun("etl", utc(2024, 1, 1, 1, 50), utc(2024, 1, 1, 2, 10)))
        self.assertEqual(collision.window, window)
        self.assertFalse(report.ok)

    def test_window_on_leap_day(self) -> None:
        job = Job.from_cron("leap", "0 12 29 FEB *", timedelta(hours=1))
        window = MaintenanceWindow("leap", utc(2024, 2, 29, 12, 30), utc(2024, 2, 29, 14))
        report = simulate([job], utc(2023, 1, 1), utc(2025, 1, 1), windows=[window])
        self.assertEqual([c.run.start for c in report.collisions], [utc(2024, 2, 29, 12)])

    def test_min_gap_violations(self) -> None:
        job = Job.from_cron(
            "sync", "0,20 * * * *", timedelta(minutes=15), min_gap=timedelta(minutes=10)
        )
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 1))
        self.assertEqual(len(report.gap_violations), 1)
        violation = report.gap_violations[0]
        self.assertEqual(violation.previous.start, utc(2024, 1, 1, 0, 0))
        self.assertEqual(violation.following.start, utc(2024, 1, 1, 0, 20))
        self.assertEqual(violation.gap, timedelta(minutes=5))
        self.assertEqual(violation.required, timedelta(minutes=10))
        self.assertFalse(report.ok)

    def test_self_overlap_is_negative_gap(self) -> None:
        job = Job.from_cron("slow", "*/10 * * * *", timedelta(minutes=15), min_gap=timedelta(0))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)] * 2)

    def test_invalid_inputs(self) -> None:
        job = Job.from_cron("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate([job], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            simulate([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            simulate([job], utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=0)
        with self.assertRaises(ValueError):
            Job.from_cron("a", "* * * * *", timedelta(0))
        with self.assertRaises(ValueError):
            Job.from_cron("", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            MaintenanceWindow("w", utc(2024, 1, 1), utc(2024, 1, 1))
        with self.assertRaises(CronParseError):
            Job.from_cron("bad", "* * * *", timedelta(minutes=1))


if __name__ == "__main__":
    unittest.main()
