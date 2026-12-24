import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_a06 import CronParseError, parse_cron
from repo_ready.schedule_verifier_l23_a06 import Job, MaintenanceWindow, simulate


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestCronParser(unittest.TestCase):
    def test_star_steps_ranges_and_lists(self) -> None:
        cron = parse_cron("*/15 0-6/3 1,10-12 * *")
        self.assertEqual(cron.minutes, {0, 15, 30, 45})
        self.assertEqual(cron.hours, {0, 3, 6})
        self.assertEqual(cron.days_of_month, {1, 10, 11, 12})
        self.assertEqual(cron.months, set(range(1, 13)))
        self.assertEqual(cron.days_of_week, set(range(7)))

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        cron = parse_cron("0 0 * JAN,jul-Sep Mon-fri")
        self.assertEqual(cron.months, {1, 7, 8, 9})
        self.assertEqual(cron.days_of_week, {1, 2, 3, 4, 5})

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, {0})
        self.assertEqual(parse_cron("0 0 * * sun").days_of_week, {0})
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, {5, 6, 0})

    def test_matches(self) -> None:
        cron = parse_cron("30 9 * * mon")
        self.assertTrue(cron.matches(utc(2024, 3, 4, 9, 30, 59)))
        self.assertFalse(cron.matches(utc(2024, 3, 5, 9, 30)))


class TestFireTimes(unittest.TestCase):
    def test_leap_day_schedule(self) -> None:
        cron = parse_cron("0 12 29 2 *")
        self.assertEqual(
            cron.next_fire_times(utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)],
        )

    def test_leap_day_skips_non_leap_century(self) -> None:
        cron = parse_cron("0 0 29 feb *")
        self.assertEqual(cron.next_fire(utc(2096, 3, 1)), utc(2104, 2, 29))

    def test_month_lengths_skip_short_months(self) -> None:
        cron = parse_cron("0 0 31 * *")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 1, 31), 3),
            [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31)],
        )

    def test_named_weekdays_skip_weekend(self) -> None:
        cron = parse_cron("30 9 * * mon-fri")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 3, 1, 9, 30), 3),
            [utc(2024, 3, 4, 9, 30), utc(2024, 3, 5, 9, 30), utc(2024, 3, 6, 9, 30)],
        )

    def test_restricted_dom_and_dow_use_union(self) -> None:
        cron = parse_cron("0 0 13 * fri")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 1, 1), 4),
            [utc(2024, 1, 5), utc(2024, 1, 12), utc(2024, 1, 13), utc(2024, 1, 19)],
        )

    def test_star_prefixed_dow_leaves_dom_in_charge(self) -> None:
        cron = parse_cron("0 0 15 * *")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 1, 1), 2), [utc(2024, 1, 15), utc(2024, 2, 15)]
        )
        # Vixie semantics: "*/2" counts as unrestricted, so days must match both fields.
        cron = parse_cron("0 0 8-14 * */2")
        self.assertEqual(cron.next_fire(utc(2024, 1, 1)), utc(2024, 1, 9))

    def test_next_fire_is_strictly_after_and_truncates_seconds(self) -> None:
        cron = parse_cron("* * * * *")
        self.assertEqual(cron.next_fire(utc(2024, 1, 1, 10, 0)), utc(2024, 1, 1, 10, 1))
        self.assertEqual(cron.next_fire(utc(2024, 1, 1, 10, 0, 30)), utc(2024, 1, 1, 10, 1))

    def test_rolls_over_year_end(self) -> None:
        cron = parse_cron("59 23 31 12 *")
        self.assertEqual(cron.next_fire(utc(2024, 12, 31, 23, 59)), utc(2025, 12, 31, 23, 59))

    def test_aware_inputs_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        cron = parse_cron("0 0 * * *")
        fire = cron.next_fire(datetime(2024, 1, 1, 1, 0, tzinfo=plus_two))
        self.assertEqual(fire, utc(2024, 1, 1))
        self.assertEqual(fire.tzinfo, timezone.utc)

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("* * * * *").next_fire(datetime(2024, 1, 1))

    def test_iteration_is_deterministic(self) -> None:
        cron = parse_cron("*/7 */5 * * *")
        self.assertEqual(
            cron.next_fire_times(utc(2024, 2, 28), 50), cron.next_fire_times(utc(2024, 2, 28), 50)
        )


class TestCronParseErrors(unittest.TestCase):
    def assert_parse_error(self, expression: str, field: str, reason: str) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron(expression)
        self.assertEqual(caught.exception.field, field)
        self.assertIn(reason, caught.exception.reason)

    def test_wrong_field_count(self) -> None:
        self.assert_parse_error("* * * *", "expression", "expected 5 fields, got 4")
        self.assert_parse_error("* * * * * *", "expression", "expected 5 fields, got 6")

    def test_invalid_ranges(self) -> None:
        self.assert_parse_error("0 5-1 * * *", "hour", "range start exceeds range end")
        self.assert_parse_error("0 0 * * fri-mon", "day_of_week", "range start exceeds range end")
        self.assert_parse_error("60 * * * *", "minute", "out of range")
        self.assert_parse_error("0 0 0 * *", "day_of_month", "out of range")
        self.assert_parse_error("0 0 * 13 *", "month", "out of range")
        self.assert_parse_error("0 0 * * 8", "day_of_week", "out of range")

    def test_zero_step(self) -> None:
        self.assert_parse_error("*/0 * * * *", "minute", "step must not be zero")
        self.assert_parse_error("0 1-5/0 * * *", "hour", "step must not be zero")

    def test_malformed_fields(self) -> None:
        self.assert_parse_error("1-2-3 * * * *", "minute", "malformed value")
        self.assert_parse_error("abc * * * *", "minute", "malformed value")
        self.assert_parse_error("0 0 * * mon,,tue", "day_of_week", "empty list item")
        self.assert_parse_error("-1 * * * *", "minute", "malformed value")
        self.assert_parse_error("*/x * * * *", "minute", "step must be a positive integer")
        self.assert_parse_error("5/2 * * * *", "minute", "step requires")
        self.assert_parse_error("0 0 * mon *", "month", "malformed value")
        self.assert_parse_error("0 0 * * jan", "day_of_week", "malformed value")

    def test_impossible_date_rejected(self) -> None:
        self.assert_parse_error("0 0 30 feb *", "day_of_month", "never occurs")
        self.assert_parse_error("0 0 31 4,6 *", "day_of_month", "never occurs")

    def test_error_message_is_structured(self) -> None:
        with self.assertRaises(CronParseError) as caught:
            parse_cron("*/0 * * * *")
        self.assertEqual(caught.exception.token, "0")
        self.assertEqual(str(caught.exception), "minute: step must not be zero ('0')")


class TestScheduleSimulator(unittest.TestCase):
    def test_concurrency_peak_detection(self) -> None:
        jobs = [
            Job.from_cron("backup", "0 * * * *", timedelta(minutes=30)),
            Job.from_cron("report", "15 * * * *", timedelta(minutes=30)),
            Job.from_cron("cleanup", "20 */2 * * *", timedelta(minutes=10)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3))
        self.assertEqual(report.peak_concurrency, 3)
        self.assertEqual(report.peak_at, utc(2024, 1, 1, 0, 20))
        self.assertEqual(report.peak_jobs, ("backup", "cleanup", "report"))
        self.assertEqual(len(report.runs), 3 + 3 + 2)

    def test_back_to_back_runs_are_not_concurrent(self) -> None:
        job = Job.from_cron("hourly", "0 * * * *", timedelta(hours=1))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak_concurrency, 1)
        self.assertEqual(report.gap_violations, ())

    def test_empty_simulation(self) -> None:
        job = Job.from_cron("yearly", "0 0 1 1 *", timedelta(minutes=5))
        report = simulate([job], utc(2024, 2, 1), utc(2024, 3, 1))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak_concurrency, 0)
        self.assertIsNone(report.peak_at)
        self.assertFalse(report.has_conflicts)

    def test_runs_include_simulation_start(self) -> None:
        job = Job.from_cron("hourly", "0 * * * *", timedelta(minutes=5))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 2))
        self.assertEqual([run.start for run in report.runs], [utc(2024, 1, 1), utc(2024, 1, 1, 1)])

    def test_maintenance_window_collisions(self) -> None:
        jobs = [
            Job.from_cron("hourly", "0 * * * *", timedelta(minutes=10)),
            Job.from_cron("late", "50 * * * *", timedelta(minutes=15)),
            Job.from_cron("edge", "20 * * * *", timedelta(minutes=10)),
        ]
        window = MaintenanceWindow("db-upgrade", utc(2024, 1, 1, 2), utc(2024, 1, 1, 2, 30))
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 4), [window])
        collided = [(c.run.job, c.run.start, c.window) for c in report.window_collisions]
        self.assertEqual(
            collided,
            [
                ("late", utc(2024, 1, 1, 1, 50), "db-upgrade"),
                ("hourly", utc(2024, 1, 1, 2), "db-upgrade"),
                ("edge", utc(2024, 1, 1, 2, 20), "db-upgrade"),
            ],
        )
        self.assertTrue(report.has_conflicts)

    def test_run_ending_at_window_start_does_not_collide(self) -> None:
        job = Job.from_cron("short", "50 1 * * *", timedelta(minutes=10))
        window = MaintenanceWindow("patch", utc(2024, 1, 1, 2), utc(2024, 1, 1, 3))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 2), [window])
        self.assertEqual(report.window_collisions, ())

    def test_minimum_gap_violations(self) -> None:
        job = Job.from_cron("sync", "*/10 * * * *", timedelta(minutes=8), timedelta(minutes=5))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 1))
        self.assertEqual(len(report.gap_violations), 5)
        first = report.gap_violations[0]
        self.assertEqual(first.gap, timedelta(minutes=2))
        self.assertEqual(first.required, timedelta(minutes=5))
        self.assertEqual(first.previous.start, utc(2024, 1, 1))
        self.assertEqual(first.following.start, utc(2024, 1, 1, 0, 10))

    def test_self_overlap_is_negative_gap(self) -> None:
        job = Job.from_cron("slow", "*/10 * * * *", timedelta(minutes=15))
        report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
        self.assertEqual([v.gap for v in report.gap_violations], [timedelta(minutes=-5)] * 2)
        self.assertEqual(report.peak_concurrency, 2)

    def test_clean_schedule_has_no_conflicts(self) -> None:
        jobs = [
            Job.from_cron("nightly", "0 3 * * *", timedelta(minutes=30), timedelta(hours=1)),
            Job.from_cron("weekly", "0 5 * * sun", timedelta(hours=1)),
        ]
        window = MaintenanceWindow("patch", utc(2024, 1, 1, 0), utc(2024, 1, 1, 2))
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 2, 1), [window])
        self.assertFalse(report.has_conflicts)
        self.assertEqual(report.peak_concurrency, 1)

    def test_invalid_inputs_rejected(self) -> None:
        job = Job.from_cron("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            simulate([job], utc(2024, 1, 2), utc(2024, 1, 1))
        with self.assertRaises(ValueError):
            Job.from_cron("b", "* * * * *", timedelta(0))
        with self.assertRaises(ValueError):
            Job.from_cron("c", "* * * * *", timedelta(minutes=1), timedelta(minutes=-1))
        with self.assertRaises(ValueError):
            MaintenanceWindow("w", utc(2024, 1, 1, 2), utc(2024, 1, 1, 2))
        with self.assertRaises(CronParseError):
            Job.from_cron("d", "* * *", timedelta(minutes=1))


if __name__ == "__main__":
    unittest.main()
