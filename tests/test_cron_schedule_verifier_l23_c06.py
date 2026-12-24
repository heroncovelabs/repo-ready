import unittest
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_c06 import (
    Job,
    MaintenanceWindow,
    Run,
    simulate,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards_ranges_steps_and_lists(self) -> None:
        expr = parse_cron("*/15 9-17/4 1,15 * *")
        self.assertEqual(expr.minutes, (0, 15, 30, 45))
        self.assertEqual(expr.hours, (9, 13, 17))
        self.assertEqual(expr.days_of_month, (1, 15))
        self.assertEqual(expr.months, tuple(range(1, 13)))
        self.assertEqual(expr.days_of_week, tuple(range(7)))
        self.assertTrue(expr.dom_restricted)
        self.assertFalse(expr.dow_restricted)

    def test_value_with_step_runs_to_field_maximum(self) -> None:
        self.assertEqual(parse_cron("50/5 * * * *").minutes, (50, 55))

    def test_named_months_and_weekdays_are_case_insensitive(self) -> None:
        expr = parse_cron("0 0 * JAN-mar,Dec Mon-FRI")
        self.assertEqual(expr.months, (1, 2, 3, 12))
        self.assertEqual(expr.days_of_week, (1, 2, 3, 4, 5))

    def test_weekday_seven_is_sunday(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 5-7").days_of_week, (0, 5, 6))
        self.assertEqual(parse_cron("0 0 * * sun,7").days_of_week, (0,))


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, field: str, reason: str) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron(text)
        self.assertEqual(ctx.exception.field, field)
        self.assertIn(reason, ctx.exception.reason)

    def test_wrong_field_count(self) -> None:
        self.assert_error("* * * *", "expression", "expected 5 fields")
        self.assert_error("* * * * * *", "expression", "expected 5 fields")
        self.assert_error("", "expression", "got 0")

    def test_inverted_range(self) -> None:
        self.assert_error("0 17-9 * * *", "hour", "exceeds end")
        self.assert_error("0 0 * * fri-mon", "day_of_week", "exceeds end")

    def test_out_of_range_values(self) -> None:
        self.assert_error("60 * * * *", "minute", "outside 0-59")
        self.assert_error("0 24 * * *", "hour", "outside 0-23")
        self.assert_error("0 0 0 * *", "day_of_month", "outside 1-31")
        self.assert_error("0 0 * 13 *", "month", "outside 1-12")
        self.assert_error("0 0 * * 8", "day_of_week", "outside 0-7")

    def test_zero_and_malformed_steps(self) -> None:
        self.assert_error("*/0 * * * *", "minute", "must not be zero")
        self.assert_error("*/x * * * *", "minute", "step must be a number")
        self.assert_error("*/ * * * *", "minute", "step must be a number")

    def test_malformed_tokens(self) -> None:
        self.assert_error("1,,2 * * * *", "minute", "empty list item")
        self.assert_error("-5 * * * *", "minute", "invalid value")
        self.assert_error("1-2-3 * * * *", "minute", "invalid value")
        self.assert_error("0 0 * foo *", "month", "invalid value")
        self.assert_error("0 0 * * mon-x", "day_of_week", "invalid value")
        self.assert_error("0 0 jan * *", "day_of_month", "invalid value")

    def test_impossible_day_of_month(self) -> None:
        self.assert_error("0 0 30 feb *", "day_of_month", "never occurs")
        self.assert_error("0 0 31 4,6 *", "day_of_month", "never occurs")

    def test_error_message_is_structured(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("0 0 * * 9")
        error = ctx.exception
        self.assertEqual(error.token, "9")
        self.assertIsInstance(error, ValueError)
        self.assertIn("day_of_week", str(error))


class TestNextFireTimes(unittest.TestCase):
    def test_strictly_after_start_and_truncates_seconds(self) -> None:
        self.assertEqual(
            next_fire_times("*/30 * * * *", utc(2024, 1, 1, 0, 0, 59), 3),
            [utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 1, 0),
             utc(2024, 1, 1, 1, 30)],
        )

    def test_leap_day_schedule_skips_non_leap_years(self) -> None:
        self.assertEqual(
            next_fire_times("0 12 29 feb *", utc(2023, 1, 1), 3),
            [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)],
        )

    def test_leap_day_skips_century_non_leap_year(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 29 2 *", utc(2097, 1, 1), 1),
            [utc(2104, 2, 29)],
        )

    def test_month_lengths(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 31 * *", utc(2024, 1, 31), 3),
            [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31)],
        )

    def test_year_rollover(self) -> None:
        self.assertEqual(
            next_fire_times("59 23 31 dec *", utc(2024, 12, 31, 23, 59), 1),
            [utc(2025, 12, 31, 23, 59)],
        )

    def test_named_weekdays(self) -> None:
        # 2024-01-05 is a Friday.
        self.assertEqual(
            next_fire_times("30 9 * * mon-fri", utc(2024, 1, 5, 10), 3),
            [utc(2024, 1, 8, 9, 30), utc(2024, 1, 9, 9, 30),
             utc(2024, 1, 10, 9, 30)],
        )
        self.assertEqual(
            next_fire_times("0 0 * * sat,sun", utc(2024, 1, 5), 3),
            [utc(2024, 1, 6), utc(2024, 1, 7), utc(2024, 1, 13)],
        )

    def test_dom_and_dow_use_union_when_both_restricted(self) -> None:
        # 2024-01-01 is a Monday; fire on the 1st OR on Mondays.
        self.assertEqual(
            next_fire_times("0 0 1 * mon", utc(2024, 1, 1), 6),
            [utc(2024, 1, 8), utc(2024, 1, 15), utc(2024, 1, 22),
             utc(2024, 1, 29), utc(2024, 2, 1), utc(2024, 2, 5)],
        )

    def test_starred_step_dow_does_not_trigger_union(self) -> None:
        # Vixie semantics: a field starting with "*" counts as unrestricted,
        # so both fields must match: the 1st falling on Sun/Tue/Thu/Sat.
        self.assertEqual(
            next_fire_times("0 0 1 * */2", utc(2024, 1, 1), 2),
            [utc(2024, 2, 1), utc(2024, 6, 1)],
        )

    def test_aware_datetimes_are_converted_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        start = datetime(2024, 6, 1, 2, 0, tzinfo=plus_two)
        self.assertEqual(
            next_fire_times("0 * * * *", start, 1), [utc(2024, 6, 1, 1)]
        )

    def test_naive_datetimes_are_treated_as_utc(self) -> None:
        self.assertEqual(
            next_fire_times("0 0 * * *", datetime(2024, 1, 1), 1),
            [utc(2024, 1, 2)],
        )

    def test_count_zero_and_negative(self) -> None:
        self.assertEqual(next_fire_times("* * * * *", utc(2024, 1, 1), 0), [])
        with self.assertRaises(ValueError):
            next_fire_times("* * * * *", utc(2024, 1, 1), -1)

    def test_deterministic(self) -> None:
        expr = parse_cron("*/7 */5 * * *")
        first = next_fire_times(expr, utc(2024, 2, 28), 50)
        self.assertEqual(first, next_fire_times(expr, utc(2024, 2, 28), 50))
        self.assertEqual(first, sorted(set(first)))


class TestSimulate(unittest.TestCase):
    def test_runs_cover_half_open_horizon(self) -> None:
        job = Job.parse("tick", "0 * * * *", timedelta(minutes=5))
        report = simulate([job], utc(2024, 1, 1, 0), utc(2024, 1, 1, 3))
        self.assertEqual(
            [run.start for run in report.runs],
            [utc(2024, 1, 1, 0), utc(2024, 1, 1, 1), utc(2024, 1, 1, 2)],
        )
        self.assertFalse(report.has_conflicts)

    def test_concurrency_peak(self) -> None:
        jobs = [
            Job.parse("backup", "0 2 * * *", timedelta(minutes=90)),
            Job.parse("report", "30 2 * * *", timedelta(minutes=30)),
            Job.parse("vacuum", "0 3 * * *", timedelta(minutes=10)),
            Job.parse("ping", "*/30 * * * *", timedelta(minutes=1)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2))
        self.assertEqual(report.peak.count, 3)
        self.assertEqual(report.peak.at, utc(2024, 1, 1, 2, 30))
        self.assertEqual(report.peak.jobs, ("backup", "ping", "report"))

    def test_back_to_back_runs_do_not_overlap(self) -> None:
        jobs = [
            Job.parse("a", "0 * * * *", timedelta(minutes=30)),
            Job.parse("b", "30 * * * *", timedelta(minutes=30)),
        ]
        report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 6))
        self.assertEqual(report.peak.count, 1)

    def test_empty_simulation_has_zero_peak(self) -> None:
        job = Job.parse("yearly", "0 0 1 jan *", timedelta(minutes=1))
        report = simulate([job], utc(2024, 6, 1), utc(2024, 7, 1))
        self.assertEqual(report.runs, ())
        self.assertEqual(report.peak.count, 0)
        self.assertIsNone(report.peak.at)

    def test_maintenance_collisions(self) -> None:
        jobs = [
            Job.parse("backup", "0 1 * * *", timedelta(hours=2)),
            Job.parse("cleanup", "0 4 * * *", timedelta(minutes=10)),
            Job.parse("early", "0 0 * * *", timedelta(hours=2)),
        ]
        window = MaintenanceWindow(
            "patching", utc(2024, 1, 1, 2), utc(2024, 1, 1, 4)
        )
        report = simulate(
            jobs, utc(2024, 1, 1), utc(2024, 1, 2), windows=[window]
        )
        self.assertEqual(
            [(c.run.job, c.window.name) for c in report.collisions],
            [("backup", "patching")],
        )
        self.assertTrue(report.has_conflicts)

    def test_maintenance_collision_on_leap_day_only(self) -> None:
        job = Job.parse("leap", "0 0 29 feb *", timedelta(minutes=30))
        window = MaintenanceWindow(
            "leap-freeze", utc(2028, 2, 29), utc(2028, 3, 1)
        )
        report = simulate(
            [job], utc(2024, 3, 1), utc(2030, 1, 1), windows=[window]
        )
        self.assertEqual(
            [run.start for run in report.runs], [utc(2028, 2, 29)]
        )
        self.assertEqual(len(report.collisions), 1)

    def test_min_gap_violations(self) -> None:
        jobs = [
            Job.parse("sync", "0,20 * * * *", timedelta(minutes=15)),
            Job.parse("slow", "0 * * * *", timedelta(minutes=70)),
        ]
        report = simulate(
            jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2),
            min_gap=timedelta(minutes=10),
        )
        found = [(v.job, v.following.start, v.gap) for v in report.gap_violations]
        self.assertEqual(
            found,
            [
                ("sync", utc(2024, 1, 1, 0, 20), timedelta(minutes=5)),
                ("slow", utc(2024, 1, 1, 1), timedelta(minutes=-10)),
                ("sync", utc(2024, 1, 1, 1, 20), timedelta(minutes=5)),
            ],
        )
        self.assertEqual(
            report.gap_violations[1].previous,
            Run("slow", utc(2024, 1, 1), utc(2024, 1, 1, 1, 10)),
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            Job.parse("zero", "* * * * *", timedelta(0))
        with self.assertRaises(CronParseError):
            Job.parse("bad", "* * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            MaintenanceWindow("w", utc(2024, 1, 2), utc(2024, 1, 1))
        job = Job.parse("a", "* * * * *", timedelta(minutes=1))
        with self.assertRaises(ValueError):
            simulate([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
        with self.assertRaises(ValueError):
            simulate([job], utc(2024, 1, 2), utc(2024, 1, 1))


if __name__ == "__main__":
    unittest.main()
