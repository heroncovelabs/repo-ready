import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import CronParseError, next_fire_times, parse_cron
from repo_ready.schedule_verifier_l23_b06 import (
    ScheduleVerificationError,
    verify_schedule,
)


def dt(*args: int) -> datetime:
    return datetime(*args)


class TestParser(unittest.TestCase):
    def test_wildcards_and_lists(self) -> None:
        s = parse_cron("*/20 0,12 * * *")
        self.assertEqual(s.minutes, frozenset({0, 20, 40}))
        self.assertEqual(s.hours, frozenset({0, 12}))
        self.assertEqual(s.doms, frozenset(range(1, 32)))

    def test_range_with_step(self) -> None:
        self.assertEqual(parse_cron("1-10/3 * * * *").minutes, frozenset({1, 4, 7, 10}))

    def test_named_months_and_weekdays(self) -> None:
        s = parse_cron("0 0 * JAN,jun mon-fri")
        self.assertEqual(s.months, frozenset({1, 6}))
        self.assertEqual(s.dows, frozenset({1, 2, 3, 4, 5}))

    def test_sunday_is_zero_or_seven(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").dows, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * sun").dows, frozenset({0}))

    def test_rejects_wrong_field_count(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("0 0 * *")
        self.assertIsNone(ctx.exception.field)
        self.assertIn("expected 5 fields", ctx.exception.reason)

    def test_rejects_out_of_range_value(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("60 * * * *")
        self.assertEqual(ctx.exception.field, "minute")
        self.assertEqual(ctx.exception.token, "60")

    def test_rejects_reversed_range(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("5-1 * * * *")
        self.assertEqual(ctx.exception.field, "minute")

    def test_rejects_zero_step(self) -> None:
        with self.assertRaises(CronParseError) as ctx:
            parse_cron("*/0 * * * *")
        self.assertIn("zero step", ctx.exception.reason)

    def test_rejects_malformed_tokens(self) -> None:
        bad = [
            "* * * * mon-",
            "1-2-3 * * * *",
            "1,,2 * * * *",
            "x * * * *",
            "* * * foo *",
            "* * * * funday",
            "*/x * * * *",
            "-5 * * * *",
            "0 0 0 * *",
            "0 0 * 13 *",
            "0 0 * * 8",
        ]
        for expr in bad:
            with self.subTest(expr=expr):
                with self.assertRaises(CronParseError):
                    parse_cron(expr)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(CronParseError):
            parse_cron(None)  # type: ignore[arg-type]


class TestNextFireTimes(unittest.TestCase):
    def test_step_minutes(self) -> None:
        got = next_fire_times("*/20 * * * *", dt(2026, 1, 1, 0, 0), 3)
        self.assertEqual(got, [dt(2026, 1, 1, 0, 20), dt(2026, 1, 1, 0, 40), dt(2026, 1, 1, 1, 0)])

    def test_start_is_exclusive(self) -> None:
        got = next_fire_times("0 * * * *", dt(2026, 1, 1, 0, 0), 1)
        self.assertEqual(got, [dt(2026, 1, 1, 1, 0)])

    def test_zero_count_returns_empty(self) -> None:
        self.assertEqual(next_fire_times("0 * * * *", dt(2026, 1, 1), 0), [])

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_fire_times("0 * * * *", dt(2026, 1, 1), -1)

    def test_aware_start_converted_to_utc(self) -> None:
        start = datetime(2026, 1, 1, 2, 0, tzinfo=timezone(timedelta(hours=2)))
        self.assertEqual(next_fire_times("30 * * * *", start, 1), [dt(2026, 1, 1, 0, 30)])

    def test_leap_day_2028(self) -> None:
        got = next_fire_times("0 12 29 2 *", dt(2024, 1, 1), 2)
        self.assertEqual(got, [dt(2024, 2, 29, 12, 0), dt(2028, 2, 29, 12, 0)])

    def test_century_non_leap_skipped(self) -> None:
        got = next_fire_times("0 0 29 2 *", dt(2100, 1, 1), 1)
        self.assertEqual(got, [dt(2104, 2, 29, 0, 0)])

    def test_month_end_31st_skips_short_months(self) -> None:
        got = next_fire_times("0 0 31 * *", dt(2026, 2, 1), 2)
        self.assertEqual(got, [dt(2026, 3, 31, 0, 0), dt(2026, 5, 31, 0, 0)])

    def test_named_weekday(self) -> None:
        # 2026-01-01 is a Thursday, so the first Monday is 2026-01-05.
        got = next_fire_times("0 9 * * mon", dt(2026, 1, 1), 2)
        self.assertEqual(got, [dt(2026, 1, 5, 9, 0), dt(2026, 1, 12, 9, 0)])

    def test_sunday_seven_matches_sunday(self) -> None:
        got = next_fire_times("0 0 * * 7", dt(2026, 1, 1), 1)
        self.assertEqual(got, [dt(2026, 1, 4, 0, 0)])

    def test_dom_dow_union_when_both_restricted(self) -> None:
        # Fridays are Jan 2 and Jan 9 2026; the 13th is a Tuesday.
        got = next_fire_times("0 0 13 * fri", dt(2026, 1, 1), 3)
        self.assertEqual(got, [dt(2026, 1, 2, 0, 0), dt(2026, 1, 9, 0, 0), dt(2026, 1, 13, 0, 0)])

    def test_dow_only_when_dom_is_star(self) -> None:
        got = next_fire_times("0 0 * * fri", dt(2026, 1, 1), 1)
        self.assertEqual(got, [dt(2026, 1, 2, 0, 0)])

    def test_unsatisfiable_raises(self) -> None:
        with self.assertRaises(CronParseError):
            next_fire_times("0 0 31 2 *", dt(2026, 1, 1), 1)


class TestScheduleVerifier(unittest.TestCase):
    def test_concurrency_peak_detected(self) -> None:
        jobs = [
            {"name": "a", "cron": "0 * * * *", "duration_minutes": 30},
            {"name": "b", "cron": "0 * * * *", "duration_minutes": 30},
        ]
        report = verify_schedule(jobs, [], dt(2026, 1, 1), dt(2026, 1, 1, 2))
        self.assertEqual(report.peak.concurrency, 2)
        self.assertEqual(report.peak.at, dt(2026, 1, 1, 0, 0))
        self.assertEqual(len(report.runs), 4)
        self.assertTrue(report.ok)

    def test_touching_runs_do_not_overlap(self) -> None:
        jobs = [
            {"name": "a", "cron": "0 0 * * *", "duration_minutes": 60},
            {"name": "b", "cron": "0 1 * * *", "duration_minutes": 60},
        ]
        report = verify_schedule(jobs, [], dt(2026, 1, 1), dt(2026, 1, 2))
        self.assertEqual(report.peak.concurrency, 1)

    def test_no_jobs_gives_zero_peak(self) -> None:
        report = verify_schedule([], [], dt(2026, 1, 1), dt(2026, 1, 2))
        self.assertEqual(report.peak.concurrency, 0)
        self.assertIsNone(report.peak.at)
        self.assertEqual(report.runs, ())

    def test_maintenance_collision(self) -> None:
        jobs = [{"name": "backup", "cron": "0 2 * * *", "duration_minutes": 30}]
        windows = [{"name": "freeze", "start": dt(2026, 1, 1, 2, 15), "end": dt(2026, 1, 1, 3, 0)}]
        report = verify_schedule(jobs, windows, dt(2026, 1, 1), dt(2026, 1, 2))
        self.assertEqual(len(report.collisions), 1)
        collision = report.collisions[0]
        self.assertEqual((collision.job, collision.window), ("backup", "freeze"))
        self.assertEqual(collision.run_start, dt(2026, 1, 1, 2, 0))
        self.assertFalse(report.ok)

    def test_window_touching_run_end_is_not_a_collision(self) -> None:
        jobs = [{"name": "backup", "cron": "0 2 * * *", "duration_minutes": 30}]
        windows = [{"name": "later", "start": dt(2026, 1, 1, 2, 30), "end": dt(2026, 1, 1, 3, 0)}]
        report = verify_schedule(jobs, windows, dt(2026, 1, 1), dt(2026, 1, 2))
        self.assertEqual(report.collisions, ())
        self.assertTrue(report.ok)

    def test_min_gap_violation(self) -> None:
        jobs = [{"name": "poll", "cron": "*/10 * * * *", "min_gap_minutes": 15}]
        report = verify_schedule(jobs, [], dt(2026, 1, 1), dt(2026, 1, 1, 0, 30))
        self.assertEqual(len(report.gap_violations), 2)
        first = report.gap_violations[0]
        self.assertEqual((first.first, first.second), (dt(2026, 1, 1, 0, 0), dt(2026, 1, 1, 0, 10)))
        self.assertEqual((first.gap_minutes, first.min_gap_minutes), (10, 15))

    def test_gap_exactly_at_minimum_is_ok(self) -> None:
        jobs = [{"name": "poll", "cron": "*/10 * * * *", "min_gap_minutes": 10}]
        report = verify_schedule(jobs, [], dt(2026, 1, 1), dt(2026, 1, 1, 0, 30))
        self.assertEqual(report.gap_violations, ())

    def test_aware_window_bounds(self) -> None:
        jobs = [{"name": "a", "cron": "0 12 * * *"}]
        start = datetime(2026, 1, 1, 13, 0, tzinfo=timezone(timedelta(hours=1)))
        end = datetime(2026, 1, 2, 14, 0, tzinfo=timezone(timedelta(hours=1)))
        report = verify_schedule(jobs, [], start, end)
        self.assertEqual(
            [r.start for r in report.runs], [dt(2026, 1, 1, 12, 0), dt(2026, 1, 2, 12, 0)]
        )

    def test_rejects_bad_inputs(self) -> None:
        start, end = dt(2026, 1, 1), dt(2026, 1, 2)
        cases = [
            ([{"name": "", "cron": "0 * * * *"}], [], start, end),
            ([{"name": "a", "cron": "bogus"}], [], start, end),
            ([{"name": "a", "cron": "0 * * * *"}, {"name": "a", "cron": "0 * * * *"}], [], start, end),
            ([{"name": "a", "cron": "0 * * * *", "duration_minutes": 0}], [], start, end),
            ([{"name": "a", "cron": "0 * * * *", "min_gap_minutes": -1}], [], start, end),
            ([], [{"name": "w", "start": dt(2026, 1, 1, 5), "end": dt(2026, 1, 1, 4)}], start, end),
            ([], [], end, start),
        ]
        for jobs, windows, s, e in cases:
            with self.subTest(jobs=jobs, windows=windows):
                with self.assertRaises(ScheduleVerificationError):
                    verify_schedule(jobs, windows, s, e)


if __name__ == "__main__":
    unittest.main()
