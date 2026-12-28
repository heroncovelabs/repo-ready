import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_037 import (
    MAX_WINDOW_MINUTES,
    compute_cron_window,
    parse_cron,
)

UTC = timezone.utc


def dt(hour: int, minute: int = 0, day: int = 1) -> datetime:
    return datetime(2024, 1, day, hour, minute, tzinfo=UTC)


class TestParseCron(unittest.TestCase):
    def test_wildcards(self) -> None:
        sched = parse_cron("* * * * *")
        self.assertEqual(len(sched.minutes), 60)
        self.assertEqual(len(sched.hours), 24)
        self.assertEqual(sched.days_of_week, frozenset(range(7)))
        self.assertFalse(sched.dom_restricted)
        self.assertFalse(sched.dow_restricted)

    def test_single_range_step_and_list(self) -> None:
        sched = parse_cron("*/15 9-11 1,15 6 1-5")
        self.assertEqual(sched.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(sched.hours, frozenset({9, 10, 11}))
        self.assertEqual(sched.days_of_month, frozenset({1, 15}))
        self.assertEqual(sched.months, frozenset({6}))
        self.assertEqual(sched.days_of_week, frozenset({1, 2, 3, 4, 5}))
        self.assertTrue(sched.dom_restricted)
        self.assertTrue(sched.dow_restricted)

    def test_range_with_step(self) -> None:
        self.assertEqual(parse_cron("1-10/3 * * * *").minutes, frozenset({1, 4, 7, 10}))

    def test_sunday_seven_maps_to_zero(self) -> None:
        self.assertEqual(parse_cron("0 0 * * 7").days_of_week, frozenset({0}))
        self.assertEqual(parse_cron("0 0 * * 0,7").days_of_week, frozenset({0}))

    def test_expression_is_normalised(self) -> None:
        self.assertEqual(parse_cron("  0   12 * *  1 ").expression, "0 12 * * 1")

    def test_rejects_wrong_field_count(self) -> None:
        for expr in ("", "* * * *", "* * * * * *"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                parse_cron(expr)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron(None)  # type: ignore[arg-type]

    def test_rejects_out_of_range_values(self) -> None:
        for expr in ("60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *", "* * * 13 *", "* * * * 8"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                parse_cron(expr)

    def test_rejects_malformed_tokens(self) -> None:
        for expr in (
            "a * * * *",
            "-1 * * * *",
            "1- * * * *",
            "5-1 * * * *",
            "*/0 * * * *",
            "*/x * * * *",
            "5/10 * * * *",
            "1,,2 * * * *",
            "1,* * * * *",
        ):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                parse_cron(expr)

    def test_one_bad_item_in_list_rejects_whole_field(self) -> None:
        with self.assertRaises(ValueError):
            parse_cron("1,x * * * *")
        with self.assertRaises(ValueError):
            parse_cron("0 0 * * 1,8")

    def test_first_and_last_field_values_are_accepted(self) -> None:
        sched = parse_cron("0 23 31 12 6")
        self.assertEqual(sched.minutes, frozenset({0}))
        self.assertEqual(sched.hours, frozenset({23}))
        self.assertEqual(sched.days_of_month, frozenset({31}))
        self.assertEqual(sched.months, frozenset({12}))
        self.assertEqual(sched.days_of_week, frozenset({6}))

    def test_schedule_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cron("* * * * *").expression = "x"  # type: ignore[misc]


class TestMatches(unittest.TestCase):
    def test_dom_or_dow_when_both_restricted(self) -> None:
        # 2024-01-01 is a Monday; 2024-01-15 is the 15th (also a Monday).
        sched = parse_cron("0 0 1 * 5")  # day 1 OR Friday
        self.assertTrue(sched.matches(datetime(2024, 1, 1, 0, 0, tzinfo=UTC)))  # 1st, Monday
        self.assertTrue(sched.matches(datetime(2024, 1, 5, 0, 0, tzinfo=UTC)))  # Friday
        self.assertFalse(sched.matches(datetime(2024, 1, 2, 0, 0, tzinfo=UTC)))  # Tuesday

    def test_dom_only_when_dow_wildcard(self) -> None:
        sched = parse_cron("0 0 15 * *")
        self.assertTrue(sched.matches(datetime(2024, 1, 15, 0, 0, tzinfo=UTC)))
        self.assertFalse(sched.matches(datetime(2024, 1, 14, 0, 0, tzinfo=UTC)))

    def test_sunday_matches_zero_and_seven(self) -> None:
        sunday = datetime(2024, 1, 7, 0, 0, tzinfo=UTC)  # Sunday
        self.assertTrue(parse_cron("0 0 * * 0").matches(sunday))
        self.assertTrue(parse_cron("0 0 * * 7").matches(sunday))


class TestComputeCronWindow(unittest.TestCase):
    def test_hourly_vs_half_hourly(self) -> None:
        result = compute_cron_window(
            "0 * * * *", "*/30 * * * *", start=dt(0), end=dt(2)
        )
        self.assertEqual(result.minutes_evaluated, 120)
        self.assertEqual(result.firings_a, 2)  # 00:00, 01:00
        self.assertEqual(result.firings_b, 4)  # 00:00, 00:30, 01:00, 01:30
        self.assertEqual(result.overlap_minutes, 2)
        self.assertEqual(
            result.overlap_windows,
            ((dt(0, 0), dt(0, 1)), (dt(1, 0), dt(1, 1))),
        )

    def test_contiguous_overlap_is_merged(self) -> None:
        # Both fire every minute during 09:00-09:04 inclusive -> one window.
        result = compute_cron_window(
            "* 9 * * *", "0-4 9 * * *", start=dt(8), end=dt(10)
        )
        self.assertEqual(result.overlap_minutes, 5)
        self.assertEqual(result.overlap_windows, ((dt(9, 0), dt(9, 5)),))

    def test_disjoint_schedules_have_no_overlap(self) -> None:
        result = compute_cron_window("0 1 * * *", "0 2 * * *", start=dt(0), end=dt(23))
        self.assertEqual(result.firings_a, 1)
        self.assertEqual(result.firings_b, 1)
        self.assertEqual(result.overlap_minutes, 0)
        self.assertEqual(result.overlap_windows, ())

    def test_window_open_at_end_is_closed_at_end(self) -> None:
        result = compute_cron_window("* * * * *", "* * * * *", start=dt(0), end=dt(0, 3))
        self.assertEqual(result.overlap_windows, ((dt(0, 0), dt(0, 3)),))
        self.assertEqual(result.overlap_minutes, 3)

    def test_end_is_exclusive(self) -> None:
        # The 01:00 firing lies exactly at `end`, so it must not be counted.
        result = compute_cron_window("0 1 * * *", "0 1 * * *", start=dt(0), end=dt(1))
        self.assertEqual(result.firings_a, 0)
        self.assertEqual(result.overlap_windows, ())

    def test_single_minute_interval(self) -> None:
        result = compute_cron_window("0 0 * * *", "0 0 * * *", start=dt(0), end=dt(0, 1))
        self.assertEqual(result.minutes_evaluated, 1)
        self.assertEqual(result.firings_a, 1)
        self.assertEqual(result.overlap_windows, ((dt(0, 0), dt(0, 1)),))

    def test_seconds_are_truncated(self) -> None:
        start = datetime(2024, 1, 1, 0, 0, 30, tzinfo=UTC)
        end = datetime(2024, 1, 1, 0, 5, 59, tzinfo=UTC)
        result = compute_cron_window("* * * * *", "* * * * *", start=start, end=end)
        self.assertEqual(result.start, dt(0, 0))
        self.assertEqual(result.end, dt(0, 5))
        self.assertEqual(result.minutes_evaluated, 5)

    def test_utc_offset_zero_with_other_tzinfo_is_accepted(self) -> None:
        zero_named = timezone(timedelta(0), "GMT")
        start = datetime(2024, 1, 1, 0, 0, tzinfo=zero_named)
        result = compute_cron_window("0 0 * * *", "0 0 * * *", start=start, end=dt(1))
        self.assertEqual(result.start, dt(0))
        self.assertEqual(result.firings_a, 1)

    def test_deterministic_result(self) -> None:
        args = ("*/7 * * * *", "*/11 * * * *")
        first = compute_cron_window(*args, start=dt(0), end=dt(6))
        second = compute_cron_window(*args, start=dt(0), end=dt(6))
        self.assertEqual(first, second)

    def test_valid_call_works_after_refused_call(self) -> None:
        with self.assertRaises(ValueError):
            compute_cron_window("bad", "* * * * *", start=dt(0), end=dt(1))
        result = compute_cron_window("0 0 * * *", "0 0 * * *", start=dt(0), end=dt(1))
        self.assertEqual(result.firings_a, 1)
        self.assertEqual(result.overlap_minutes, 1)

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            compute_cron_window("* * * * *", "* * * * *", start=datetime(2024, 1, 1), end=dt(1))

    def test_rejects_non_utc_offset(self) -> None:
        bad = datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=1)))
        with self.assertRaises(ValueError):
            compute_cron_window("* * * * *", "* * * * *", start=bad, end=dt(1))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaises(ValueError):
            compute_cron_window("* * * * *", "* * * * *", start="2024-01-01", end=dt(1))  # type: ignore[arg-type]

    def test_rejects_empty_or_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            compute_cron_window("* * * * *", "* * * * *", start=dt(1), end=dt(1))
        with self.assertRaises(ValueError):
            compute_cron_window("* * * * *", "* * * * *", start=dt(2), end=dt(1))

    def test_rejects_interval_over_limit(self) -> None:
        end = dt(0) + timedelta(minutes=MAX_WINDOW_MINUTES + 1)
        with self.assertRaises(ValueError):
            compute_cron_window("* * * * *", "* * * * *", start=dt(0), end=end)

    def test_accepts_interval_at_limit(self) -> None:
        end = dt(0) + timedelta(minutes=MAX_WINDOW_MINUTES)
        result = compute_cron_window("0 0 1 1 *", "0 0 1 1 *", start=dt(0), end=end)
        self.assertEqual(result.minutes_evaluated, MAX_WINDOW_MINUTES)

    def test_rejects_malformed_schedule(self) -> None:
        with self.assertRaises(ValueError):
            compute_cron_window("bad", "* * * * *", start=dt(0), end=dt(1))
        with self.assertRaises(ValueError):
            compute_cron_window("* * * * *", "61 * * * *", start=dt(0), end=dt(1))


if __name__ == "__main__":
    unittest.main()
