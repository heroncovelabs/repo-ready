import unittest
from decimal import Decimal

from repo_ready.d28b_sla_window_136 import (
    BreachWindow,
    RollingUptime,
    StatusEvent,
    breach_windows,
    downtime_budget_seconds,
    downtime_seconds,
    rolling_uptime,
    uptime_percentage,
)


def up(ts: int) -> StatusEvent:
    return StatusEvent(ts, "up")


def down(ts: int) -> StatusEvent:
    return StatusEvent(ts, "down")


# Timeline: up [0,100), down [100,150), up [150,400).
TIMELINE = [up(0), down(100), up(150)]


class TestStatusEvent(unittest.TestCase):
    def test_valid_event_is_frozen(self) -> None:
        ev = StatusEvent(5, "up")
        self.assertEqual((ev.timestamp, ev.status), (5, "up"))
        with self.assertRaises(AttributeError):
            ev.timestamp = 6  # type: ignore[misc]

    def test_negative_timestamp_is_allowed(self) -> None:
        self.assertEqual(StatusEvent(-10, "down").timestamp, -10)

    def test_timestamp_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            StatusEvent(1.0, "up")  # type: ignore[arg-type]

    def test_timestamp_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            StatusEvent(True, "up")  # type: ignore[arg-type]

    def test_timestamp_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            StatusEvent("10", "up")  # type: ignore[arg-type]

    def test_status_must_be_known_value(self) -> None:
        with self.assertRaises(ValueError):
            StatusEvent(1, "degraded")  # type: ignore[arg-type]

    def test_status_rejects_non_string(self) -> None:
        with self.assertRaises(ValueError):
            StatusEvent(1, None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            StatusEvent(1, ["up"])  # type: ignore[arg-type]

    def test_status_is_case_sensitive(self) -> None:
        with self.assertRaises(ValueError):
            StatusEvent(1, "UP")  # type: ignore[arg-type]


class TestUptimePercentage(unittest.TestCase):
    def test_full_uptime(self) -> None:
        self.assertEqual(uptime_percentage([up(0)], 0, 500), Decimal("100.0000"))

    def test_full_downtime(self) -> None:
        self.assertEqual(uptime_percentage([down(0)], 0, 500), Decimal("0.0000"))

    def test_mixed_window(self) -> None:
        # 100 + 250 up seconds out of 400.
        self.assertEqual(uptime_percentage(TIMELINE, 0, 400), Decimal("87.5000"))

    def test_window_inside_outage(self) -> None:
        self.assertEqual(uptime_percentage(TIMELINE, 110, 140), Decimal("0.0000"))

    def test_window_starting_at_event_boundary(self) -> None:
        self.assertEqual(uptime_percentage(TIMELINE, 100, 150), Decimal("0.0000"))

    def test_window_ending_exactly_at_event(self) -> None:
        self.assertEqual(uptime_percentage(TIMELINE, 0, 100), Decimal("100.0000"))

    def test_events_after_window_are_ignored(self) -> None:
        self.assertEqual(uptime_percentage(TIMELINE, 0, 50), Decimal("100.0000"))

    def test_rounds_half_up_to_four_places(self) -> None:
        # 2 up of 3 seconds -> 66.6666..., 1 up of 3 -> 33.3333...
        self.assertEqual(uptime_percentage([up(0), down(2)], 0, 3), Decimal("66.6667"))
        self.assertEqual(uptime_percentage([down(0), up(2)], 0, 3), Decimal("33.3333"))

    def test_unsorted_events_are_ordered_by_timestamp(self) -> None:
        shuffled = [up(150), up(0), down(100)]
        self.assertEqual(uptime_percentage(shuffled, 0, 400), Decimal("87.5000"))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(uptime_percentage(iter(TIMELINE), 0, 400), Decimal("87.5000"))

    def test_window_before_first_event_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            uptime_percentage([up(10)], 0, 20)

    def test_empty_events_rejected(self) -> None:
        with self.assertRaises(ValueError):
            uptime_percentage([], 0, 10)

    def test_non_iterable_events_rejected(self) -> None:
        with self.assertRaises(TypeError):
            uptime_percentage(None, 0, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            uptime_percentage(5, 0, 10)  # type: ignore[arg-type]

    def test_string_events_rejected(self) -> None:
        with self.assertRaises(TypeError):
            uptime_percentage("up", 0, 10)  # type: ignore[arg-type]

    def test_non_event_items_rejected(self) -> None:
        with self.assertRaises(TypeError):
            uptime_percentage([("up", 0)], 0, 10)  # type: ignore[list-item]

    def test_nested_list_item_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            uptime_percentage([[up(0)]], 0, 10)  # type: ignore[list-item]

    def test_duplicate_timestamps_rejected(self) -> None:
        with self.assertRaises(ValueError):
            uptime_percentage([up(0), down(0)], 0, 10)

    def test_window_start_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            uptime_percentage(TIMELINE, 0.0, 10)  # type: ignore[arg-type]

    def test_window_end_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            uptime_percentage(TIMELINE, 0, "10")  # type: ignore[arg-type]

    def test_window_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            uptime_percentage(TIMELINE, False, 10)  # type: ignore[arg-type]

    def test_empty_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            uptime_percentage(TIMELINE, 50, 50)

    def test_inverted_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            uptime_percentage(TIMELINE, 50, 10)

    def test_huge_integer_bounds_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(
            uptime_percentage([up(big)], big, big + 10**20), Decimal("100.0000")
        )


class TestDowntimeSeconds(unittest.TestCase):
    def test_counts_down_seconds(self) -> None:
        self.assertEqual(downtime_seconds(TIMELINE, 0, 400), 50)

    def test_zero_when_always_up(self) -> None:
        self.assertEqual(downtime_seconds([up(0)], 0, 400), 0)

    def test_partial_overlap_with_outage(self) -> None:
        self.assertEqual(downtime_seconds(TIMELINE, 120, 130), 10)

    def test_validates_window(self) -> None:
        with self.assertRaises(ValueError):
            downtime_seconds(TIMELINE, 10, 10)
        with self.assertRaises(TypeError):
            downtime_seconds(TIMELINE, 0, None)  # type: ignore[arg-type]


class TestDowntimeBudget(unittest.TestCase):
    def test_three_nines_over_30_days(self) -> None:
        period = 30 * 24 * 3600
        self.assertEqual(
            downtime_budget_seconds(Decimal("99.9"), period), Decimal("2592")
        )

    def test_int_target(self) -> None:
        self.assertEqual(downtime_budget_seconds(99, 1000), Decimal("10"))

    def test_hundred_percent_has_zero_budget(self) -> None:
        self.assertEqual(downtime_budget_seconds(100, 1000), Decimal("0"))

    def test_zero_percent_budget_is_whole_period(self) -> None:
        self.assertEqual(downtime_budget_seconds(0, 1000), Decimal("1000"))

    def test_target_must_be_in_range(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(-1, 10)
        with self.assertRaises(ValueError):
            downtime_budget_seconds(Decimal("101"), 10)

    def test_target_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(Decimal("NaN"), 10)

    def test_target_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(99.9, 10)  # type: ignore[arg-type]

    def test_target_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds("99", 10)  # type: ignore[arg-type]

    def test_target_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(True, 10)  # type: ignore[arg-type]

    def test_period_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            downtime_budget_seconds(99, 0)
        with self.assertRaises(ValueError):
            downtime_budget_seconds(99, -5)

    def test_period_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            downtime_budget_seconds(99, 10.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            downtime_budget_seconds(99, True)  # type: ignore[arg-type]


class TestRollingUptime(unittest.TestCase):
    def test_windows_step_across_range(self) -> None:
        result = rolling_uptime([up(0)], 0, 100, 40, 20)
        self.assertEqual(
            result,
            [
                RollingUptime(0, 40, Decimal("100.0000")),
                RollingUptime(20, 60, Decimal("100.0000")),
                RollingUptime(40, 80, Decimal("100.0000")),
                RollingUptime(60, 100, Decimal("100.0000")),
            ],
        )

    def test_last_partial_window_is_dropped(self) -> None:
        result = rolling_uptime([up(0)], 0, 100, 30, 30)
        self.assertEqual([(r.start, r.end) for r in result], [(0, 30), (30, 60), (60, 90)])

    def test_window_equal_to_range(self) -> None:
        result = rolling_uptime(TIMELINE, 0, 400, 400, 1)
        self.assertEqual(result, [RollingUptime(0, 400, Decimal("87.5000"))])

    def test_values_follow_outage(self) -> None:
        result = rolling_uptime(TIMELINE, 0, 200, 50, 50)
        self.assertEqual(
            [r.uptime_pct for r in result],
            [Decimal("100.0000"), Decimal("100.0000"), Decimal("0.0000"), Decimal("100.0000")],
        )

    def test_window_size_too_large(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime(TIMELINE, 0, 100, 101, 1)

    def test_window_size_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime(TIMELINE, 0, 100, 0, 1)
        with self.assertRaises(ValueError):
            rolling_uptime(TIMELINE, 0, 100, -1, 1)

    def test_step_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime(TIMELINE, 0, 100, 10, 0)

    def test_size_and_step_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            rolling_uptime(TIMELINE, 0, 100, 10.0, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rolling_uptime(TIMELINE, 0, 100, 10, "1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rolling_uptime(TIMELINE, 0, 100, 10, True)  # type: ignore[arg-type]

    def test_window_before_first_event_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime([up(10)], 0, 100, 10, 10)

    def test_empty_events_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rolling_uptime([], 0, 100, 10, 10)


class TestBreachWindows(unittest.TestCase):
    def test_no_breach_when_always_above_target(self) -> None:
        self.assertEqual(breach_windows([up(0)], 0, 100, 99, 10, 10), [])

    def test_single_breach_run(self) -> None:
        # Windows of 50s stepping 50s over 0..200: 100%, 100%, 0%, 100%.
        result = breach_windows(TIMELINE, 0, 200, 60, 50, 50)
        self.assertEqual(result, [BreachWindow(100, 150, Decimal("0.0000"))])

    def test_worst_uptime_is_minimum_of_run(self) -> None:
        # Windows of 100 stepping 25 over 0..200 with down [100,130):
        # 100%, 75%, 70%, 70%, 70%. Target 80 -> starts 25..100 breach and merge.
        events = [up(0), down(100), up(130)]
        result = breach_windows(events, 0, 200, 80, 100, 25)
        self.assertEqual(result, [BreachWindow(25, 200, Decimal("70.0000"))])

    def test_separate_runs_are_not_merged(self) -> None:
        events = [up(0), down(10), up(20), down(60), up(70)]
        # Blocks of 10s: down at [10,20) and [60,70) form two separate runs.
        result = breach_windows(events, 0, 100, 50, 10, 10)
        self.assertEqual(
            result,
            [
                BreachWindow(10, 20, Decimal("0.0000")),
                BreachWindow(60, 70, Decimal("0.0000")),
            ],
        )

    def test_exact_target_is_not_a_breach(self) -> None:
        # 50% uptime exactly meets a 50% target.
        events = [up(0), down(50)]
        self.assertEqual(breach_windows(events, 0, 100, 50, 100, 100), [])

    def test_just_below_target_is_a_breach(self) -> None:
        # 49 up of 100 is below a 50 target, even though rounding would show 49.0000.
        events = [up(0), down(49)]
        result = breach_windows(events, 0, 100, 50, 100, 100)
        self.assertEqual(result, [BreachWindow(0, 100, Decimal("49.0000"))])

    def test_breach_run_at_end_of_range_is_emitted(self) -> None:
        events = [up(0), down(90)]
        result = breach_windows(events, 0, 100, 99, 10, 10)
        self.assertEqual(result, [BreachWindow(90, 100, Decimal("0.0000"))])

    def test_target_zero_never_breaches(self) -> None:
        self.assertEqual(breach_windows([down(0)], 0, 100, 0, 10, 10), [])

    def test_target_hundred_breaches_any_downtime(self) -> None:
        result = breach_windows(TIMELINE, 0, 200, 100, 50, 50)
        self.assertEqual(result, [BreachWindow(100, 150, Decimal("0.0000"))])

    def test_target_accepts_decimal(self) -> None:
        events = [up(0), down(50)]
        self.assertEqual(breach_windows(events, 0, 100, Decimal("50.0"), 100, 100), [])

    def test_target_out_of_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            breach_windows(TIMELINE, 0, 100, 101, 10, 10)
        with self.assertRaises(ValueError):
            breach_windows(TIMELINE, 0, 100, -1, 10, 10)
        with self.assertRaises(TypeError):
            breach_windows(TIMELINE, 0, 100, 99.5, 10, 10)  # type: ignore[arg-type]

    def test_target_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            breach_windows(TIMELINE, 0, 100, "99", 10, 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            breach_windows(TIMELINE, 0, 100, None, 10, 10)  # type: ignore[arg-type]

    def test_invalid_window_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            breach_windows(TIMELINE, 0, 100, 99, 0, 10)
        with self.assertRaises(ValueError):
            breach_windows(TIMELINE, 0, 100, 99, 200, 10)

    def test_invalid_step_rejected(self) -> None:
        with self.assertRaises(ValueError):
            breach_windows(TIMELINE, 0, 100, 99, 10, 0)

    def test_invalid_events_rejected(self) -> None:
        with self.assertRaises(ValueError):
            breach_windows([], 0, 100, 99, 10, 10)
        with self.assertRaises(TypeError):
            breach_windows([None], 0, 100, 99, 10, 10)  # type: ignore[list-item]

    def test_results_are_deterministic_regardless_of_event_order(self) -> None:
        events = [down(60), up(70), up(0), down(10), up(20)]
        forward = breach_windows(sorted(events, key=lambda e: e.timestamp), 0, 100, 50, 10, 10)
        self.assertEqual(breach_windows(events, 0, 100, 50, 10, 10), forward)


if __name__ == "__main__":
    unittest.main()
