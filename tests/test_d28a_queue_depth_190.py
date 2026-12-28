import dataclasses
import unittest

from repo_ready.d28a_queue_depth_190 import (
    QueueDepthError,
    QueueTier,
    SimulationReport,
    TierReport,
    estimate_drain_ticks,
    parse_tier,
    simulate,
)


def tier(name: str, depth: int, weight: int = 1, capacity: int = 100) -> QueueTier:
    return QueueTier(name=name, depth=depth, weight=weight, capacity=capacity)


def by_name(report: SimulationReport) -> dict[str, TierReport]:
    return {t.name: t for t in report.tiers}


class TestQueueTierValidation(unittest.TestCase):
    def test_valid_tier_fields(self) -> None:
        t = QueueTier(name="high", depth=3, weight=5, capacity=10)
        self.assertEqual((t.name, t.depth, t.weight, t.capacity), ("high", 3, 5, 10))

    def test_depth_zero_is_allowed(self) -> None:
        self.assertEqual(tier("a", 0).depth, 0)

    def test_depth_equal_to_capacity_is_allowed(self) -> None:
        self.assertEqual(QueueTier("a", 10, 1, 10).depth, 10)

    def test_depth_above_capacity_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "exceeds capacity"):
            QueueTier("a", 11, 1, 10)

    def test_negative_depth_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "depth must be >= 0"):
            QueueTier("a", -1, 1, 10)

    def test_zero_weight_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "weight must be >= 1"):
            QueueTier("a", 0, 0, 10)

    def test_zero_capacity_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "capacity must be >= 1"):
            QueueTier("a", 0, 1, 0)

    def test_float_depth_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "depth must be an int, got float"):
            QueueTier("a", 1.0, 1, 10)  # type: ignore[arg-type]

    def test_bool_weight_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "weight must be an int, got bool"):
            QueueTier("a", 0, True, 10)  # type: ignore[arg-type]

    def test_empty_name_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "non-empty"):
            QueueTier("  ", 0, 1, 10)

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "must be a str"):
            QueueTier(7, 0, 1, 10)  # type: ignore[arg-type]

    def test_tier_is_frozen(self) -> None:
        t = tier("a", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            t.depth = 2  # type: ignore[misc]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))


class TestParseTier(unittest.TestCase):
    def test_parses_mapping(self) -> None:
        self.assertEqual(
            parse_tier({"name": "b", "depth": 2, "weight": 3, "capacity": 4}),
            QueueTier("b", 2, 3, 4),
        )

    def test_missing_keys_reported_sorted(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "missing keys: capacity, weight"):
            parse_tier({"name": "b", "depth": 2})

    def test_unknown_keys_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "unknown keys: extra"):
            parse_tier({"name": "b", "depth": 0, "weight": 1, "capacity": 1, "extra": 1})

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "must be a mapping, got list"):
            parse_tier(["b", 0, 1, 1])  # type: ignore[arg-type]

    def test_invalid_value_still_validated(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "weight must be >= 1"):
            parse_tier({"name": "b", "depth": 0, "weight": 0, "capacity": 1})


class TestEstimateDrainTicks(unittest.TestCase):
    def test_empty_queue_is_zero(self) -> None:
        self.assertEqual(estimate_drain_ticks(0, 0), 0)

    def test_exact_division(self) -> None:
        self.assertEqual(estimate_drain_ticks(10, 2, 1), 5)

    def test_rounds_up(self) -> None:
        self.assertEqual(estimate_drain_ticks(11, 2, 1), 6)

    def test_rate_multiplies_capacity(self) -> None:
        self.assertEqual(estimate_drain_ticks(10, 1, 4), 3)

    def test_single_item_single_worker(self) -> None:
        self.assertEqual(estimate_drain_ticks(1, 1), 1)

    def test_pending_work_without_workers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "zero workers"):
            estimate_drain_ticks(1, 0)

    def test_negative_depth_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "depth must be >= 0"):
            estimate_drain_ticks(-1, 1)

    def test_negative_workers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "workers must be >= 0"):
            estimate_drain_ticks(1, -1)

    def test_zero_rate_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "rate must be >= 1"):
            estimate_drain_ticks(1, 1, 0)

    def test_bool_workers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "workers must be an int"):
            estimate_drain_ticks(1, True)  # type: ignore[arg-type]


class TestSimulateInputValidation(unittest.TestCase):
    def test_non_sequence_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "must be a sequence"):
            simulate(None, 1)  # type: ignore[arg-type]

    def test_string_rejected_as_tiers(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "must be a sequence"):
            simulate("abc", 1)  # type: ignore[arg-type]

    def test_non_tier_record_rejected_with_index(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, r"tiers\[1\] must be a QueueTier, got dict"):
            simulate([tier("a", 1), {"name": "b"}], 1)  # type: ignore[list-item]

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "duplicate tier names: a"):
            simulate([tier("a", 1), tier("a", 2)], 1)

    def test_negative_workers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "workers must be >= 0"):
            simulate([tier("a", 1)], -1)

    def test_float_workers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "workers must be an int, got float"):
            simulate([tier("a", 1)], 1.5)  # type: ignore[arg-type]

    def test_zero_rate_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "rate must be >= 1"):
            simulate([tier("a", 1)], 1, rate=0)

    def test_zero_starvation_threshold_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "starvation_threshold must be >= 1"):
            simulate([tier("a", 1)], 1, starvation_threshold=0)

    def test_zero_max_ticks_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "max_ticks must be >= 1"):
            simulate([tier("a", 1)], 1, max_ticks=0)


class TestSimulateEdgeCases(unittest.TestCase):
    def test_no_tiers_is_drained_immediately(self) -> None:
        report = simulate([], 4)
        self.assertEqual(report.tiers, ())
        self.assertEqual(report.total_ticks, 0)
        self.assertTrue(report.drained)
        self.assertEqual(report.starved_tiers, ())

    def test_all_empty_tiers_finish_at_tick_zero(self) -> None:
        report = simulate([tier("a", 0), tier("b", 0)], 2)
        self.assertEqual(report.total_ticks, 0)
        self.assertTrue(report.drained)
        for t in report.tiers:
            self.assertEqual(t.drain_tick, 0)
            self.assertEqual(t.processed, 0)

    def test_zero_workers_with_work_never_drains(self) -> None:
        report = simulate([tier("a", 5)], 0, starvation_threshold=2, max_ticks=7)
        self.assertFalse(report.drained)
        self.assertEqual(report.total_ticks, 7)
        only = report.tiers[0]
        self.assertIsNone(only.drain_tick)
        self.assertEqual(only.remaining, 5)
        self.assertEqual(only.max_wait_ticks, 7)
        self.assertTrue(only.starved)
        self.assertEqual(report.starved_tiers, ("a",))

    def test_max_ticks_caps_simulation(self) -> None:
        report = simulate([tier("a", 100)], 1, max_ticks=10)
        self.assertFalse(report.drained)
        self.assertEqual(report.total_ticks, 10)
        self.assertEqual(report.tiers[0].processed, 10)
        self.assertEqual(report.tiers[0].remaining, 90)

    def test_max_ticks_exact_finish_is_drained(self) -> None:
        report = simulate([tier("a", 4)], 1, max_ticks=4)
        self.assertTrue(report.drained)
        self.assertEqual(report.tiers[0].drain_tick, 4)

    def test_boundary_one_item_one_worker(self) -> None:
        report = simulate([tier("a", 1)], 1)
        self.assertEqual(report.total_ticks, 1)
        self.assertEqual(report.tiers[0].drain_tick, 1)

    def test_capacity_boundary_depth_drains(self) -> None:
        report = simulate([QueueTier("a", 50, 1, 50)], 5)
        self.assertEqual(report.tiers[0].drain_tick, 10)

    def test_rate_drains_faster(self) -> None:
        report = simulate([tier("a", 10)], 1, rate=5)
        self.assertEqual(report.tiers[0].drain_tick, 2)

    def test_rate_partial_last_tick(self) -> None:
        report = simulate([tier("a", 11)], 1, rate=5)
        self.assertEqual(report.tiers[0].drain_tick, 3)
        self.assertEqual(report.tiers[0].processed, 11)

    def test_no_starvation_when_workers_cover_all_tiers(self) -> None:
        report = simulate([tier("a", 4), tier("b", 4)], 2)
        self.assertEqual(report.starved_tiers, ())
        for t in report.tiers:
            self.assertEqual(t.max_wait_ticks, 0)
            self.assertFalse(t.starved)

    def test_starvation_threshold_boundary(self) -> None:
        # One worker, heavy tier wins every tick until it drains: light waits 4 ticks.
        tiers = [tier("heavy", 4, weight=10), tier("light", 1, weight=1)]
        report = simulate(tiers, 1, starvation_threshold=4)
        light = by_name(report)["light"]
        self.assertEqual(light.max_wait_ticks, 4)
        self.assertTrue(light.starved)

    def test_below_starvation_threshold_not_flagged(self) -> None:
        tiers = [tier("heavy", 4, weight=10), tier("light", 1, weight=1)]
        report = simulate(tiers, 1, starvation_threshold=5)
        light = by_name(report)["light"]
        self.assertEqual(light.max_wait_ticks, 4)
        self.assertFalse(light.starved)
        self.assertEqual(report.starved_tiers, ())

    def test_wait_run_measured_until_first_service(self) -> None:
        # One worker: "big" drains on tick 1, so "small" waits exactly one tick, then is served.
        tiers = [tier("big", 1, weight=10), tier("small", 3, weight=1)]
        report = simulate(tiers, 1, starvation_threshold=2)
        got = by_name(report)
        self.assertEqual(got["small"].max_wait_ticks, 1)
        self.assertEqual(got["small"].drain_tick, 4)
        self.assertFalse(got["small"].starved)


class TestSimulateAllocation(unittest.TestCase):
    def test_weights_split_workers_proportionally(self) -> None:
        # 3 workers, weights 2:1 -> 2 and 1 workers per tick.
        tiers = [tier("hi", 100, weight=2), tier("lo", 100, weight=1)]
        report = simulate(tiers, 3, max_ticks=1)
        got = by_name(report)
        self.assertEqual(got["hi"].processed, 2)
        self.assertEqual(got["lo"].processed, 1)

    def test_largest_remainder_tie_goes_to_heavier_tier(self) -> None:
        # 1 worker, weights 2:2:1 -> quotas 0.4,0.4,0.2 ; tie between equal fractions
        # is resolved by higher weight, then by name.
        tiers = [tier("c", 9, weight=1), tier("a", 9, weight=2), tier("b", 9, weight=2)]
        report = simulate(tiers, 1, max_ticks=1)
        got = by_name(report)
        self.assertEqual(got["a"].processed, 1)
        self.assertEqual(got["b"].processed, 0)
        self.assertEqual(got["c"].processed, 0)

    def test_equal_weight_tie_broken_by_name(self) -> None:
        tiers = [tier("b", 5), tier("a", 5)]
        report = simulate(tiers, 1, max_ticks=1)
        got = by_name(report)
        self.assertEqual(got["a"].processed, 1)
        self.assertEqual(got["b"].processed, 0)

    def test_unused_share_is_redistributed(self) -> None:
        # "small" needs only 1 worker; the other 3 must go to "big" instead of idling.
        tiers = [tier("big", 100, weight=1), tier("small", 1, weight=1)]
        report = simulate(tiers, 4, max_ticks=1)
        got = by_name(report)
        self.assertEqual(got["small"].processed, 1)
        self.assertEqual(got["big"].processed, 3)

    def test_no_worker_idles_while_work_remains(self) -> None:
        tiers = [tier("a", 2, weight=5), tier("b", 2, weight=1), tier("c", 50, weight=1)]
        report = simulate(tiers, 6, max_ticks=1)
        total = sum(t.processed for t in report.tiers)
        self.assertEqual(total, 6)

    def test_total_processed_equals_initial_when_drained(self) -> None:
        tiers = [tier("a", 7, weight=3), tier("b", 4, weight=1), tier("c", 0, weight=2)]
        report = simulate(tiers, 3)
        self.assertTrue(report.drained)
        self.assertEqual(sum(t.processed for t in report.tiers), 11)
        for t in report.tiers:
            self.assertEqual(t.processed, t.initial_depth)
            self.assertEqual(t.remaining, 0)


class TestSimulateOutput(unittest.TestCase):
    def test_tiers_ordered_by_weight_then_name(self) -> None:
        tiers = [tier("z", 1, 1), tier("m", 1, 5), tier("a", 1, 5), tier("b", 1, 2)]
        report = simulate(tiers, 4)
        self.assertEqual([t.name for t in report.tiers], ["a", "m", "b", "z"])

    def test_output_is_deterministic(self) -> None:
        tiers = [tier("x", 9, 3), tier("y", 4, 2), tier("w", 7, 1)]
        self.assertEqual(simulate(tiers, 2), simulate(list(reversed(tiers)), 2))

    def test_input_order_does_not_change_report(self) -> None:
        a = [tier("x", 9, 3), tier("y", 4, 2)]
        self.assertEqual(simulate(a, 2), simulate(list(reversed(a)), 2))

    def test_report_records_parameters(self) -> None:
        report = simulate([tier("a", 1)], 3, rate=2)
        self.assertEqual(report.workers, 3)
        self.assertEqual(report.rate, 2)

    def test_report_is_frozen(self) -> None:
        report = simulate([], 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.drained = False  # type: ignore[misc]

    def test_tier_report_fields_consistent(self) -> None:
        report = simulate([tier("a", 5, weight=2), tier("b", 3, weight=1)], 2)
        for t in report.tiers:
            self.assertEqual(t.processed + t.remaining, t.initial_depth)
            self.assertIsNotNone(t.drain_tick)
            self.assertLessEqual(t.drain_tick, report.total_ticks)

    def test_starved_tiers_listed_in_report_order(self) -> None:
        # "top" always gets the single worker, so only the light tiers starve.
        # Starved names come out in report order: low1 before low2 (name tie-break).
        tiers = [tier("low2", 5, weight=1), tier("low1", 5, weight=1), tier("top", 50, weight=9)]
        report = simulate(tiers, 1, starvation_threshold=1, max_ticks=5)
        self.assertEqual(report.starved_tiers, ("low1", "low2"))
        self.assertFalse(by_name(report)["top"].starved)


if __name__ == "__main__":
    unittest.main()
