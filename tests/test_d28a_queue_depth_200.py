import dataclasses
import unittest

from repo_ready.d28a_queue_depth_200 import (
    DEFAULT_STARVATION_TICKS,
    QueueDepthError,
    SimulationReport,
    TierDepth,
    TierSpec,
    queue_depth,
    simulate_drain,
)


def specs(*rows):
    return [TierSpec(name, weight, capacity) for name, weight, capacity in rows]


class TestTierSpecValidation(unittest.TestCase):
    def test_valid_spec_is_frozen(self):
        spec = TierSpec("gold", 3, 10)
        self.assertEqual((spec.name, spec.weight, spec.capacity), ("gold", 3, 10))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.weight = 5  # type: ignore[misc]

    def test_name_must_be_str(self):
        with self.assertRaisesRegex(QueueDepthError, "tier name must be a str, got int"):
            TierSpec(1, 1, 1)  # type: ignore[arg-type]

    def test_name_must_be_non_empty(self):
        with self.assertRaisesRegex(QueueDepthError, "non-empty"):
            TierSpec("   ", 1, 1)

    def test_weight_must_be_int(self):
        with self.assertRaisesRegex(QueueDepthError, "weight of tier 'a' must be an int, got float"):
            TierSpec("a", 1.0, 1)  # type: ignore[arg-type]

    def test_weight_rejects_bool(self):
        with self.assertRaisesRegex(QueueDepthError, "must be an int, got bool"):
            TierSpec("a", True, 1)  # type: ignore[arg-type]

    def test_weight_minimum_is_one(self):
        with self.assertRaisesRegex(QueueDepthError, "must be >= 1, got 0"):
            TierSpec("a", 0, 1)
        self.assertEqual(TierSpec("a", 1, 1).weight, 1)

    def test_capacity_minimum_is_one(self):
        with self.assertRaisesRegex(QueueDepthError, "capacity of tier 'a' must be >= 1, got 0"):
            TierSpec("a", 1, 0)

    def test_capacity_rejects_bool_and_str(self):
        with self.assertRaisesRegex(QueueDepthError, "must be an int, got bool"):
            TierSpec("a", 1, False)  # type: ignore[arg-type]
        with self.assertRaisesRegex(QueueDepthError, "must be an int, got str"):
            TierSpec("a", 1, "5")  # type: ignore[arg-type]


class TestQueueDepth(unittest.TestCase):
    def test_happy_path_counts_and_ordering(self):
        result = queue_depth(specs(("low", 1, 5), ("high", 4, 5), ("mid", 2, 5)), {"low": 2, "high": 3})
        self.assertEqual([t.name for t in result], ["high", "mid", "low"])
        high = result[0]
        self.assertEqual(high, TierDepth("high", 4, 5, 3, 3, 0))
        self.assertEqual(result[1], TierDepth("mid", 2, 5, 0, 0, 0))
        self.assertEqual(result[2], TierDepth("low", 1, 5, 2, 2, 0))

    def test_ties_on_weight_are_ordered_by_name(self):
        result = queue_depth(specs(("b", 2, 1), ("a", 2, 1), ("c", 3, 1)), {})
        self.assertEqual([t.name for t in result], ["c", "a", "b"])

    def test_empty_specs_returns_empty_tuple(self):
        self.assertEqual(queue_depth([], {}), ())

    def test_empty_enqueued_means_all_tiers_empty(self):
        result = queue_depth(specs(("a", 1, 2)), {})
        self.assertEqual(result, (TierDepth("a", 1, 2, 0, 0, 0),))

    def test_exact_capacity_is_not_dropped(self):
        (tier,) = queue_depth(specs(("a", 1, 3)), {"a": 3})
        self.assertEqual((tier.depth, tier.dropped), (3, 0))

    def test_overflow_is_dropped_and_depth_capped(self):
        (tier,) = queue_depth(specs(("a", 1, 3)), {"a": 4})
        self.assertEqual((tier.enqueued, tier.depth, tier.dropped), (4, 3, 1))

    def test_zero_enqueued_is_allowed(self):
        (tier,) = queue_depth(specs(("a", 1, 1)), {"a": 0})
        self.assertEqual(tier.depth, 0)

    def test_result_is_tuple_of_tier_depth(self):
        result = queue_depth(specs(("a", 1, 1)), {})
        self.assertIsInstance(result, tuple)
        self.assertIsInstance(result[0], TierDepth)

    def test_duplicate_tier_names_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "duplicate tier name 'a'"):
            queue_depth(specs(("a", 1, 1), ("a", 2, 2)), {})

    def test_specs_must_be_sequence_of_tierspec(self):
        with self.assertRaisesRegex(QueueDepthError, "specs must be a sequence"):
            queue_depth("abc", {})  # type: ignore[arg-type]
        with self.assertRaisesRegex(QueueDepthError, "every spec must be a TierSpec, got tuple"):
            queue_depth([("a", 1, 1)], {})  # type: ignore[list-item]

    def test_enqueued_must_be_mapping(self):
        with self.assertRaisesRegex(QueueDepthError, "enqueued must be a mapping"):
            queue_depth(specs(("a", 1, 1)), [("a", 1)])  # type: ignore[arg-type]

    def test_unknown_tier_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "unknown tier 'zzz'"):
            queue_depth(specs(("a", 1, 1)), {"zzz": 1})

    def test_non_str_enqueued_key_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "enqueued tier name must be a str"):
            queue_depth(specs(("a", 1, 1)), {1: 1})  # type: ignore[dict-item]

    def test_negative_count_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "count for tier 'a' must be >= 0, got -1"):
            queue_depth(specs(("a", 1, 1)), {"a": -1})

    def test_float_count_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "must be an int, got float"):
            queue_depth(specs(("a", 1, 1)), {"a": 1.5})  # type: ignore[dict-item]

    def test_bool_count_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "must be an int, got bool"):
            queue_depth(specs(("a", 1, 1)), {"a": True})  # type: ignore[dict-item]


class TestSimulateDrainHappyPath(unittest.TestCase):
    def test_single_tier_drains_at_service_rate(self):
        report = simulate_drain(specs(("a", 1, 10)), {"a": 7}, 3)
        (tier,) = report.tiers
        self.assertEqual((tier.served, tier.drain_tick, tier.max_wait_ticks), (7, 3, 0))
        self.assertFalse(tier.starved)
        self.assertEqual(report.total_ticks, 3)
        self.assertEqual(report.starved, ())

    def test_weighted_split_is_proportional_per_tick(self):
        # Budget 4 split 3:1 -> 3 and 1 on the first tick; lo's last 2 go on tick 2.
        report = simulate_drain(specs(("hi", 3, 10), ("lo", 1, 10)), {"hi": 3, "lo": 3}, 4)
        hi, lo = report.tiers
        self.assertEqual((hi.name, hi.drain_tick), ("hi", 1))
        self.assertEqual((lo.name, lo.drain_tick), ("lo", 2))
        self.assertEqual(report.total_ticks, 2)

    def test_leftover_budget_goes_to_highest_priority(self):
        # Budget 1 across weights 1 and 2: floor shares are 0, so the single unit
        # goes to the heavier tier first.
        report = simulate_drain(specs(("a", 1, 5), ("b", 2, 5)), {"a": 1, "b": 1}, 1)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["b"].drain_tick, 1)
        self.assertEqual(by_name["a"].drain_tick, 2)

    def test_equal_weight_leftover_goes_by_name(self):
        report = simulate_drain(specs(("b", 1, 5), ("a", 1, 5)), {"a": 1, "b": 1}, 1)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["a"].drain_tick, 1)
        self.assertEqual(by_name["b"].drain_tick, 2)

    def test_unused_share_is_redistributed(self):
        # hi has only 1 item, so its unused share goes to lo in the same tick.
        report = simulate_drain(specs(("hi", 9, 5), ("lo", 1, 5)), {"hi": 1, "lo": 4}, 5)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["hi"].drain_tick, 1)
        self.assertEqual(by_name["lo"].served, 4)
        self.assertEqual(by_name["lo"].drain_tick, 1)
        self.assertEqual(report.total_ticks, 1)

    def test_empty_tier_reports_zero_drain_tick(self):
        report = simulate_drain(specs(("a", 1, 5), ("b", 1, 5)), {"a": 2}, 1)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["b"].depth, 0)
        self.assertEqual(by_name["b"].drain_tick, 0)
        self.assertFalse(by_name["b"].starved)

    def test_dropped_items_are_not_served(self):
        report = simulate_drain(specs(("a", 1, 2)), {"a": 5}, 10)
        (tier,) = report.tiers
        self.assertEqual((tier.depth, tier.dropped, tier.served), (2, 3, 2))

    def test_result_types(self):
        report = simulate_drain(specs(("a", 1, 2)), {"a": 1}, 1)
        self.assertIsInstance(report, SimulationReport)
        self.assertIsInstance(report.tiers, tuple)
        self.assertIsInstance(report.starved, tuple)

    def test_output_ordering_is_by_weight_then_name(self):
        report = simulate_drain(specs(("z", 1, 1), ("a", 1, 1), ("m", 5, 1)), {}, 1)
        self.assertEqual([t.name for t in report.tiers], ["m", "a", "z"])

    def test_simulation_is_deterministic(self):
        args = (specs(("a", 3, 50), ("b", 2, 50), ("c", 1, 50)), {"a": 20, "b": 20, "c": 20}, 2)
        self.assertEqual(simulate_drain(*args), simulate_drain(*args))


class TestStarvation(unittest.TestCase):
    def test_low_weight_tier_starves_under_scarce_budget(self):
        # With budget 1, the heavy tier takes the only unit every tick.
        report = simulate_drain(specs(("heavy", 10, 50), ("light", 1, 50)), {"heavy": 20, "light": 2}, 1)
        by_name = {t.name: t for t in report.tiers}
        self.assertTrue(by_name["light"].starved)
        self.assertGreaterEqual(by_name["light"].max_wait_ticks, DEFAULT_STARVATION_TICKS)
        self.assertFalse(by_name["heavy"].starved)
        self.assertEqual(report.starved, ("light",))

    def test_threshold_is_inclusive(self):
        # light waits exactly 2 ticks before being served on tick 3.
        report = simulate_drain(specs(("heavy", 10, 50), ("light", 1, 50)), {"heavy": 20, "light": 1}, 1)
        light = {t.name: t for t in report.tiers}["light"]
        self.assertEqual(light.max_wait_ticks, 20)
        self.assertTrue(light.starved)

    def test_custom_threshold_can_avoid_starvation(self):
        report = simulate_drain(
            specs(("heavy", 10, 50), ("light", 1, 50)),
            {"heavy": 20, "light": 2},
            1,
            starvation_ticks=1000,
        )
        self.assertEqual(report.starved, ())
        self.assertFalse(any(t.starved for t in report.tiers))

    def test_threshold_of_one_flags_any_wait(self):
        report = simulate_drain(specs(("heavy", 10, 50), ("light", 1, 50)), {"heavy": 3, "light": 1}, 1, starvation_ticks=1)
        self.assertIn("light", report.starved)

    def test_no_starvation_when_budget_covers_all_tiers(self):
        report = simulate_drain(specs(("heavy", 10, 50), ("light", 1, 50)), {"heavy": 20, "light": 2}, 100)
        self.assertEqual(report.starved, ())
        self.assertTrue(all(t.max_wait_ticks == 0 for t in report.tiers))

    def test_empty_tiers_are_never_starved(self):
        report = simulate_drain(specs(("heavy", 10, 50), ("light", 1, 50)), {"heavy": 20}, 1)
        light = {t.name: t for t in report.tiers}["light"]
        self.assertFalse(light.starved)
        self.assertEqual(light.max_wait_ticks, 0)


class TestSimulateDrainEdgeCases(unittest.TestCase):
    def test_empty_specs_gives_zero_ticks(self):
        report = simulate_drain([], {}, 1)
        self.assertEqual(report, SimulationReport(tiers=(), total_ticks=0, starved=()))

    def test_all_empty_tiers_gives_zero_ticks(self):
        report = simulate_drain(specs(("a", 1, 1)), {}, 1)
        self.assertEqual(report.total_ticks, 0)
        self.assertEqual(report.tiers[0].drain_tick, 0)

    def test_service_boundary_one_item_per_tick(self):
        report = simulate_drain(specs(("a", 1, 10)), {"a": 4}, 1)
        self.assertEqual(report.total_ticks, 4)
        self.assertEqual(report.tiers[0].drain_tick, 4)

    def test_capacity_boundary_full_queue_drains(self):
        report = simulate_drain(specs(("a", 1, 6)), {"a": 6}, 2)
        self.assertEqual((report.tiers[0].served, report.total_ticks), (6, 3))

    def test_drain_terminates_for_large_inputs(self):
        report = simulate_drain(specs(("a", 7, 10000), ("b", 2, 10000), ("c", 1, 10000)), {"a": 10000, "b": 10000, "c": 10000}, 1)
        self.assertEqual(sum(t.served for t in report.tiers), 30000)
        self.assertEqual(report.total_ticks, 30000)

    def test_service_per_tick_must_be_positive_int(self):
        with self.assertRaisesRegex(QueueDepthError, "service_per_tick must be >= 1, got 0"):
            simulate_drain(specs(("a", 1, 1)), {}, 0)
        with self.assertRaisesRegex(QueueDepthError, "service_per_tick must be an int, got float"):
            simulate_drain(specs(("a", 1, 1)), {}, 1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(QueueDepthError, "service_per_tick must be an int, got bool"):
            simulate_drain(specs(("a", 1, 1)), {}, True)  # type: ignore[arg-type]

    def test_starvation_ticks_must_be_positive_int(self):
        with self.assertRaisesRegex(QueueDepthError, "starvation_ticks must be >= 1, got 0"):
            simulate_drain(specs(("a", 1, 1)), {}, 1, starvation_ticks=0)
        with self.assertRaisesRegex(QueueDepthError, "starvation_ticks must be an int"):
            simulate_drain(specs(("a", 1, 1)), {}, 1, starvation_ticks="3")  # type: ignore[arg-type]

    def test_simulate_propagates_enqueue_validation(self):
        with self.assertRaisesRegex(QueueDepthError, "unknown tier 'x'"):
            simulate_drain(specs(("a", 1, 1)), {"x": 1}, 1)
        with self.assertRaisesRegex(QueueDepthError, "duplicate tier name"):
            simulate_drain(specs(("a", 1, 1), ("a", 1, 1)), {}, 1)

    def test_simulate_rejects_negative_count(self):
        with self.assertRaisesRegex(QueueDepthError, "must be >= 0"):
            simulate_drain(specs(("a", 1, 1)), {"a": -2}, 1)

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(QueueDepthError, ValueError))


if __name__ == "__main__":
    unittest.main()
