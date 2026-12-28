import dataclasses
import unittest

from repo_ready.d28a_queue_depth_040 import (
    QueueDepthError,
    QueueSimulation,
    QueueTier,
    TierReport,
    queue_depth,
)


def tier(name: str, weight: int, capacity: int, depth: int = 0) -> dict:
    return {"name": name, "weight": weight, "capacity": capacity, "depth": depth}


class TestQueueTierDataclass(unittest.TestCase):
    def test_valid_tier_is_frozen(self) -> None:
        t = QueueTier("gold", 3, 10, 4)
        self.assertEqual((t.name, t.weight, t.capacity, t.depth), ("gold", 3, 10, 4))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            t.depth = 5  # type: ignore[misc]

    def test_depth_defaults_to_zero(self) -> None:
        self.assertEqual(QueueTier("gold", 1, 1).depth, 0)

    def test_name_must_be_string(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tier name must be a string"):
            QueueTier(7, 1, 1)  # type: ignore[arg-type]

    def test_name_must_be_non_empty(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tier name must be non-empty"):
            QueueTier("   ", 1, 1)

    def test_weight_must_be_positive(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "weight must be at least 1"):
            QueueTier("a", 0, 1)

    def test_capacity_must_be_positive(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "capacity must be at least 1"):
            QueueTier("a", 1, 0)

    def test_depth_must_not_be_negative(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "depth must be non-negative"):
            QueueTier("a", 1, 5, -1)

    def test_depth_must_not_exceed_capacity(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "depth must not exceed capacity"):
            QueueTier("a", 1, 5, 6)


class TestHappyPath(unittest.TestCase):
    def test_single_tier_drains_in_ceiling_ticks(self) -> None:
        sim = queue_depth([tier("a", 1, 10, 5)], service_rate=2)
        self.assertIsInstance(sim, QueueSimulation)
        self.assertTrue(sim.drained)
        self.assertEqual(sim.ticks, 3)
        self.assertEqual(sim.drain_ticks, 3)
        self.assertEqual(sim.estimated_drain_ticks, 3)
        self.assertEqual(sim.total_depth, 5)

    def test_tier_reports_are_typed(self) -> None:
        sim = queue_depth([tier("a", 1, 10, 5)], service_rate=2)
        self.assertIsInstance(sim.tiers[0], TierReport)
        self.assertEqual(sim.tiers[0].served, 5)
        self.assertEqual(sim.tiers[0].remaining, 0)
        self.assertEqual(sim.tiers[0].initial_depth, 5)
        self.assertEqual(sim.tiers[0].capacity, 10)

    def test_weights_split_service_proportionally(self) -> None:
        sim = queue_depth(
            [tier("heavy", 2, 10, 4), tier("light", 1, 10, 2)], service_rate=1
        )
        by_name = {r.name: r for r in sim.tiers}
        # Smooth WRR serves heavy, light, heavy, heavy, light, heavy.
        self.assertEqual(by_name["heavy"].served, 4)
        self.assertEqual(by_name["light"].served, 2)
        self.assertEqual(by_name["light"].drained_tick, 5)
        self.assertEqual(by_name["heavy"].drained_tick, 6)
        self.assertEqual(sim.drain_ticks, 6)

    def test_smooth_round_robin_interleaves_equal_weights(self) -> None:
        sim = queue_depth([tier("a", 1, 5, 2), tier("b", 1, 5, 2)], service_rate=1)
        by_name = {r.name: r for r in sim.tiers}
        self.assertEqual(by_name["a"].drained_tick, 3)
        self.assertEqual(by_name["b"].drained_tick, 4)
        self.assertEqual(sim.ticks, 4)

    def test_estimate_is_lower_bound_of_simulation(self) -> None:
        sim = queue_depth(
            [tier("a", 5, 20, 7), tier("b", 1, 20, 3)], service_rate=3
        )
        self.assertEqual(sim.estimated_drain_ticks, 4)
        self.assertGreaterEqual(sim.ticks, sim.estimated_drain_ticks)

    def test_accepts_queue_tier_instances(self) -> None:
        sim = queue_depth([QueueTier("a", 1, 4, 4)], service_rate=4)
        self.assertEqual(sim.drain_ticks, 1)

    def test_accepts_mixed_records(self) -> None:
        sim = queue_depth([QueueTier("a", 1, 4, 1), tier("b", 1, 4, 1)], service_rate=1)
        self.assertEqual(sorted(r.name for r in sim.tiers), ["a", "b"])

    def test_accepts_generator_input(self) -> None:
        sim = queue_depth((tier(n, 1, 3, 1) for n in "ab"), service_rate=1)
        self.assertEqual(sim.total_depth, 2)

    def test_parameters_are_echoed_in_result(self) -> None:
        sim = queue_depth([tier("a", 1, 3, 1)], service_rate=2, starvation_ticks=5)
        self.assertEqual(sim.service_rate, 2)
        self.assertEqual(sim.starvation_ticks, 5)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_tiers_is_already_drained(self) -> None:
        sim = queue_depth([], service_rate=1)
        self.assertEqual(sim.tiers, ())
        self.assertTrue(sim.drained)
        self.assertEqual(sim.ticks, 0)
        self.assertEqual(sim.drain_ticks, 0)
        self.assertEqual(sim.estimated_drain_ticks, 0)
        self.assertEqual(sim.starved_tiers, ())

    def test_all_tiers_empty_takes_zero_ticks(self) -> None:
        sim = queue_depth([tier("a", 1, 3), tier("b", 2, 3)], service_rate=1)
        self.assertTrue(sim.drained)
        self.assertEqual(sim.ticks, 0)
        self.assertEqual([r.drained_tick for r in sim.tiers], [0, 0])
        self.assertEqual([r.served for r in sim.tiers], [0, 0])

    def test_capacity_boundary_depth_equal_to_capacity_is_valid(self) -> None:
        sim = queue_depth([tier("full", 1, 4, 4)], service_rate=1)
        self.assertEqual(sim.tiers[0].initial_depth, 4)
        self.assertEqual(sim.drain_ticks, 4)

    def test_depth_zero_is_valid(self) -> None:
        sim = queue_depth([tier("a", 1, 1, 0)], service_rate=1)
        self.assertTrue(sim.drained)

    def test_service_rate_larger_than_total_drains_in_one_tick(self) -> None:
        sim = queue_depth([tier("a", 1, 9, 3), tier("b", 1, 9, 2)], service_rate=100)
        self.assertEqual(sim.ticks, 1)
        self.assertEqual(sim.estimated_drain_ticks, 1)

    def test_service_rate_one_is_minimum(self) -> None:
        sim = queue_depth([tier("a", 1, 9, 3)], service_rate=1)
        self.assertEqual(sim.ticks, 3)

    def test_max_ticks_zero_leaves_queues_undrained(self) -> None:
        sim = queue_depth([tier("a", 1, 9, 3)], service_rate=1, max_ticks=0)
        self.assertFalse(sim.drained)
        self.assertIsNone(sim.drain_ticks)
        self.assertEqual(sim.ticks, 0)
        self.assertEqual(sim.tiers[0].remaining, 3)

    def test_max_ticks_cuts_simulation_short(self) -> None:
        sim = queue_depth([tier("a", 1, 9, 5)], service_rate=1, max_ticks=2)
        self.assertFalse(sim.drained)
        self.assertIsNone(sim.drain_ticks)
        self.assertEqual(sim.ticks, 2)
        self.assertEqual(sim.tiers[0].served, 2)
        self.assertEqual(sim.tiers[0].remaining, 3)
        self.assertIsNone(sim.tiers[0].drained_tick)

    def test_max_ticks_exactly_enough_is_drained(self) -> None:
        sim = queue_depth([tier("a", 1, 9, 5)], service_rate=1, max_ticks=5)
        self.assertTrue(sim.drained)
        self.assertEqual(sim.drain_ticks, 5)

    def test_starvation_flagged_when_wait_exceeds_threshold(self) -> None:
        # Two tiers: "light" waits behind a heavy tier for exactly 2 ticks
        # with service_rate=1 before its first service, then drains.
        tiers = [tier("heavy", 1000, 2000, 1000), tier("light", 1, 10, 1)]
        sim = queue_depth(tiers, service_rate=1, starvation_ticks=3)
        light = next(r for r in sim.tiers if r.name == "light")
        self.assertGreaterEqual(light.max_starvation_ticks, 3)
        self.assertTrue(light.starved)

    def test_short_wait_below_default_threshold_not_starved(self) -> None:
        sim = queue_depth([tier("a", 1, 3, 1), tier("b", 1, 3, 1)], service_rate=1)
        self.assertEqual(sim.starved_tiers, ())


class TestStarvationDetection(unittest.TestCase):
    def test_low_weight_tier_is_starved_behind_heavy_tier(self) -> None:
        sim = queue_depth(
            [tier("heavy", 100, 200, 50), tier("light", 1, 10, 1)],
            service_rate=1,
            starvation_ticks=3,
        )
        light = next(r for r in sim.tiers if r.name == "light")
        self.assertTrue(light.starved)
        self.assertIn("light", sim.starved_tiers)
        self.assertGreaterEqual(light.max_starvation_ticks, 3)

    def test_starvation_not_flagged_when_threshold_not_reached(self) -> None:
        sim = queue_depth(
            [tier("a", 1, 5, 2), tier("b", 1, 5, 2)],
            service_rate=1,
            starvation_ticks=10,
        )
        self.assertEqual(sim.starved_tiers, ())
        self.assertFalse(any(r.starved for r in sim.tiers))

    def test_starved_tiers_sorted_by_name(self) -> None:
        sim = queue_depth(
            [
                tier("zeta", 1, 10, 1),
                tier("heavy", 500, 900, 400),
                tier("alpha", 1, 10, 1),
            ],
            service_rate=1,
            starvation_ticks=2,
        )
        self.assertEqual(sim.starved_tiers, ("alpha", "zeta"))

    def test_streak_resets_after_service(self) -> None:
        # With equal weights the tiers alternate, so no tier waits 2 ticks.
        sim = queue_depth(
            [tier("a", 1, 9, 4), tier("b", 1, 9, 4)],
            service_rate=1,
            starvation_ticks=2,
        )
        self.assertTrue(all(r.max_starvation_ticks <= 1 for r in sim.tiers))
        self.assertEqual(sim.starved_tiers, ())

    def test_drained_tier_is_never_starved(self) -> None:
        sim = queue_depth(
            [tier("empty", 1, 3, 0), tier("busy", 100, 200, 60)],
            service_rate=1,
            starvation_ticks=1,
        )
        empty = next(r for r in sim.tiers if r.name == "empty")
        self.assertFalse(empty.starved)
        self.assertEqual(empty.max_starvation_ticks, 0)

    def test_starvation_ticks_one_flags_any_wait(self) -> None:
        sim = queue_depth(
            [tier("a", 1, 9, 2), tier("b", 1, 9, 2)],
            service_rate=1,
            starvation_ticks=1,
        )
        self.assertTrue(sim.starved_tiers)


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_are_identical(self) -> None:
        tiers = [tier("a", 3, 20, 9), tier("b", 1, 20, 4), tier("c", 2, 20, 7)]
        self.assertEqual(
            queue_depth(tiers, service_rate=2), queue_depth(tiers, service_rate=2)
        )

    def test_output_independent_of_input_order(self) -> None:
        forward = [tier("a", 1, 9, 3), tier("b", 1, 9, 3), tier("c", 2, 9, 3)]
        backward = list(reversed(forward))
        self.assertEqual(
            queue_depth(forward, service_rate=1),
            queue_depth(backward, service_rate=1),
        )

    def test_tiers_reported_sorted_by_name(self) -> None:
        sim = queue_depth(
            [tier("zeta", 1, 2, 1), tier("alpha", 1, 2, 1), tier("mid", 1, 2, 1)],
            service_rate=1,
        )
        self.assertEqual([r.name for r in sim.tiers], ["alpha", "mid", "zeta"])

    def test_tie_break_by_name_not_position(self) -> None:
        one = queue_depth([tier("a", 1, 3, 1), tier("b", 1, 3, 1)], service_rate=1)
        two = queue_depth([tier("b", 1, 3, 1), tier("a", 1, 3, 1)], service_rate=1)
        self.assertEqual(one.tiers[0].drained_tick, 1)
        self.assertEqual(two.tiers[0].drained_tick, 1)

    def test_pure_function_does_not_mutate_inputs(self) -> None:
        records = [tier("a", 1, 5, 3)]
        snapshot = [dict(r) for r in records]
        queue_depth(records, service_rate=1)
        self.assertEqual(records, snapshot)


class TestInvalidInputs(unittest.TestCase):
    def test_tiers_must_be_iterable(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tiers must be an iterable"):
            queue_depth(5, service_rate=1)  # type: ignore[arg-type]

    def test_tiers_must_not_be_a_single_mapping(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tiers must be an iterable"):
            queue_depth(tier("a", 1, 1), service_rate=1)  # type: ignore[arg-type]

    def test_tiers_must_not_be_a_string(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tiers must be an iterable"):
            queue_depth("abc", service_rate=1)  # type: ignore[arg-type]

    def test_record_must_be_mapping_or_tier(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "index 1 must be a QueueTier or mapping"):
            queue_depth([tier("a", 1, 1), ("b", 1, 1)], service_rate=1)  # type: ignore[list-item]

    def test_record_missing_field_is_named(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "missing fields: capacity"):
            queue_depth([{"name": "a", "weight": 1}], service_rate=1)  # type: ignore[list-item]

    def test_record_unknown_field_is_rejected(self) -> None:
        bad = tier("a", 1, 1)
        bad["colour"] = "red"
        with self.assertRaisesRegex(QueueDepthError, "unknown fields"):
            queue_depth([bad], service_rate=1)

    def test_duplicate_names_are_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "duplicate tier name at index 1"):
            queue_depth([tier("a", 1, 1), tier("a", 2, 2)], service_rate=1)

    def test_name_must_be_string_in_record(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tier name must be a string"):
            queue_depth([tier(3, 1, 1)], service_rate=1)  # type: ignore[arg-type]

    def test_name_must_be_non_empty_in_record(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tier name must be non-empty"):
            queue_depth([tier("", 1, 1)], service_rate=1)

    def test_weight_must_be_integer(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "weight must be an integer"):
            queue_depth([tier("a", 1.5, 1)], service_rate=1)  # type: ignore[arg-type]

    def test_weight_rejects_bool(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "weight must be an integer"):
            queue_depth([tier("a", True, 1)], service_rate=1)  # type: ignore[arg-type]

    def test_weight_must_be_positive_in_record(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "weight must be at least 1"):
            queue_depth([tier("a", -2, 1)], service_rate=1)

    def test_capacity_must_be_integer(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "capacity must be an integer"):
            queue_depth([tier("a", 1, "9")], service_rate=1)  # type: ignore[arg-type]

    def test_depth_must_be_integer(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "depth must be an integer"):
            queue_depth([tier("a", 1, 9, 2.0)], service_rate=1)  # type: ignore[arg-type]

    def test_depth_over_capacity_in_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "depth must not exceed capacity"):
            queue_depth([tier("a", 1, 2, 3)], service_rate=1)

    def test_depth_negative_in_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "depth must be non-negative"):
            queue_depth([tier("a", 1, 2, -1)], service_rate=1)

    def test_service_rate_must_be_integer(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "service_rate must be an integer"):
            queue_depth([tier("a", 1, 2, 1)], service_rate=1.0)  # type: ignore[arg-type]

    def test_service_rate_must_be_positive(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "service_rate must be at least 1"):
            queue_depth([tier("a", 1, 2, 1)], service_rate=0)

    def test_service_rate_rejects_bool(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "service_rate must be an integer"):
            queue_depth([tier("a", 1, 2, 1)], service_rate=True)  # type: ignore[arg-type]

    def test_starvation_ticks_must_be_positive(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "starvation_ticks must be at least 1"):
            queue_depth([tier("a", 1, 2, 1)], service_rate=1, starvation_ticks=0)

    def test_starvation_ticks_must_be_integer(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "starvation_ticks must be an integer"):
            queue_depth([tier("a", 1, 2, 1)], service_rate=1, starvation_ticks="3")  # type: ignore[arg-type]

    def test_max_ticks_must_be_non_negative(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "max_ticks must be non-negative"):
            queue_depth([tier("a", 1, 2, 1)], service_rate=1, max_ticks=-1)

    def test_max_ticks_must_be_integer(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "max_ticks must be an integer"):
            queue_depth([tier("a", 1, 2, 1)], service_rate=1, max_ticks=None)  # type: ignore[arg-type]

    def test_error_messages_do_not_echo_values(self) -> None:
        secret = "sekret-value-123"
        with self.assertRaises(QueueDepthError) as ctx:
            queue_depth([tier("a", secret, 1, 0)], service_rate=1)  # type: ignore[arg-type]
        self.assertNotIn(secret, str(ctx.exception))
        with self.assertRaises(QueueDepthError) as ctx:
            queue_depth([tier("a", 1, 1, 0)], service_rate=secret)  # type: ignore[arg-type]
        self.assertNotIn(secret, str(ctx.exception))

    def test_queue_depth_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))


if __name__ == "__main__":
    unittest.main()
