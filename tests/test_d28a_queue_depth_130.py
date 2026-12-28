import unittest

from repo_ready.d28a_queue_depth_130 import (
    Arrival,
    QueueSimulationError,
    SimulationResult,
    TierReport,
    TierSpec,
    estimate_drain_ticks,
    queue_depth,
)


def tier(name: str = "a", weight: int = 1, capacity: int = 10) -> TierSpec:
    return TierSpec(name=name, weight=weight, capacity=capacity)


class TestPublicApi(unittest.TestCase):
    def test_queue_depth_exported_and_returns_result(self) -> None:
        import repo_ready.d28a_queue_depth_130 as module

        self.assertIn("queue_depth", module.__all__)
        self.assertNotIn("simulate_queues", module.__all__)
        result = queue_depth([tier("a")], [Arrival(0, "a", 1)], workers=1, starvation_ticks=1)
        self.assertIsInstance(result, SimulationResult)


class TestTierSpecValidation(unittest.TestCase):
    def test_empty_tiers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "at least one tier"):
            queue_depth([], workers=1, starvation_ticks=1)

    def test_tiers_must_be_sequence_not_string(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "sequence of TierSpec"):
            queue_depth("abc", workers=1, starvation_ticks=1)  # type: ignore[arg-type]

    def test_non_tierspec_entry_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, r"tiers\[0\] must be a TierSpec"):
            queue_depth([("a", 1, 1)], workers=1, starvation_ticks=1)  # type: ignore[list-item]

    def test_empty_name_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "non-empty"):
            queue_depth([tier(name="  ")], workers=1, starvation_ticks=1)

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "must be a str"):
            queue_depth([tier(name=3)], workers=1, starvation_ticks=1)  # type: ignore[arg-type]

    def test_duplicate_name_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "duplicate tier name: 'a'"):
            queue_depth([tier("a"), tier("a")], workers=1, starvation_ticks=1)

    def test_weight_zero_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "weight must be >= 1"):
            queue_depth([tier(weight=0)], workers=1, starvation_ticks=1)

    def test_weight_bool_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "weight must be an int"):
            queue_depth([tier(weight=True)], workers=1, starvation_ticks=1)  # type: ignore[arg-type]

    def test_weight_float_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "weight must be an int"):
            queue_depth([tier(weight=1.5)], workers=1, starvation_ticks=1)  # type: ignore[arg-type]

    def test_capacity_zero_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "capacity must be >= 1"):
            queue_depth([tier(capacity=0)], workers=1, starvation_ticks=1)

    def test_capacity_bool_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "capacity must be an int"):
            queue_depth([tier(capacity=False)], workers=1, starvation_ticks=1)  # type: ignore[arg-type]


class TestParameterValidation(unittest.TestCase):
    def test_workers_zero_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "workers must be >= 1"):
            queue_depth([tier()], workers=0, starvation_ticks=1)

    def test_workers_str_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "workers must be an int"):
            queue_depth([tier()], workers="2", starvation_ticks=1)  # type: ignore[arg-type]

    def test_starvation_ticks_zero_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "starvation_ticks must be >= 1"):
            queue_depth([tier()], workers=1, starvation_ticks=0)


class TestArrivalValidation(unittest.TestCase):
    def test_non_arrival_entry_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, r"arrivals\[0\] must be an Arrival"):
            queue_depth([tier()], [("a", 0, 1)], workers=1, starvation_ticks=1)  # type: ignore[list-item]

    def test_negative_tick_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "tick must be >= 0"):
            queue_depth([tier()], [Arrival(-1, "a", 1)], workers=1, starvation_ticks=1)

    def test_bool_tick_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "tick must be an int"):
            queue_depth([tier()], [Arrival(True, "a", 1)], workers=1, starvation_ticks=1)  # type: ignore[arg-type]

    def test_negative_count_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "count must be >= 0"):
            queue_depth([tier()], [Arrival(0, "a", -1)], workers=1, starvation_ticks=1)

    def test_float_count_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "count must be an int"):
            queue_depth([tier()], [Arrival(0, "a", 1.0)], workers=1, starvation_ticks=1)  # type: ignore[arg-type]

    def test_unknown_tier_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "unknown tier 'zzz'"):
            queue_depth([tier()], [Arrival(0, "zzz", 1)], workers=1, starvation_ticks=1)

    def test_empty_arrival_tier_name_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "tier must be a non-empty"):
            queue_depth([tier()], [Arrival(0, "", 1)], workers=1, starvation_ticks=1)


class TestSimulationHappyPath(unittest.TestCase):
    def test_no_arrivals_is_drained_immediately(self) -> None:
        result = queue_depth([tier("a"), tier("b")], workers=2, starvation_ticks=3)
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.ticks_run, 0)
        self.assertTrue(result.drained)
        self.assertEqual(result.starved_tiers, ())
        self.assertEqual([r.name for r in result.tiers], ["a", "b"])
        for report in result.tiers:
            self.assertIsInstance(report, TierReport)
            self.assertEqual((report.admitted, report.served, report.final_depth), (0, 0, 0))

    def test_single_tier_drains_in_count_ticks_with_one_worker(self) -> None:
        result = queue_depth([tier("a", capacity=5)], [Arrival(0, "a", 3)], workers=1, starvation_ticks=10)
        self.assertEqual(result.ticks_run, 3)
        self.assertTrue(result.drained)
        report = result.tiers[0]
        self.assertEqual(
            (report.admitted, report.rejected, report.served, report.final_depth, report.max_depth),
            (3, 0, 3, 0, 3),
        )

    def test_workers_serve_in_parallel(self) -> None:
        result = queue_depth([tier("a", capacity=10)], [Arrival(0, "a", 4)], workers=2, starvation_ticks=10)
        self.assertEqual(result.ticks_run, 2)
        self.assertEqual(result.tiers[0].served, 4)

    def test_weights_split_service_proportionally(self) -> None:
        specs = [tier("hi", weight=3, capacity=100), tier("lo", weight=1, capacity=100)]
        arrivals = [Arrival(0, "hi", 30), Arrival(0, "lo", 30)]
        result = queue_depth(specs, arrivals, workers=1, starvation_ticks=100)
        by_name = {r.name: r for r in result.tiers}
        self.assertEqual(by_name["hi"].served, 30)
        self.assertEqual(by_name["lo"].served, 30)
        self.assertTrue(result.drained)

    def test_weighted_order_is_smooth_three_to_one(self) -> None:
        specs = [tier("hi", weight=3, capacity=100), tier("lo", weight=1, capacity=100)]
        arrivals = [Arrival(0, "hi", 3), Arrival(0, "lo", 1)]
        result = queue_depth(specs, arrivals, workers=1, starvation_ticks=100)
        # Smooth WRR over 4 slots: hi served 3 times, lo once, lo never idle beyond 3 ticks.
        by_name = {r.name: r for r in result.tiers}
        self.assertEqual(by_name["hi"].served, 3)
        self.assertEqual(by_name["lo"].served, 1)
        self.assertEqual(result.ticks_run, 4)

    def test_arrivals_can_come_out_of_order_and_repeat(self) -> None:
        specs = [tier("a", capacity=10)]
        ordered = queue_depth(specs, [Arrival(0, "a", 1), Arrival(2, "a", 1)], workers=1, starvation_ticks=5)
        shuffled = queue_depth(specs, [Arrival(2, "a", 1), Arrival(0, "a", 1)], workers=1, starvation_ticks=5)
        self.assertEqual(ordered, shuffled)
        repeated = queue_depth(specs, [Arrival(0, "a", 1), Arrival(0, "a", 1)], workers=1, starvation_ticks=5)
        self.assertEqual(repeated.tiers[0].admitted, 2)

    def test_zero_count_arrival_is_noop(self) -> None:
        result = queue_depth([tier()], [Arrival(0, "a", 0)], workers=1, starvation_ticks=1)
        self.assertEqual(result.ticks_run, 1)
        self.assertEqual(result.tiers[0].admitted, 0)


class TestBoundedCapacity(unittest.TestCase):
    def test_overflow_is_rejected_not_queued(self) -> None:
        result = queue_depth([tier("a", capacity=2)], [Arrival(0, "a", 5)], workers=1, starvation_ticks=10)
        report = result.tiers[0]
        self.assertEqual((report.admitted, report.rejected, report.served), (2, 3, 2))
        self.assertEqual(report.max_depth, 2)

    def test_capacity_one_with_arrivals_each_tick(self) -> None:
        arrivals = [Arrival(t, "a", 1) for t in range(4)]
        result = queue_depth([tier("a", capacity=1)], arrivals, workers=1, starvation_ticks=10)
        report = result.tiers[0]
        self.assertEqual((report.admitted, report.rejected), (4, 0))
        self.assertEqual(report.max_depth, 1)

    def test_capacity_freed_by_service_admits_later_arrivals(self) -> None:
        arrivals = [Arrival(0, "a", 2), Arrival(1, "a", 2)]
        result = queue_depth([tier("a", capacity=2)], arrivals, workers=1, starvation_ticks=10)
        report = result.tiers[0]
        # tick 0: 2 admitted; service serves 1 -> depth 1 -> tick 1 admits 1, rejects 1.
        self.assertEqual((report.admitted, report.rejected), (3, 1))

    def test_overflow_in_one_tier_does_not_affect_another(self) -> None:
        specs = [tier("a", capacity=1), tier("b", capacity=5)]
        result = queue_depth(specs, [Arrival(0, "a", 3), Arrival(0, "b", 2)], workers=1, starvation_ticks=50)
        by_name = {r.name: r for r in result.tiers}
        self.assertEqual(by_name["a"].rejected, 2)
        self.assertEqual(by_name["b"].rejected, 0)


class TestStarvation(unittest.TestCase):
    def test_low_weight_tier_starves_under_heavy_load(self) -> None:
        specs = [tier("hi", weight=100, capacity=1000), tier("lo", weight=1, capacity=1000)]
        arrivals = [Arrival(0, "hi", 300), Arrival(0, "lo", 1)]
        result = queue_depth(specs, arrivals, workers=1, starvation_ticks=50)
        lo = {r.name: r for r in result.tiers}["lo"]
        self.assertTrue(lo.starved)
        self.assertGreaterEqual(lo.max_idle_streak, 50)
        self.assertEqual(result.starved_tiers, ("lo",))

    def test_threshold_boundary_exact(self) -> None:
        specs = [tier("hi", weight=100, capacity=1000), tier("lo", weight=1, capacity=1000)]
        arrivals = [Arrival(0, "hi", 300), Arrival(0, "lo", 1)]
        base = queue_depth(specs, arrivals, workers=1, starvation_ticks=1)
        streak = {r.name: r for r in base.tiers}["lo"].max_idle_streak
        at = queue_depth(specs, arrivals, workers=1, starvation_ticks=streak)
        below = queue_depth(specs, arrivals, workers=1, starvation_ticks=streak + 1)
        self.assertTrue({r.name: r for r in at.tiers}["lo"].starved)
        self.assertFalse({r.name: r for r in below.tiers}["lo"].starved)

    def test_no_starvation_when_workers_cover_all_tiers(self) -> None:
        specs = [tier("a", weight=1), tier("b", weight=1)]
        arrivals = [Arrival(0, "a", 10), Arrival(0, "b", 10)]
        result = queue_depth(specs, arrivals, workers=2, starvation_ticks=2)
        self.assertEqual(result.starved_tiers, ())
        for report in result.tiers:
            self.assertFalse(report.starved)

    def test_idle_streak_resets_after_service(self) -> None:
        specs = [tier("hi", weight=100, capacity=1000), tier("lo", weight=1, capacity=1000)]
        arrivals = [Arrival(0, "hi", 300), Arrival(0, "lo", 1)]
        result = queue_depth(specs, arrivals, workers=1, starvation_ticks=10_000)
        lo = {r.name: r for r in result.tiers}["lo"]
        # lo is eventually served, so it is drained and streak is bounded below total ticks.
        self.assertEqual(lo.served, 1)
        self.assertTrue(result.drained)
        self.assertLess(lo.max_idle_streak, result.ticks_run)


class TestOrderingDeterminism(unittest.TestCase):
    def test_tiers_reported_in_name_order_regardless_of_input(self) -> None:
        specs = [tier("zeta"), tier("alpha"), tier("mid")]
        result = queue_depth(specs, [Arrival(0, "zeta", 1)], workers=1, starvation_ticks=5)
        self.assertEqual([r.name for r in result.tiers], ["alpha", "mid", "zeta"])

    def test_same_inputs_produce_identical_results(self) -> None:
        specs = [tier("a", weight=2, capacity=4), tier("b", weight=3, capacity=4)]
        arrivals = [Arrival(0, "a", 5), Arrival(1, "b", 5), Arrival(2, "a", 2)]
        first = queue_depth(specs, arrivals, workers=2, starvation_ticks=3)
        second = queue_depth(specs, arrivals, workers=2, starvation_ticks=3)
        self.assertEqual(first, second)

    def test_equal_weight_ties_broken_by_name(self) -> None:
        specs = [tier("b"), tier("a")]
        result = queue_depth(specs, [Arrival(0, "a", 1), Arrival(0, "b", 1)], workers=1, starvation_ticks=5)
        by_name = {r.name: r for r in result.tiers}
        # "a" sorts first and wins the first slot, so "b" waits one tick.
        self.assertEqual(by_name["a"].max_idle_streak, 0)
        self.assertEqual(by_name["b"].max_idle_streak, 1)
        self.assertEqual(result.ticks_run, 2)


class TestDrainEstimate(unittest.TestCase):
    def test_zero_depth_is_zero(self) -> None:
        self.assertEqual(estimate_drain_ticks(0, 1, 1, 1), 0)

    def test_exact_division(self) -> None:
        self.assertEqual(estimate_drain_ticks(10, 1, 1, 2), 5)

    def test_ceiling_rounding(self) -> None:
        self.assertEqual(estimate_drain_ticks(7, 1, 1, 2), 4)

    def test_weighted_share(self) -> None:
        # total 4, weight 1, workers 1 -> 1/4 slot per tick -> 8 items need 32 ticks.
        self.assertEqual(estimate_drain_ticks(8, 1, 4, 1), 32)

    def test_sole_tier_gets_all_workers(self) -> None:
        self.assertEqual(estimate_drain_ticks(9, 5, 5, 3), 3)

    def test_depth_one_is_one_tick_at_full_share(self) -> None:
        self.assertEqual(estimate_drain_ticks(1, 2, 2, 1), 1)

    def test_negative_depth_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "depth must be >= 0"):
            estimate_drain_ticks(-1, 1, 1, 1)

    def test_zero_weight_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "weight must be >= 1"):
            estimate_drain_ticks(1, 0, 1, 1)

    def test_zero_total_weight_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "total_weight must be >= 1"):
            estimate_drain_ticks(1, 1, 0, 1)

    def test_zero_workers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "workers must be >= 1"):
            estimate_drain_ticks(1, 1, 1, 0)

    def test_weight_above_total_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "must not exceed total_weight"):
            estimate_drain_ticks(1, 3, 2, 1)

    def test_bool_depth_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "depth must be an int"):
            estimate_drain_ticks(True, 1, 1, 1)  # type: ignore[arg-type]

    def test_float_workers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueSimulationError, "workers must be an int"):
            estimate_drain_ticks(1, 1, 1, 1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
