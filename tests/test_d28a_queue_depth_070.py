import dataclasses
import unittest

from repo_ready.d28a_queue_depth_070 import (
    DEFAULT_STARVATION_THRESHOLD,
    QueueDepthError,
    QueueReport,
    QueueTier,
    TierResult,
    queue_depth,
)


def tier(name: str, weight: int = 1, capacity: int = 10, depth: int = 0) -> QueueTier:
    return QueueTier(name=name, weight=weight, capacity=capacity, depth=depth)


class TestHappyPath(unittest.TestCase):
    def test_empty_tiers_yield_empty_report(self) -> None:
        report = queue_depth([], throughput=3)
        self.assertEqual(report.tiers, ())
        self.assertEqual(report.total_ticks, 0)
        self.assertEqual(report.starved_tiers, ())

    def test_all_tiers_empty_takes_no_ticks(self) -> None:
        report = queue_depth([tier("a"), tier("b")], throughput=2)
        self.assertEqual(report.total_ticks, 0)
        self.assertTrue(all(r.drain_ticks == 0 for r in report.tiers))
        self.assertTrue(all(r.estimated_drain_ticks == 0 for r in report.tiers))

    def test_weighted_split_drains_on_expected_ticks(self) -> None:
        # Tick 1 and 2: shares 3/1 of budget 4 drain A (6 items) by tick 2.
        # Then B alone gets the full budget: 4 left after tick 2 -> tick 3.
        report = queue_depth(
            [tier("a", weight=3, depth=6), tier("b", weight=1, depth=6)],
            throughput=4,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["a"].drain_ticks, 2)
        self.assertEqual(by_name["b"].drain_ticks, 3)
        self.assertEqual(report.total_ticks, 3)
        self.assertEqual(by_name["a"].max_idle_ticks, 0)
        self.assertEqual(by_name["b"].max_idle_ticks, 0)

    def test_unused_share_is_redistributed(self) -> None:
        # Equal weights, budget 4: A only has 1 item, so B takes the surplus.
        # Tick 1 serves 1 from A and 3 from B; tick 2 serves 4; tick 3 serves 2.
        report = queue_depth(
            [tier("a", depth=1), tier("b", depth=9)],
            throughput=4,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["a"].drain_ticks, 1)
        self.assertEqual(by_name["b"].drain_ticks, 3)
        self.assertEqual(report.total_ticks, 3)

    def test_integer_remainder_goes_to_heavier_tier(self) -> None:
        # Budget 1 across weights 2 and 1: the heavier tier gets the unit.
        report = queue_depth(
            [tier("light", weight=1, depth=1), tier("heavy", weight=2, depth=1)],
            throughput=1,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["heavy"].drain_ticks, 1)
        self.assertEqual(by_name["light"].drain_ticks, 2)
        self.assertEqual(by_name["light"].max_idle_ticks, 1)

    def test_equal_weight_tie_goes_to_smaller_name(self) -> None:
        report = queue_depth(
            [tier("zeta", depth=1), tier("alpha", depth=1)],
            throughput=1,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["alpha"].drain_ticks, 1)
        self.assertEqual(by_name["zeta"].drain_ticks, 2)

    def test_single_tier_drains_at_throughput(self) -> None:
        report = queue_depth([tier("only", depth=10)], throughput=3)
        self.assertEqual(report.tiers[0].drain_ticks, 4)
        self.assertEqual(report.total_ticks, 4)

    def test_returns_frozen_report_and_results(self) -> None:
        report = queue_depth([tier("a", depth=1)], throughput=1)
        self.assertIsInstance(report, QueueReport)
        self.assertIsInstance(report.tiers[0], TierResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.total_ticks = 99  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.tiers[0].starved = True  # type: ignore[misc]

    def test_accepts_generator_and_tuple(self) -> None:
        tiers = (tier("a", depth=2), tier("b", depth=2))
        from_tuple = queue_depth(tiers, throughput=2)
        from_gen = queue_depth((t for t in tiers), throughput=2)
        self.assertEqual(from_tuple, from_gen)


class TestStarvation(unittest.TestCase):
    def test_light_tier_is_starved_behind_heavy_tier(self) -> None:
        # Budget 1: heavy (weight 100) takes every tick for 50 ticks while
        # light (weight 1, 5 items) receives nothing, then drains in 5 ticks.
        report = queue_depth(
            [tier("heavy", weight=100, capacity=50, depth=50),
             tier("light", weight=1, capacity=5, depth=5)],
            throughput=1,
            starvation_threshold=3,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["heavy"].drain_ticks, 50)
        self.assertEqual(by_name["light"].max_idle_ticks, 50)
        self.assertEqual(by_name["light"].drain_ticks, 55)
        self.assertTrue(by_name["light"].starved)
        self.assertFalse(by_name["heavy"].starved)
        self.assertEqual(report.starved_tiers, ("light",))

    def test_threshold_is_inclusive(self) -> None:
        # Light waits exactly 2 ticks then is served: idle run 2.
        tiers = [tier("heavy", weight=2, depth=2), tier("light", weight=1, depth=1)]
        at = queue_depth(tiers, throughput=1, starvation_threshold=2)
        below = queue_depth(tiers, throughput=1, starvation_threshold=3)
        light_at = {r.name: r for r in at.tiers}["light"]
        light_below = {r.name: r for r in below.tiers}["light"]
        self.assertEqual(light_at.max_idle_ticks, 2)
        self.assertTrue(light_at.starved)
        self.assertEqual(light_below.max_idle_ticks, 2)
        self.assertFalse(light_below.starved)

    def test_integer_leftover_starves_alphabetically_later_tier(self) -> None:
        # Budget 1 and equal weights: the leftover unit always goes to "a",
        # so "b" waits 3 ticks and is flagged at the default threshold of 3.
        report = queue_depth(
            [tier("a", depth=3), tier("b", depth=3)],
            throughput=1,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["a"].max_idle_ticks, 0)
        self.assertEqual(by_name["b"].max_idle_ticks, 3)
        self.assertTrue(by_name["b"].starved)
        self.assertEqual(report.starved_tiers, ("b",))

    def test_single_idle_tick_is_recorded_then_service_resets_run(self) -> None:
        # Tick 1 serves "a" only, so "b" idles once and is served on tick 2.
        report = queue_depth(
            [tier("a", depth=1), tier("b", depth=2)],
            throughput=1,
            starvation_threshold=2,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["b"].max_idle_ticks, 1)
        self.assertEqual(by_name["b"].drain_ticks, 3)
        self.assertFalse(by_name["b"].starved)
        self.assertEqual(report.starved_tiers, ())

    def test_default_threshold_is_used(self) -> None:
        report = queue_depth([tier("a", depth=1)], throughput=1)
        self.assertEqual(report.starvation_threshold, DEFAULT_STARVATION_THRESHOLD)


class TestEstimates(unittest.TestCase):
    def test_estimate_uses_initial_weight_share(self) -> None:
        # Initial weights of non-empty tiers: 3 + 1 = 4; budget 1.
        # a share = 3/4 -> ceil(6 / 0.75) = 8; b share = 1/4 -> ceil(2 / 0.25) = 8.
        report = queue_depth(
            [tier("a", weight=3, depth=6), tier("b", weight=1, depth=2)],
            throughput=1,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["a"].estimated_drain_ticks, 8)
        self.assertEqual(by_name["b"].estimated_drain_ticks, 8)

    def test_estimate_rounds_up(self) -> None:
        report = queue_depth([tier("a", depth=1)], throughput=2)
        self.assertEqual(report.tiers[0].estimated_drain_ticks, 1)
        report = queue_depth([tier("a", depth=3)], throughput=2)
        self.assertEqual(report.tiers[0].estimated_drain_ticks, 2)

    def test_empty_tier_has_zero_estimate_and_ignores_weight(self) -> None:
        report = queue_depth(
            [tier("empty", weight=1000, depth=0), tier("busy", weight=1, depth=4)],
            throughput=1,
        )
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["empty"].estimated_drain_ticks, 0)
        self.assertEqual(by_name["busy"].estimated_drain_ticks, 4)


class TestBoundaries(unittest.TestCase):
    def test_depth_equal_to_capacity_is_allowed(self) -> None:
        report = queue_depth([tier("a", capacity=4, depth=4)], throughput=4)
        self.assertEqual(report.tiers[0].drain_ticks, 1)

    def test_zero_capacity_empty_tier_is_allowed(self) -> None:
        report = queue_depth([tier("a", capacity=0, depth=0)], throughput=1)
        self.assertEqual(report.total_ticks, 0)

    def test_minimum_weight_and_throughput(self) -> None:
        report = queue_depth([tier("a", weight=1, depth=1)], throughput=1)
        self.assertEqual(report.throughput, 1)
        self.assertEqual(report.total_ticks, 1)

    def test_throughput_larger_than_total_work(self) -> None:
        report = queue_depth([tier("a", depth=2), tier("b", depth=3)], throughput=10**6)
        self.assertEqual(report.total_ticks, 1)
        self.assertTrue(all(r.drain_ticks == 1 for r in report.tiers))

    def test_threshold_one_starves_on_first_idle_tick(self) -> None:
        report = queue_depth(
            [tier("heavy", weight=5, depth=2), tier("light", weight=1, depth=1)],
            throughput=1,
            starvation_threshold=1,
        )
        self.assertIn("light", report.starved_tiers)


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_results_sorted_by_name_regardless_of_input_order(self) -> None:
        names = ["delta", "alpha", "charlie", "bravo"]
        report = queue_depth([tier(n, depth=1) for n in names], throughput=1)
        self.assertEqual([r.name for r in report.tiers], sorted(names))

    def test_input_order_does_not_change_report(self) -> None:
        a = [tier("x", weight=2, depth=5), tier("y", weight=1, depth=3), tier("z", depth=4)]
        self.assertEqual(
            queue_depth(a, throughput=2),
            queue_depth(list(reversed(a)), throughput=2),
        )

    def test_repeated_calls_are_identical(self) -> None:
        tiers = [tier("a", weight=3, depth=7), tier("b", weight=1, depth=7)]
        self.assertEqual(queue_depth(tiers, throughput=2), queue_depth(tiers, throughput=2))

    def test_input_tiers_are_not_mutated(self) -> None:
        tiers = [tier("b", depth=2), tier("a", depth=2)]
        before = list(tiers)
        queue_depth(tiers, throughput=1)
        self.assertEqual(tiers, before)


class TestInvalidInput(unittest.TestCase):
    def assertRaisesMsg(self, fragment: str, fn, *args, **kwargs) -> None:
        with self.assertRaises(QueueDepthError) as ctx:
            fn(*args, **kwargs)
        self.assertIn(fragment, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))

    def test_tiers_must_be_iterable(self) -> None:
        self.assertRaisesMsg("tiers must be an iterable", queue_depth, 5, 1)
        self.assertRaisesMsg("tiers must be an iterable", queue_depth, "ab", 1)

    def test_non_queuetier_record_rejected(self) -> None:
        self.assertRaisesMsg("tiers[0] must be a QueueTier", queue_depth, [("a", 1)], 1)
        self.assertRaisesMsg("tiers[1] must be a QueueTier", queue_depth, [tier("a"), None], 1)

    def test_empty_name_rejected(self) -> None:
        self.assertRaisesMsg("name must be a non-empty str", queue_depth, [tier("")], 1)

    def test_non_string_name_rejected(self) -> None:
        bad = QueueTier(name=3, weight=1, capacity=1, depth=0)  # type: ignore[arg-type]
        self.assertRaisesMsg("name must be a non-empty str", queue_depth, [bad], 1)

    def test_duplicate_name_rejected(self) -> None:
        self.assertRaisesMsg("duplicate tier name 'a'", queue_depth, [tier("a"), tier("a")], 1)

    def test_weight_below_one_rejected(self) -> None:
        self.assertRaisesMsg("weight must be >= 1", queue_depth, [tier("a", weight=0)], 1)

    def test_negative_capacity_rejected(self) -> None:
        self.assertRaisesMsg("capacity must be >= 0", queue_depth, [tier("a", capacity=-1)], 1)

    def test_negative_depth_rejected(self) -> None:
        self.assertRaisesMsg("depth must be >= 0", queue_depth, [tier("a", depth=-1)], 1)

    def test_depth_over_capacity_rejected(self) -> None:
        self.assertRaisesMsg(
            "depth 5 exceeds capacity 4",
            queue_depth,
            [tier("a", capacity=4, depth=5)],
            1,
        )

    def test_float_fields_rejected(self) -> None:
        self.assertRaisesMsg("weight must be an int, got float", queue_depth, [tier("a", weight=1.0)], 1)  # type: ignore[arg-type]
        self.assertRaisesMsg("depth must be an int, got str", queue_depth, [tier("a", depth="2")], 1)  # type: ignore[arg-type]

    def test_bool_fields_rejected(self) -> None:
        self.assertRaisesMsg("weight must be an int, got bool", queue_depth, [tier("a", weight=True)], 1)  # type: ignore[arg-type]
        self.assertRaisesMsg("throughput must be an int, got bool", queue_depth, [], True)  # type: ignore[arg-type]

    def test_throughput_must_be_positive_int(self) -> None:
        self.assertRaisesMsg("throughput must be >= 1, got 0", queue_depth, [], 0)
        self.assertRaisesMsg("throughput must be an int, got float", queue_depth, [], 1.5)  # type: ignore[arg-type]

    def test_threshold_must_be_positive_int(self) -> None:
        self.assertRaisesMsg(
            "starvation_threshold must be >= 1, got 0",
            queue_depth,
            [],
            1,
            starvation_threshold=0,
        )
        self.assertRaisesMsg(
            "starvation_threshold must be an int",
            queue_depth,
            [],
            1,
            starvation_threshold="3",  # type: ignore[arg-type]
        )

    def test_validation_error_names_offending_tier(self) -> None:
        self.assertRaisesMsg("tier 'bad' depth 3 exceeds capacity 1", queue_depth, [tier("ok"), tier("bad", capacity=1, depth=3)], 1)


class TestPublicApi(unittest.TestCase):
    def test_queuetier_is_frozen(self) -> None:
        t = tier("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            t.depth = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
