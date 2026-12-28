import dataclasses
import unittest

from repo_ready.d28a_queue_depth_110 import (
    DrainEstimate,
    QueueDepthError,
    SimulationResult,
    Tier,
    TierReport,
    estimate_drain,
    simulate,
)


class TestTierValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        tier = Tier("q", 4)
        self.assertEqual((tier.weight, tier.depth), (1, 0))

    def test_boundary_values_accepted(self) -> None:
        tier = Tier("q", capacity=1, weight=1, depth=1)
        self.assertEqual(tier.depth, tier.capacity)

    def test_invalid_fields(self) -> None:
        cases = [
            ({"name": ""}, "tier name must be a non-empty string"),
            ({"name": "  "}, "tier name must be a non-empty string"),
            ({"name": 3}, "tier name must be a non-empty string"),
            ({"capacity": 0}, "tier 'q': capacity must be >= 1, got 0"),
            ({"capacity": 2.0}, "tier 'q': capacity must be an integer, got float"),
            ({"weight": 0}, "tier 'q': weight must be >= 1, got 0"),
            ({"weight": True}, "tier 'q': weight must be an integer, got bool"),
            ({"depth": -1}, "tier 'q': depth must be >= 0, got -1"),
            ({"depth": 6}, "tier 'q': depth 6 exceeds capacity 5"),
        ]
        for overrides, message in cases:
            fields = {"name": "q", "capacity": 5, **overrides}
            with self.subTest(overrides=overrides):
                with self.assertRaises(QueueDepthError) as ctx:
                    Tier(**fields)
                self.assertEqual(str(ctx.exception), message)
                self.assertIsInstance(ctx.exception, ValueError)

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Tier("q", 1).depth = 1  # type: ignore[misc]


class TestSimulate(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(simulate([], [], workers=1), SimulationResult(0, ()))
        result = simulate([Tier("q", 3, depth=2)], [], workers=1)
        self.assertEqual(result.ticks, 0)
        self.assertEqual(result.tiers, (TierReport("q", 2, 0, 0, 0, False),))

    def test_empty_records_are_idle_ticks(self) -> None:
        result = simulate([Tier("q", 3, depth=2)], [{}, {}, {}], workers=1)
        self.assertEqual(result.tiers, (TierReport("q", 0, 2, 0, 0, False),))
        self.assertEqual(result.ticks, 3)

    def test_capacity_overflow_is_dropped(self) -> None:
        result = simulate([Tier("q", 2)], [{"q": 5}, {}], workers=1)
        self.assertEqual(result.tiers, (TierReport("q", 0, 2, 3, 0, False),))
        self.assertEqual((result.total_served, result.total_dropped), (2, 3))

    def test_exact_capacity_drops_nothing(self) -> None:
        result = simulate([Tier("q", 2)], [{"q": 2}], workers=2)
        self.assertEqual(result.tiers, (TierReport("q", 0, 2, 0, 0, False),))

    def test_weighted_share(self) -> None:
        tiers = [Tier("low", 10, 1, 10), Tier("high", 10, 3, 10)]
        result = simulate(tiers, [{}] * 8, workers=1)
        self.assertEqual([r.name for r in result.tiers], ["high", "low"])
        self.assertEqual([r.served for r in result.tiers], [6, 2])
        self.assertEqual(result.total_depth, 12)

    def test_workers_exceeding_backlog(self) -> None:
        tiers = [Tier("a", 5, depth=1), Tier("b", 5, depth=2)]
        result = simulate(tiers, [{}], workers=10)
        self.assertEqual([(r.depth, r.served) for r in result.tiers], [(0, 1), (0, 2)])

    def test_starvation_detected(self) -> None:
        tiers = [Tier("bulk", 5, 1, 5), Tier("urgent", 5, 10, 5)]
        result = simulate(tiers, [{"bulk": 1, "urgent": 1}] * 30, workers=1)
        urgent, bulk = result.tiers
        self.assertEqual(urgent.name, "urgent")
        self.assertEqual((urgent.longest_wait, urgent.starved), (1, False))
        self.assertEqual((bulk.longest_wait, bulk.starved), (10, True))
        self.assertEqual(result.starved, ("bulk",))

    def test_starvation_threshold_boundary(self) -> None:
        tiers = [Tier("bulk", 5, 1, 5), Tier("urgent", 5, 10, 5)]
        arrivals = [{"bulk": 1, "urgent": 1}] * 30
        self.assertEqual(simulate(tiers, arrivals, 1, starvation_ticks=10).starved, ("bulk",))
        self.assertEqual(simulate(tiers, arrivals, 1, starvation_ticks=11).starved, ())

    def test_empty_tier_never_starves(self) -> None:
        tiers = [Tier("busy", 5, 5, 5), Tier("idle", 5, 1)]
        result = simulate(tiers, [{"busy": 1}] * 10, workers=1, starvation_ticks=1)
        self.assertEqual(result.starved, ())

    def test_ordering_is_deterministic(self) -> None:
        tiers = [Tier("b", 4, 2, 4), Tier("a", 4, 2, 4), Tier("c", 4, 5, 4)]
        arrivals = [{"a": 1, "c": 2}, {"b": 3}, {}]
        first = simulate(tiers, arrivals, workers=2)
        self.assertEqual([r.name for r in first.tiers], ["c", "a", "b"])
        self.assertEqual(first, simulate(list(reversed(tiers)), iter(arrivals), workers=2))

    def test_does_not_mutate_inputs(self) -> None:
        tiers = [Tier("q", 3, depth=3)]
        arrivals = [{"q": 1}]
        simulate(tiers, arrivals, workers=1)
        self.assertEqual(tiers, [Tier("q", 3, depth=3)])
        self.assertEqual(arrivals, [{"q": 1}])

    def test_invalid_parameters(self) -> None:
        tiers = [Tier("q", 3)]
        cases = [
            (lambda: simulate(tiers, [], workers=0), "workers must be >= 1, got 0"),
            (lambda: simulate(tiers, [], workers="2"), "workers must be an integer, got str"),
            (
                lambda: simulate(tiers, [], workers=1, starvation_ticks=0),
                "starvation_ticks must be >= 1, got 0",
            ),
            (lambda: simulate(["q"], [], workers=1), "expected Tier, got str"),
            (lambda: simulate([Tier("q", 1), Tier("q", 2)], [], 1), "duplicate tier name: 'q'"),
        ]
        for call, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(QueueDepthError) as ctx:
                    call()
                self.assertEqual(str(ctx.exception), message)

    def test_malformed_arrival_records(self) -> None:
        tiers = [Tier("q", 3)]
        cases = [
            ({"q": 1}, "arrivals must be a sequence of per-tick mappings"),
            ("q", "arrivals must be a sequence of per-tick mappings"),
            ([{"q": 1}, ["q"]], "arrivals[1] must be a mapping, got list"),
            ([{"x": 1}], "arrivals[0]: unknown tier 'x'"),
            ([{}, {"q": -1}], "arrivals[1]['q'] must be >= 0, got -1"),
            ([{"q": 1.5}], "arrivals[0]['q'] must be an integer, got float"),
            ([{"q": None}], "arrivals[0]['q'] must be an integer, got NoneType"),
        ]
        for arrivals, message in cases:
            with self.subTest(arrivals=arrivals):
                with self.assertRaises(QueueDepthError) as ctx:
                    simulate(tiers, arrivals, workers=1)
                self.assertEqual(str(ctx.exception), message)


class TestEstimateDrain(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(estimate_drain([], workers=1), DrainEstimate(0, ()))
        self.assertEqual(
            estimate_drain([Tier("q", 3)], workers=1), DrainEstimate(0, (("q", 0),))
        )

    def test_weighted_drain(self) -> None:
        tiers = [Tier("low", 10, 1, 10), Tier("high", 10, 3, 10)]
        self.assertEqual(
            estimate_drain(tiers, workers=1),
            DrainEstimate(20, (("high", 13), ("low", 20))),
        )
        self.assertEqual(
            estimate_drain(tiers, workers=3),
            DrainEstimate(7, (("high", 5), ("low", 7))),
        )

    def test_empty_tier_drains_at_zero(self) -> None:
        tiers = [Tier("full", 4, 1, 4), Tier("empty", 4, 9)]
        self.assertEqual(
            estimate_drain(tiers, workers=2),
            DrainEstimate(2, (("empty", 0), ("full", 2))),
        )

    def test_single_item_boundary(self) -> None:
        self.assertEqual(
            estimate_drain([Tier("q", 1, depth=1)], workers=1), DrainEstimate(1, (("q", 1),))
        )

    def test_matches_simulation(self) -> None:
        tiers = [Tier("a", 9, 2, 9), Tier("b", 7, 1, 7)]
        estimate = estimate_drain(tiers, workers=2)
        result = simulate(tiers, [{}] * estimate.ticks, workers=2)
        self.assertEqual(result.total_depth, 0)
        self.assertGreater(simulate(tiers, [{}] * (estimate.ticks - 1), 2).total_depth, 0)

    def test_invalid_parameters(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, r"^workers must be >= 1, got -1$"):
            estimate_drain([Tier("q", 1)], workers=-1)
        with self.assertRaisesRegex(QueueDepthError, r"^expected Tier, got dict$"):
            estimate_drain([{"name": "q"}], workers=1)


if __name__ == "__main__":
    unittest.main()
