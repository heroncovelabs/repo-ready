import dataclasses
import unittest

from repo_ready.d28a_queue_depth_050 import (
    Arrival,
    QueueDepthError,
    SimulationResult,
    Tier,
    TierReport,
    estimate_drain_ticks,
    parse_arrival,
    simulate_queues,
)

TIERS = [Tier("high", 10, 3), Tier("low", 10, 1)]


class TestSimulateHappyPath(unittest.TestCase):
    def test_weighted_service_and_drain(self) -> None:
        arrivals = [Arrival(0, "high", 8), {"tick": 0, "tier": "low", "count": 4}]
        result = simulate_queues(TIERS, arrivals, ticks=2, service_rate=2)
        self.assertEqual(
            result,
            SimulationResult(
                ticks=2,
                tiers=(
                    TierReport("high", 8, 0, 3, 5, 8, 0, False, 3),
                    TierReport("low", 4, 0, 1, 3, 4, 1, False, 4),
                ),
            ),
        )
        self.assertEqual(result.drain_ticks, 4)
        self.assertEqual(result.total_dropped, 0)
        self.assertEqual(result.starved_tiers, ())

    def test_capacity_overflow_is_dropped(self) -> None:
        tiers = [Tier("only", 3)]
        result = simulate_queues(
            tiers, [Arrival(0, "only", 5), Arrival(1, "only", 2)], ticks=2, service_rate=1
        )
        report = result.tiers[0]
        self.assertEqual((report.accepted, report.dropped, report.served), (4, 3, 2))
        self.assertEqual((report.final_depth, report.max_depth), (2, 3))
        self.assertEqual(result.total_dropped, 3)

    def test_starvation_detected_for_light_tier(self) -> None:
        tiers = [Tier("a", 5, 9), Tier("b", 5, 1)]
        arrivals = [Arrival(0, "a", 5), Arrival(0, "b", 5), Arrival(3, "a", 5)]
        result = simulate_queues(tiers, arrivals, ticks=6, service_rate=1)
        b = result.tiers[1]
        self.assertEqual(b.max_idle_streak, 5)
        self.assertTrue(b.starved)
        self.assertEqual(result.starved_tiers, ("b",))
        self.assertEqual(result.tiers[0].dropped, 2)

    def test_starvation_threshold_is_inclusive(self) -> None:
        tiers = [Tier("a", 5, 9), Tier("b", 5, 1)]
        arrivals = [Arrival(0, "a", 5), Arrival(0, "b", 5)]
        at = simulate_queues(tiers, arrivals, ticks=6, service_rate=1, starvation_ticks=5)
        above = simulate_queues(tiers, arrivals, ticks=6, service_rate=1, starvation_ticks=6)
        self.assertEqual(at.starved_tiers, ("b",))
        self.assertEqual(above.starved_tiers, ())

    def test_ample_service_drains_within_tick(self) -> None:
        result = simulate_queues(
            TIERS, [Arrival(0, "high", 4), Arrival(0, "low", 4)], ticks=1, service_rate=100
        )
        self.assertEqual([r.served for r in result.tiers], [4, 4])
        self.assertEqual([r.final_depth for r in result.tiers], [0, 0])
        self.assertEqual(result.drain_ticks, 0)

    def test_arrival_order_does_not_change_result(self) -> None:
        arrivals = [Arrival(1, "low", 3), Arrival(0, "high", 6), Arrival(0, "low", 2)]
        first = simulate_queues(TIERS, arrivals, ticks=3, service_rate=2)
        second = simulate_queues(TIERS, list(reversed(arrivals)), ticks=3, service_rate=2)
        self.assertEqual(first, second)
        self.assertEqual([r.name for r in first.tiers], ["high", "low"])

    def test_result_is_frozen(self) -> None:
        result = simulate_queues(TIERS, [], ticks=1, service_rate=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.ticks = 5  # type: ignore[misc]


class TestSimulateEdgeCases(unittest.TestCase):
    def test_no_arrivals(self) -> None:
        result = simulate_queues(TIERS, [], ticks=3, service_rate=2)
        for report in result.tiers:
            self.assertEqual(report, TierReport(report.name, 0, 0, 0, 0, 0, 0, False, 0))
        self.assertEqual(result.drain_ticks, 0)

    def test_zero_ticks(self) -> None:
        result = simulate_queues(TIERS, [], ticks=0, service_rate=1)
        self.assertEqual(result.ticks, 0)
        self.assertEqual(len(result.tiers), 2)

    def test_zero_capacity_drops_everything(self) -> None:
        result = simulate_queues([Tier("x", 0)], [Arrival(0, "x", 7)], ticks=1, service_rate=1)
        self.assertEqual((result.tiers[0].accepted, result.tiers[0].dropped), (0, 7))

    def test_zero_service_rate_never_drains(self) -> None:
        result = simulate_queues(
            TIERS, [Arrival(0, "high", 1)], ticks=3, service_rate=0, starvation_ticks=3
        )
        high, low = result.tiers
        self.assertEqual((high.max_idle_streak, high.starved, high.drain_ticks), (3, True, None))
        self.assertEqual(low.drain_ticks, 0)
        self.assertIsNone(result.drain_ticks)

    def test_zero_count_arrival_is_allowed(self) -> None:
        result = simulate_queues(TIERS, [Arrival(0, "low", 0)], ticks=1, service_rate=1)
        self.assertEqual(result.tiers[1].accepted, 0)

    def test_last_tick_is_valid(self) -> None:
        result = simulate_queues(TIERS, [Arrival(4, "low", 1)], ticks=5, service_rate=1)
        self.assertEqual(result.tiers[1].served, 1)


class TestEstimateDrainTicks(unittest.TestCase):
    def test_weighted_estimate(self) -> None:
        self.assertEqual(estimate_drain_ticks(TIERS, {"high": 6, "low": 6}, 4), {"high": 2, "low": 3})

    def test_missing_tiers_are_empty(self) -> None:
        self.assertEqual(estimate_drain_ticks(TIERS, {"low": 3}, 1), {"high": 0, "low": 3})

    def test_empty_depths(self) -> None:
        self.assertEqual(estimate_drain_ticks(TIERS, {}, 0), {"high": 0, "low": 0})

    def test_zero_rate(self) -> None:
        self.assertEqual(estimate_drain_ticks(TIERS, {"high": 1}, 0), {"high": None, "low": 0})

    def test_invalid_depths(self) -> None:
        cases = [
            ({"mid": 1}, "depths reference unknown tiers: mid"),
            ({"high": -1}, "depth of tier 'high' must be >= 0, got -1"),
            ({"high": 1.5}, "depth of tier 'high' must be an integer, got float"),
            ({"high": 11}, "depth of tier 'high' (11) exceeds capacity 10"),
        ]
        for depths, message in cases:
            with self.subTest(depths=depths):
                with self.assertRaises(QueueDepthError) as ctx:
                    estimate_drain_ticks(TIERS, depths, 1)
                self.assertEqual(str(ctx.exception), message)


class TestParseArrival(unittest.TestCase):
    def test_mapping_and_instance(self) -> None:
        self.assertEqual(parse_arrival({"tick": 1, "tier": "a", "count": 2}), Arrival(1, "a", 2))
        self.assertEqual(parse_arrival(Arrival(0, "b", 0)), Arrival(0, "b", 0))

    def test_malformed_records(self) -> None:
        cases = [
            ({"tick": 0, "tier": "a"}, "arrivals[3] is missing keys: count"),
            ({"tick": 0, "tier": "a", "count": 1, "x": 1}, "arrivals[3] has unknown keys: x"),
            ({"tick": 0, "tier": "", "count": 1}, "arrivals[3].tier must be a non-empty string"),
            ({"tick": 0, "tier": 5, "count": 1}, "arrivals[3].tier must be a non-empty string"),
            ({"tick": -1, "tier": "a", "count": 1}, "arrivals[3].tick must be >= 0, got -1"),
            ({"tick": True, "tier": "a", "count": 1}, "arrivals[3].tick must be an integer, got bool"),
            ({"tick": 0, "tier": "a", "count": "2"}, "arrivals[3].count must be an integer, got str"),
            (("0", "a", 1), "arrivals[3] must be an Arrival or mapping, got tuple"),
        ]
        for record, message in cases:
            with self.subTest(record=record):
                with self.assertRaises(QueueDepthError) as ctx:
                    parse_arrival(record, 3)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestSimulateErrors(unittest.TestCase):
    def assert_error(self, message: str, tiers=TIERS, arrivals=(), **kwargs) -> None:
        params = {"ticks": 2, "service_rate": 1, **kwargs}
        with self.assertRaises(QueueDepthError) as ctx:
            simulate_queues(tiers, arrivals, **params)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_tiers(self) -> None:
        self.assert_error("tiers must not be empty", tiers=[])
        self.assert_error("tiers[0] must be a Tier, got str", tiers=["high"])
        self.assert_error("tiers[1].name must be a non-empty string", tiers=[Tier("a", 1), Tier(" ", 1)])
        self.assert_error("duplicate tier name 'a'", tiers=[Tier("a", 1), Tier("a", 2)])
        self.assert_error("tier 'a' capacity must be >= 0, got -1", tiers=[Tier("a", -1)])
        self.assert_error("tier 'a' weight must be >= 1, got 0", tiers=[Tier("a", 1, 0)])
        self.assert_error("tier 'a' weight must be an integer, got float", tiers=[Tier("a", 1, 1.0)])

    def test_invalid_parameters(self) -> None:
        self.assert_error("ticks must be >= 0, got -1", ticks=-1)
        self.assert_error("service_rate must be >= 0, got -2", service_rate=-2)
        self.assert_error("starvation_ticks must be >= 1, got 0", starvation_ticks=0)
        self.assert_error("ticks must be an integer, got NoneType", ticks=None)

    def test_invalid_arrivals(self) -> None:
        self.assert_error(
            "arrivals[1] references unknown tier 'mid'",
            arrivals=[Arrival(0, "low", 1), Arrival(0, "mid", 1)],
        )
        self.assert_error(
            "arrivals[0].tick must be < ticks (2), got 2", arrivals=[Arrival(2, "low", 1)]
        )
        self.assert_error(
            "arrivals[0].tick must be < ticks (0), got 0", arrivals=[Arrival(0, "low", 1)], ticks=0
        )
        self.assert_error("arrivals[0] is missing keys: tick", arrivals=[{"tier": "low", "count": 1}])


if __name__ == "__main__":
    unittest.main()
