import dataclasses
import unittest

from repo_ready.d28a_queue_depth_010 import (
    Arrival,
    QueueDepthError,
    QueueReport,
    Tier,
    TierReport,
    parse_arrivals,
    simulate_queues,
)

TIERS = [Tier("high", capacity=10, weight=3), Tier("low", capacity=5, weight=1)]
ARRIVALS = [Arrival(0, "high", 8), Arrival(0, "low", 2)]


class TestWeightedService(unittest.TestCase):
    def setUp(self) -> None:
        self.report = simulate_queues(TIERS, ARRIVALS, workers=1)
        self.by_name = {tier.name: tier for tier in self.report.tiers}

    def test_report_shape(self) -> None:
        self.assertIsInstance(self.report, QueueReport)
        self.assertEqual([t.name for t in self.report.tiers], ["high", "low"])
        self.assertTrue(all(isinstance(t, TierReport) for t in self.report.tiers))
        self.assertEqual((self.report.horizon, self.report.workers), (1, 1))

    def test_weighted_round_robin_drain(self) -> None:
        # Service order is high, high, low, high, high, high, low, high, high, high.
        self.assertEqual(
            self.by_name["high"],
            TierReport("high", 8, 0, 8, 8, 7, 9, 1, False),
        )
        self.assertEqual(
            self.by_name["low"],
            TierReport("low", 2, 0, 2, 2, 2, 6, 3, True),
        )
        self.assertEqual(self.report.drain_ticks, 9)

    def test_starvation_threshold(self) -> None:
        self.assertEqual(self.report.starved_tiers, ("low",))
        relaxed = simulate_queues(TIERS, ARRIVALS, workers=1, starvation_threshold=4)
        self.assertEqual(relaxed.starved_tiers, ())

    def test_equal_weights_share_workers(self) -> None:
        tiers = [Tier("a", 4), Tier("b", 4)]
        report = simulate_queues(tiers, [Arrival(0, "a", 4), Arrival(0, "b", 4)], workers=2)
        self.assertEqual([t.drain_ticks for t in report.tiers], [3, 3])
        self.assertEqual([t.longest_unserved for t in report.tiers], [0, 0])

    def test_idle_workers_move_to_backlogged_tier(self) -> None:
        report = simulate_queues(TIERS, [Arrival(0, "low", 3)], workers=2)
        self.assertEqual(report.tiers[1].drain_ticks, 1)
        self.assertEqual(report.tiers[0].served, 0)


class TestCapacityAndHorizon(unittest.TestCase):
    def test_overflow_is_dropped(self) -> None:
        tiers = [Tier("q", capacity=2)]
        report = simulate_queues(tiers, [Arrival(0, "q", 5), Arrival(3, "q", 1)], workers=1)
        tier = report.tiers[0]
        self.assertEqual((tier.accepted, tier.dropped, tier.served), (3, 3, 3))
        self.assertEqual(tier.max_depth, 2)
        self.assertEqual(report.total_dropped, 3)

    def test_exact_capacity_boundary(self) -> None:
        report = simulate_queues([Tier("q", capacity=3)], [Arrival(0, "q", 3)], workers=1)
        self.assertEqual((report.tiers[0].dropped, report.tiers[0].max_depth), (0, 3))

    def test_explicit_horizon_shortens_drain(self) -> None:
        report = simulate_queues(
            [Tier("q", capacity=5)], [Arrival(0, "q", 4)], workers=1, horizon=3
        )
        self.assertEqual((report.tiers[0].depth_at_horizon, report.drain_ticks), (1, 1))

    def test_queue_empty_before_horizon(self) -> None:
        report = simulate_queues([Tier("q", 5)], [Arrival(0, "q", 1)], workers=1, horizon=10)
        self.assertEqual((report.tiers[0].depth_at_horizon, report.drain_ticks), (0, 0))

    def test_zero_count_arrival(self) -> None:
        report = simulate_queues([Tier("q", 5)], [Arrival(4, "q", 0)], workers=1)
        self.assertEqual(report.horizon, 5)
        self.assertEqual(report.tiers[0], TierReport("q", 0, 0, 0, 0, 0, 0, 0, False))


class TestEmptyAndDeterminism(unittest.TestCase):
    def test_no_arrivals(self) -> None:
        report = simulate_queues(TIERS, [], workers=1)
        self.assertEqual(report.horizon, 0)
        self.assertEqual(report.drain_ticks, 0)
        self.assertEqual(report.starved_tiers, ())
        self.assertEqual([t.served for t in report.tiers], [0, 0])

    def test_no_tiers(self) -> None:
        self.assertEqual(simulate_queues([], [], workers=1), QueueReport(0, 1, (), 0))

    def test_arrival_order_does_not_matter(self) -> None:
        arrivals = [Arrival(0, "high", 3), Arrival(1, "low", 4), Arrival(0, "high", 6)]
        first = simulate_queues(TIERS, arrivals, workers=1)
        self.assertEqual(first, simulate_queues(TIERS, arrivals[::-1], workers=1))
        self.assertEqual(first, simulate_queues(TIERS, arrivals, workers=1))

    def test_results_are_frozen(self) -> None:
        report = simulate_queues(TIERS, ARRIVALS, workers=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.drain_ticks = 0  # type: ignore[misc]

    def test_inputs_are_not_mutated(self) -> None:
        arrivals = list(ARRIVALS)
        simulate_queues(TIERS, arrivals, workers=1)
        self.assertEqual(arrivals, ARRIVALS)


class TestParseArrivals(unittest.TestCase):
    def test_parses_records(self) -> None:
        records = [{"tick": 0, "tier": "high", "count": 2}, {"tick": 3, "tier": "low", "count": 0}]
        self.assertEqual(
            parse_arrivals(records), (Arrival(0, "high", 2), Arrival(3, "low", 0))
        )

    def test_empty_records(self) -> None:
        self.assertEqual(parse_arrivals([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            ("nope", "records must be a sequence"),
            (["nope"], "records[0] must be a mapping"),
            ([{"tier": "q", "count": 1}], "records[0] is missing 'tick'"),
            ([{"tick": 0, "count": 1}], "records[0] is missing 'tier'"),
            ([{"tick": 0, "tier": "q"}], "records[0] is missing 'count'"),
            ([{"tick": 0, "tier": " ", "count": 1}], "records[0].tier must be a non-empty string"),
            ([{"tick": "0", "tier": "q", "count": 1}], "records[0].tick must be an integer"),
            ([{"tick": True, "tier": "q", "count": 1}], "records[0].tick must be an integer"),
            ([{"tick": -1, "tier": "q", "count": 1}], "records[0].tick must be >= 0"),
            ([{"tick": 0, "tier": "q", "count": 1.5}], "records[0].count must be an integer"),
            ([{"tick": 0, "tier": "q", "count": -2}], "records[0].count must be >= 0"),
        ]
        for records, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(QueueDepthError) as ctx:
                    parse_arrivals(records)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)

    def test_error_does_not_echo_values(self) -> None:
        with self.assertRaises(QueueDepthError) as ctx:
            parse_arrivals([{"tick": "hunter2", "tier": "q", "count": 1}])
        self.assertNotIn("hunter2", str(ctx.exception))


class TestSimulationErrors(unittest.TestCase):
    def assert_error(self, message: str, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("workers", 1)
        with self.assertRaises(QueueDepthError) as ctx:
            simulate_queues(*args, **kwargs)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_tiers(self) -> None:
        self.assert_error("tiers must be a sequence", "abc", [])
        self.assert_error("tiers[0] must be a Tier", [("q", 1, 1)], [])
        self.assert_error("tiers[0].name must be a non-empty string", [Tier("", 1)], [])
        self.assert_error("tiers[1].name is a duplicate tier name", [Tier("q", 1), Tier("q", 2)], [])
        self.assert_error("tiers[0].capacity must be >= 1", [Tier("q", 0)], [])
        self.assert_error("tiers[0].capacity must be an integer", [Tier("q", 2.0)], [])  # type: ignore[arg-type]
        self.assert_error("tiers[0].weight must be >= 1", [Tier("q", 1, 0)], [])
        self.assert_error("tiers[0].weight must be an integer", [Tier("q", 1, True)], [])

    def test_invalid_arrivals(self) -> None:
        self.assert_error("arrivals must be a sequence", TIERS, None)
        self.assert_error("arrivals[0] must be an Arrival", TIERS, [{"tick": 0}])
        self.assert_error("arrivals[0].tier is not a declared tier", TIERS, [Arrival(0, "mid", 1)])
        self.assert_error("arrivals[0].tick must be >= 0", TIERS, [Arrival(-1, "low", 1)])
        self.assert_error("arrivals[0].count must be >= 0", TIERS, [Arrival(0, "low", -1)])

    def test_invalid_settings(self) -> None:
        self.assert_error("workers must be >= 1", TIERS, [], workers=0)
        self.assert_error("workers must be an integer", TIERS, [], workers=1.0)
        self.assert_error("starvation_threshold must be >= 1", TIERS, [], starvation_threshold=0)
        self.assert_error("horizon must be >= 0", TIERS, [], horizon=-1)
        self.assert_error(
            "horizon must be greater than every arrival tick",
            TIERS,
            [Arrival(2, "low", 1)],
            horizon=2,
        )


if __name__ == "__main__":
    unittest.main()
