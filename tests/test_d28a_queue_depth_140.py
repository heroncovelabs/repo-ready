import unittest

from repo_ready.d28a_queue_depth_140 import (
    Arrival,
    QueueDepthError,
    QueueReport,
    Tier,
    simulate_queues,
)


def record(tick: int, tier: str, count: int) -> dict:
    return {"tick": tick, "tier": tier, "count": count}


class TestTier(unittest.TestCase):
    def test_defaults_weight_to_one(self) -> None:
        self.assertEqual(Tier("a", 2), Tier(name="a", capacity=2, weight=1))

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            ("", 1, 1),
            ("   ", 1, 1),
            (3, 1, 1),
            ("a", 0, 1),
            ("a", True, 1),
            ("a", 1.5, 1),
            ("a", 1, 0),
            ("a", 1, "2"),
        ]
        for name, capacity, weight in cases:
            with self.subTest(name=name, capacity=capacity, weight=weight), self.assertRaises(QueueDepthError):
                Tier(name, capacity, weight)

    def test_error_messages_name_the_field(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, r"tier 'a' capacity must be >= 1, got 0"):
            Tier("a", 0)
        with self.assertRaisesRegex(QueueDepthError, r"tier 'a' weight must be an integer, got str"):
            Tier("a", 1, "2")


class TestArrival(unittest.TestCase):
    def test_from_record(self) -> None:
        self.assertEqual(Arrival.from_record(record(2, "a", 0)), Arrival(2, "a", 0))

    def test_rejects_invalid_fields(self) -> None:
        for tick, tier, count in [(-1, "a", 1), (0, "", 1), (0, None, 1), (0, "a", -1), (0, "a", False), (0.0, "a", 1)]:
            with self.subTest(tick=tick, tier=tier, count=count), self.assertRaises(QueueDepthError):
                Arrival(tick, tier, count)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ([0, "a", 1], r"must be a mapping, got list"),
            ({"tick": 0, "tier": "a"}, r"missing field\(s\): count"),
            ({"tier": "a"}, r"missing field\(s\): tick, count"),
            ({**record(0, "a", 1), "eta": 3}, r"unknown field\(s\): eta"),
            (record("0", "a", 1), r"arrival tick must be an integer, got str"),
        ]
        for value, message in cases:
            with self.subTest(value=value), self.assertRaisesRegex(QueueDepthError, message):
                Arrival.from_record(value)


class TestSimulateQueues(unittest.TestCase):
    def test_single_tier_happy_path(self) -> None:
        report = simulate_queues([Tier("a", 5)], [record(0, "a", 3), record(1, "a", 4)], workers=2)
        self.assertIsInstance(report, QueueReport)
        self.assertEqual((report.ticks, report.workers), (2, 2))
        self.assertEqual(report.depth_history, ((1,), (3,)))
        self.assertEqual(report.drain_ticks, 2)
        tier = report.tiers[0]
        self.assertEqual(
            (tier.arrived, tier.accepted, tier.dropped, tier.served, tier.peak_depth, tier.final_depth),
            (7, 7, 0, 4, 5, 3),
        )
        self.assertEqual(tier.drain_ticks, 2)
        self.assertFalse(tier.starved)

    def test_capacity_overflow_is_dropped(self) -> None:
        tier = simulate_queues([Tier("a", 2)], [Arrival(0, "a", 5)], workers=1).tiers[0]
        self.assertEqual((tier.arrived, tier.accepted, tier.dropped), (5, 2, 3))
        self.assertEqual((tier.served, tier.peak_depth, tier.final_depth, tier.drain_ticks), (1, 2, 1, 1))

    def test_weights_split_worker_slots(self) -> None:
        tiers = [Tier("high", 100, weight=3), Tier("low", 100, weight=1)]
        report = simulate_queues(tiers, [record(0, "high", 10), record(0, "low", 10)], workers=4)
        self.assertEqual([tier.served for tier in report.tiers], [3, 1])
        self.assertEqual(report.depth_history, ((7, 9),))

    def test_equal_weights_tie_break_by_tier_order(self) -> None:
        tiers = [Tier("first", 5), Tier("second", 5)]
        report = simulate_queues(tiers, [record(0, "second", 2), record(0, "first", 2)], workers=1)
        self.assertEqual(report.depth_history, ((1, 2),))

    def test_idle_workers_move_to_tiers_with_work(self) -> None:
        tiers = [Tier("high", 10, weight=5), Tier("low", 10, weight=1)]
        report = simulate_queues(tiers, [record(0, "low", 4)], workers=3)
        self.assertEqual(report.depth_history, ((0, 1),))
        self.assertEqual(report.drain_ticks, 1)

    def test_starvation_detection(self) -> None:
        tiers = [Tier("high", 20, weight=5), Tier("low", 20, weight=1)]
        arrivals = [record(0, "high", 10), record(0, "low", 1)]
        report = simulate_queues(tiers, arrivals, workers=1, ticks=6)
        high, low = report.tiers
        self.assertEqual(low.longest_unserved_streak, 3)
        self.assertTrue(low.starved)
        self.assertEqual(high.longest_unserved_streak, 1)
        self.assertFalse(high.starved)
        self.assertEqual(report.starved_tiers, ("low",))
        self.assertEqual((high.served, high.final_depth, low.served, low.final_depth), (5, 5, 1, 0))
        self.assertEqual((high.drain_ticks, low.drain_ticks, report.drain_ticks), (5, 0, 5))

    def test_starvation_threshold_is_inclusive_boundary(self) -> None:
        tiers = [Tier("high", 20, weight=5), Tier("low", 20, weight=1)]
        arrivals = [record(0, "high", 10), record(0, "low", 1)]
        self.assertEqual(simulate_queues(tiers, arrivals, workers=1, ticks=6, starvation_threshold=4).starved_tiers, ())

    def test_drain_ticks_per_tier(self) -> None:
        tiers = [Tier("a", 10, weight=1), Tier("b", 10, weight=1)]
        report = simulate_queues(tiers, [record(0, "a", 1), record(0, "b", 5)], workers=1, ticks=1)
        self.assertEqual(report.depth_history, ((0, 5),))
        self.assertEqual([tier.drain_ticks for tier in report.tiers], [0, 5])
        self.assertEqual(report.drain_ticks, 5)

    def test_empty_arrivals(self) -> None:
        report = simulate_queues([Tier("a", 1)], [], workers=1)
        self.assertEqual((report.ticks, report.depth_history, report.drain_ticks), (0, (), 0))
        tier = report.tiers[0]
        self.assertEqual((tier.arrived, tier.served, tier.peak_depth, tier.starved), (0, 0, 0, False))

    def test_explicit_horizon_without_arrivals(self) -> None:
        report = simulate_queues([Tier("a", 1), Tier("b", 1)], iter(()), workers=1, ticks=3)
        self.assertEqual(report.depth_history, ((0, 0),) * 3)

    def test_boundary_values(self) -> None:
        report = simulate_queues([Tier("a", 1)], [record(2, "a", 0), record(2, "a", 1)], workers=1, ticks=3)
        self.assertEqual(report.depth_history, ((0,), (0,), (0,)))
        self.assertEqual((report.tiers[0].accepted, report.tiers[0].dropped), (1, 0))

    def test_mixed_and_duplicate_records_are_summed(self) -> None:
        report = simulate_queues([Tier("a", 10)], [record(0, "a", 2), Arrival(0, "a", 1)], workers=1)
        self.assertEqual(report.tiers[0].arrived, 3)
        self.assertEqual(report.depth_history, ((2,),))

    def test_output_is_independent_of_record_order(self) -> None:
        tiers = [Tier("x", 4, weight=2), Tier("y", 3), Tier("z", 2, weight=3)]
        arrivals = [record(0, "x", 5), record(1, "y", 2), record(0, "z", 1), record(2, "x", 3), record(1, "y", 2)]
        expected = simulate_queues(tiers, arrivals, workers=2)
        self.assertEqual(simulate_queues(tiers, list(reversed(arrivals)), workers=2), expected)
        self.assertEqual(simulate_queues(tiers, arrivals, workers=2), expected)
        self.assertEqual([tier.name for tier in expected.tiers], ["x", "y", "z"])

    def test_inputs_are_not_mutated(self) -> None:
        tiers = [Tier("a", 3)]
        arrivals = [record(0, "a", 2)]
        simulate_queues(tiers, arrivals, workers=1)
        self.assertEqual(tiers, [Tier("a", 3)])
        self.assertEqual(arrivals, [record(0, "a", 2)])

    def test_rejects_invalid_parameters(self) -> None:
        tiers = [Tier("a", 1)]
        cases = [
            ({"tiers": []}, r"at least one tier is required"),
            ({"tiers": "a"}, r"tiers must be a sequence of Tier, got str"),
            ({"tiers": [{"name": "a"}]}, r"tiers must contain Tier instances, got dict"),
            ({"tiers": [Tier("a", 1), Tier("a", 2)]}, r"duplicate tier name: 'a'"),
            ({"workers": 0}, r"workers must be >= 1, got 0"),
            ({"workers": True}, r"workers must be an integer, got bool"),
            ({"ticks": -1}, r"ticks must be >= 0, got -1"),
            ({"starvation_threshold": 0}, r"starvation_threshold must be >= 1, got 0"),
            ({"arrivals": {"tick": 0}}, r"arrivals must be an iterable of records, got dict"),
            ({"arrivals": "abc"}, r"arrivals must be an iterable of records, got str"),
            ({"arrivals": None}, r"arrivals must be an iterable of records, got NoneType"),
            ({"arrivals": [record(0, "b", 1)]}, r"unknown tier: 'b'"),
            ({"arrivals": [record(3, "a", 1)], "ticks": 3}, r"arrival tick 3 is outside the 3-tick horizon"),
            ({"arrivals": ["bad"]}, r"arrival record must be a mapping, got str"),
        ]
        for overrides, message in cases:
            kwargs = {"tiers": tiers, "arrivals": [], "workers": 1, **overrides}
            with self.subTest(overrides=overrides), self.assertRaisesRegex(QueueDepthError, message):
                simulate_queues(kwargs.pop("tiers"), kwargs.pop("arrivals"), **kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))


if __name__ == "__main__":
    unittest.main()
