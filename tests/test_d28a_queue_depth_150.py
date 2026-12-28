import dataclasses
import unittest

from repo_ready.d28a_queue_depth_150 import (
    Arrival,
    QueueDepthError,
    QueueReport,
    Tier,
    TierReport,
    estimate_drain_ticks,
    parse_arrivals,
    simulate,
)

HI = Tier("hi", capacity=10, weight=3)
LO = Tier("lo", capacity=10, weight=1)


class TestDataclasses(unittest.TestCase):
    def test_valid_tier_and_arrival(self) -> None:
        self.assertEqual(Tier("a", 1, 1), Tier("a", 1, 1))
        self.assertEqual(Arrival(0, "a").count, 1)

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            HI.weight = 5  # type: ignore[misc]

    def test_invalid_tier(self) -> None:
        cases = [
            (("", 1, 1), "tier name must be a non-empty string"),
            (("  ", 1, 1), "tier name must be a non-empty string"),
            ((3, 1, 1), "tier name must be a non-empty string"),
            (("a", 0, 1), "tier 'a' capacity must be >= 1, got 0"),
            (("a", 1, 0), "tier 'a' weight must be >= 1, got 0"),
            (("a", True, 1), "tier 'a' capacity must be an int, got bool"),
            (("a", 1, 1.5), "tier 'a' weight must be an int, got float"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                with self.assertRaises(QueueDepthError) as ctx:
                    Tier(*args)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)

    def test_invalid_arrival(self) -> None:
        cases = [
            ((-1, "a", 1), "arrival tick must be >= 0, got -1"),
            ((0, "", 1), "arrival tier must be a non-empty string"),
            ((0, "a", 0), "arrival count must be >= 1, got 0"),
            (("0", "a", 1), "arrival tick must be an int, got str"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                with self.assertRaises(QueueDepthError) as ctx:
                    Arrival(*args)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))


class TestParseArrivals(unittest.TestCase):
    def test_happy_path(self) -> None:
        records = [{"tick": 2, "tier": "lo"}, {"tick": 0, "tier": "hi", "count": 3}]
        self.assertEqual(
            parse_arrivals(records),
            (Arrival(2, "lo", 1), Arrival(0, "hi", 3)),
        )

    def test_empty(self) -> None:
        self.assertEqual(parse_arrivals([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            ([["tick", 0]], "record 0: must be a mapping"),
            ([{"tier": "a"}], "record 0: missing field 'tick'"),
            ([{"tick": 0, "tier": "a"}, {"tick": 1}], "record 1: missing field 'tier'"),
            ([{"tick": 0, "tier": "a", "size": 2}], "record 0: unknown field 'size'"),
            ([{"tick": None, "tier": "a"}], "record 0: arrival tick must be an int, got NoneType"),
            ([{"tick": 0, "tier": "a", "count": -2}], "record 0: arrival count must be >= 1, got -2"),
        ]
        for records, message in cases:
            with self.subTest(records=records):
                with self.assertRaises(QueueDepthError) as ctx:
                    parse_arrivals(records)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestSimulate(unittest.TestCase):
    def test_weighted_service_and_drain(self) -> None:
        report = simulate(
            [HI, LO],
            [Arrival(0, "hi", 4), Arrival(0, "lo", 4)],
            workers=1,
            starvation_threshold=3,
        )
        self.assertEqual(report.ticks, 1)
        self.assertEqual(
            report.tiers,
            (
                TierReport("hi", 4, 0, 1, 3, 4, 0, False, 4),
                TierReport("lo", 4, 0, 0, 4, 4, 1, False, 7),
            ),
        )
        self.assertEqual(report.drain_ticks, 7)
        self.assertEqual(report.starved_tiers, ())

    def test_weights_split_slots_proportionally(self) -> None:
        report = simulate(
            [HI, LO],
            [Arrival(0, "hi", 10), Arrival(0, "lo", 10)],
            workers=4,
            starvation_threshold=1,
            ticks=2,
        )
        self.assertEqual([t.served for t in report.tiers], [6, 2])
        self.assertEqual([t.final_depth for t in report.tiers], [4, 8])

    def test_capacity_drops_overflow(self) -> None:
        small = Tier("small", capacity=3, weight=1)
        report = simulate(
            [small],
            [Arrival(0, "small", 5), Arrival(1, "small", 2)],
            workers=1,
            starvation_threshold=1,
        )
        (tier,) = report.tiers
        self.assertEqual((tier.accepted, tier.dropped), (4, 3))
        self.assertEqual((tier.served, tier.final_depth, tier.peak_depth), (2, 2, 3))
        self.assertEqual(report.drain_ticks, 2)

    def test_starvation_detection_threshold(self) -> None:
        tiers = [Tier("hi", capacity=20, weight=9), Tier("lo", capacity=20, weight=1)]
        arrivals = [Arrival(0, "hi", 10), Arrival(0, "lo", 1)]
        report = simulate(tiers, arrivals, workers=1, starvation_threshold=5, ticks=10)
        self.assertEqual([t.max_wait_ticks for t in report.tiers], [1, 5])
        self.assertEqual(report.starved_tiers, ("lo",))
        relaxed = simulate(tiers, arrivals, workers=1, starvation_threshold=6, ticks=10)
        self.assertEqual(relaxed.starved_tiers, ())

    def test_empty_arrivals(self) -> None:
        report = simulate([HI, LO], [], workers=2, starvation_threshold=1)
        self.assertEqual(report.ticks, 0)
        self.assertEqual(report.drain_ticks, 0)
        self.assertEqual([t.name for t in report.tiers], ["hi", "lo"])
        self.assertTrue(all(t.accepted == t.final_depth == 0 for t in report.tiers))

    def test_explicit_ticks_extend_window(self) -> None:
        report = simulate([LO], [Arrival(0, "lo", 3)], workers=1, starvation_threshold=1, ticks=5)
        self.assertEqual(report, QueueReport(5, (TierReport("lo", 3, 0, 3, 0, 3, 0, False, 0),), 0))

    def test_tie_goes_to_first_declared_tier(self) -> None:
        a, b = Tier("a", 5, 1), Tier("b", 5, 1)
        arrivals = [Arrival(0, "b", 1), Arrival(0, "a", 1)]
        report = simulate([b, a], arrivals, workers=1, starvation_threshold=1)
        self.assertEqual([(t.name, t.served) for t in report.tiers], [("b", 1), ("a", 0)])
        self.assertEqual(report.starved_tiers, ("a",))

    def test_deterministic_and_order_independent(self) -> None:
        arrivals = [Arrival(t % 3, "hi" if t % 2 else "lo", t + 1) for t in range(6)]
        first = simulate([HI, LO], arrivals, workers=2, starvation_threshold=2)
        self.assertEqual(first, simulate([HI, LO], list(reversed(arrivals)), workers=2, starvation_threshold=2))
        self.assertEqual(first, simulate([HI, LO], arrivals, workers=2, starvation_threshold=2))

    def test_does_not_mutate_inputs(self) -> None:
        tiers = [HI, LO]
        arrivals = [Arrival(0, "hi", 2)]
        simulate(tiers, arrivals, workers=1, starvation_threshold=1)
        self.assertEqual(tiers, [HI, LO])
        self.assertEqual(arrivals, [Arrival(0, "hi", 2)])

    def test_invalid_parameters(self) -> None:
        cases = [
            (([], []), {"workers": 1, "starvation_threshold": 1}, "at least one tier is required"),
            (([HI, HI], []), {"workers": 1, "starvation_threshold": 1}, "duplicate tier name 'hi'"),
            ((["hi"], []), {"workers": 1, "starvation_threshold": 1}, "tiers must be Tier instances"),
            (([HI], []), {"workers": 0, "starvation_threshold": 1}, "workers must be >= 1, got 0"),
            (([HI], []), {"workers": 1, "starvation_threshold": 0}, "starvation_threshold must be >= 1, got 0"),
            (([HI], []), {"workers": 1, "starvation_threshold": 1, "ticks": -1}, "ticks must be >= 0, got -1"),
            (
                ([HI], [{"tick": 0, "tier": "hi"}]),
                {"workers": 1, "starvation_threshold": 1},
                "arrivals must be Arrival instances",
            ),
            (
                ([HI], [Arrival(1, "mid")]),
                {"workers": 1, "starvation_threshold": 1},
                "arrival at tick 1 names unknown tier 'mid'",
            ),
            (
                ([HI], [Arrival(3, "hi")]),
                {"workers": 1, "starvation_threshold": 1, "ticks": 3},
                "arrival at tick 3 is outside the 3-tick window",
            ),
        ]
        for args, kwargs, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(QueueDepthError) as ctx:
                    simulate(*args, **kwargs)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestEstimateDrainTicks(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(
            estimate_drain_ticks([HI, LO], {"lo": 4, "hi": 3}, workers=1),
            {"hi": 4, "lo": 7},
        )

    def test_missing_tiers_start_empty(self) -> None:
        self.assertEqual(estimate_drain_ticks([HI, LO], {"lo": 2}, workers=1), {"hi": 0, "lo": 2})
        self.assertEqual(estimate_drain_ticks([HI, LO], {}, workers=3), {"hi": 0, "lo": 0})

    def test_spare_workers_drain_in_one_tick(self) -> None:
        self.assertEqual(estimate_drain_ticks([HI, LO], {"hi": 10, "lo": 10}, workers=20), {"hi": 1, "lo": 1})

    def test_invalid_depths(self) -> None:
        cases = [
            ({"mid": 1}, "unknown tier 'mid' in depths"),
            ({"hi": -1}, "depth of tier 'hi' must be >= 0, got -1"),
            ({"hi": 11}, "depth of tier 'hi' exceeds capacity 10, got 11"),
            ({"lo": "3"}, "depth of tier 'lo' must be an int, got str"),
        ]
        for depths, message in cases:
            with self.subTest(depths=depths):
                with self.assertRaises(QueueDepthError) as ctx:
                    estimate_drain_ticks([HI, LO], depths, workers=1)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)

    def test_invalid_workers(self) -> None:
        with self.assertRaises(QueueDepthError) as ctx:
            estimate_drain_ticks([HI], {}, workers=False)
        self.assertEqual(str(ctx.exception), "workers must be an int, got bool")


if __name__ == "__main__":
    unittest.main()
