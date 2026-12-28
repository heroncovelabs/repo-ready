import dataclasses
import unittest

from repo_ready.d28a_queue_depth_170 import (
    Arrival,
    QueueDepthError,
    SimulationResult,
    Tier,
    TierReport,
    order_tiers,
    parse_arrivals,
    simulate,
)

HIGH = Tier("high", weight=3, capacity=10)
LOW = Tier("low", weight=1, capacity=10)


def run(tiers, arrivals, *, workers=1, ticks=4, starvation_ticks=2) -> SimulationResult:
    return simulate(
        tiers, arrivals, workers=workers, ticks=ticks, starvation_ticks=starvation_ticks
    )


def report(result: SimulationResult, name: str) -> TierReport:
    return next(item for item in result.tiers if item.name == name)


class TestSimulateHappyPath(unittest.TestCase):
    def setUp(self) -> None:
        self.result = run([LOW, HIGH], [Arrival("high", 0, 4), Arrival("low", 0, 2)])

    def test_weighted_service_and_backlog(self) -> None:
        self.assertEqual(
            self.result.tiers,
            (
                TierReport("high", 3, 10, 4, 0, 3, 1, 4, 1, False, 1),
                TierReport("low", 1, 10, 2, 0, 1, 1, 2, 2, True, 2),
            ),
        )

    def test_summary_properties(self) -> None:
        self.assertEqual(self.result.total_backlog, 2)
        self.assertEqual(self.result.drain_ticks, 2)
        self.assertEqual(self.result.starved_tiers, ("low",))
        self.assertEqual((self.result.ticks, self.result.workers), (4, 1))

    def test_multiple_workers_share_a_tick(self) -> None:
        result = run([HIGH, LOW], [Arrival("high", 0, 3), Arrival("low", 0, 1)], workers=4, ticks=1)
        self.assertEqual([r.served for r in result.tiers], [3, 1])
        self.assertEqual(result.total_backlog, 0)
        self.assertEqual(result.drain_ticks, 0)

    def test_equal_weights_alternate(self) -> None:
        a, b = Tier("a", 1, 5), Tier("b", 1, 5)
        result = run([b, a], [Arrival("a", 0, 2), Arrival("b", 0, 2)], ticks=2, starvation_ticks=5)
        self.assertEqual([(r.name, r.served) for r in result.tiers], [("a", 1), ("b", 1)])
        self.assertEqual([r.longest_unserved_ticks for r in result.tiers], [1, 1])

    def test_arrivals_for_same_tier_and_tick_are_summed(self) -> None:
        result = run([HIGH], [Arrival("high", 1, 2), Arrival("high", 1, 3)], ticks=2)
        self.assertEqual(report(result, "high").enqueued, 5)
        self.assertEqual(report(result, "high").max_depth, 5)

    def test_starvation_threshold_boundary(self) -> None:
        arrivals = [Arrival("high", 0, 4), Arrival("low", 0, 2)]
        self.assertTrue(report(run([HIGH, LOW], arrivals, starvation_ticks=2), "low").starved)
        self.assertFalse(report(run([HIGH, LOW], arrivals, starvation_ticks=3), "low").starved)

    def test_deterministic_and_input_order_independent(self) -> None:
        arrivals = [Arrival("low", 0, 2), Arrival("high", 0, 4)]
        first = run([LOW, HIGH], arrivals)
        self.assertEqual(first, run([HIGH, LOW], list(reversed(arrivals))))
        self.assertEqual(first, self.result)


class TestSimulateEdgeCases(unittest.TestCase):
    def test_no_tiers_and_no_arrivals(self) -> None:
        result = run([], [])
        self.assertEqual(result.tiers, ())
        self.assertEqual((result.total_backlog, result.drain_ticks, result.starved_tiers), (0, 0, ()))

    def test_zero_ticks(self) -> None:
        result = run([HIGH], [], ticks=0)
        self.assertEqual(report(result, "high"), TierReport("high", 3, 10, 0, 0, 0, 0, 0, 0, False, 0))

    def test_idle_tier_is_not_starved(self) -> None:
        result = run([HIGH, LOW], [Arrival("high", 0, 10)], starvation_ticks=1)
        self.assertFalse(report(result, "low").starved)
        self.assertEqual(report(result, "low").longest_unserved_ticks, 0)

    def test_capacity_overflow_is_dropped(self) -> None:
        tier = Tier("small", 1, 2)
        result = run([tier], [Arrival("small", 0, 5), Arrival("small", 1, 3)], ticks=2)
        item = report(result, "small")
        self.assertEqual((item.enqueued, item.dropped, item.served), (3, 5, 2))
        self.assertEqual((item.max_depth, item.backlog, item.drain_ticks), (2, 1, 1))

    def test_zero_capacity_drops_everything(self) -> None:
        result = run([Tier("none", 1, 0)], [Arrival("none", 0, 3)], ticks=1)
        item = report(result, "none")
        self.assertEqual((item.enqueued, item.dropped, item.backlog), (0, 3, 0))

    def test_zero_count_arrival(self) -> None:
        result = run([HIGH], [Arrival("high", 0, 0)], ticks=1)
        self.assertEqual(report(result, "high").enqueued, 0)

    def test_last_tick_is_in_window(self) -> None:
        result = run([HIGH], [Arrival("high", 3, 1)])
        self.assertEqual(report(result, "high").served, 1)

    def test_inputs_are_not_mutated(self) -> None:
        tiers = [LOW, HIGH]
        arrivals = [Arrival("high", 0, 4)]
        run(tiers, arrivals)
        self.assertEqual(tiers, [LOW, HIGH])
        self.assertEqual(arrivals, [Arrival("high", 0, 4)])

    def test_results_are_frozen(self) -> None:
        result = run([HIGH], [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.ticks = 9  # type: ignore[misc]


class TestOrderTiers(unittest.TestCase):
    def test_sorted_by_weight_then_name(self) -> None:
        tiers = [Tier("b", 1, 1), Tier("c", 2, 1), Tier("a", 1, 1)]
        self.assertEqual([t.name for t in order_tiers(tiers)], ["c", "a", "b"])

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "duplicate tier name 'a'"):
            order_tiers([Tier("a", 1, 1), Tier("a", 2, 1)])

    def test_non_tier_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, r"tiers\[1\] must be a Tier"):
            order_tiers([HIGH, {"name": "x"}])  # type: ignore[list-item]


class TestParseArrivals(unittest.TestCase):
    def test_parses_records_in_order(self) -> None:
        records = [{"tier": "low", "tick": 1, "count": 2}, {"tier": "high", "tick": 0, "count": 0}]
        self.assertEqual(parse_arrivals(records), (Arrival("low", 1, 2), Arrival("high", 0, 0)))

    def test_empty_records(self) -> None:
        self.assertEqual(parse_arrivals([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            (["nope"], "record 0: must be a mapping"),
            ([{"tier": "a", "tick": 0}], r"record 0: missing keys \['count'\]"),
            ([{"tier": "a", "tick": 0, "count": 1, "x": 1}], r"record 0: unknown keys \['x'\]"),
            ([{"tier": "", "tick": 0, "count": 1}], "record 0: arrival tier must be a non-empty string"),
            ([{"tier": "a", "tick": "0", "count": 1}], "record 0: arrival tick must be an integer"),
            ([{"tier": "a", "tick": 0, "count": True}], "record 0: arrival count must be an integer"),
            (
                [{"tier": "a", "tick": 0, "count": 1}, {"tier": "a", "tick": -1, "count": 1}],
                "record 1: arrival tick must be >= 0, got -1",
            ),
        ]
        for records, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(QueueDepthError, f"^{message}$"):
                    parse_arrivals(records)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))


class TestValidation(unittest.TestCase):
    def test_invalid_tiers(self) -> None:
        cases = [
            (lambda: Tier(" ", 1, 1), "tier name must be a non-empty string"),
            (lambda: Tier("t", 0, 1), "tier 't' weight must be >= 1, got 0"),
            (lambda: Tier("t", 1.5, 1), "tier 't' weight must be an integer"),
            (lambda: Tier("t", 1, -1), "tier 't' capacity must be >= 0, got -1"),
        ]
        for build, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(QueueDepthError, f"^{message}$"):
                    build()

    def test_invalid_parameters(self) -> None:
        cases = [
            ({"workers": 0}, "workers must be >= 1, got 0"),
            ({"workers": True}, "workers must be an integer"),
            ({"ticks": -1}, "ticks must be >= 0, got -1"),
            ({"starvation_ticks": 0}, "starvation_ticks must be >= 1, got 0"),
        ]
        for overrides, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(QueueDepthError, f"^{message}$"):
                    run([HIGH], [], **overrides)

    def test_invalid_arrivals(self) -> None:
        cases = [
            ([{"tier": "high"}], r"arrivals\[0\] must be an Arrival"),
            ([Arrival("ghost", 0, 1)], r"arrivals\[0\]: unknown tier 'ghost'"),
            (
                [Arrival("high", 0, 1), Arrival("high", 4, 1)],
                r"arrivals\[1\]: tick 4 is outside the window of 4 ticks",
            ),
        ]
        for arrivals, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(QueueDepthError, f"^{message}$"):
                    run([HIGH], arrivals)


if __name__ == "__main__":
    unittest.main()
