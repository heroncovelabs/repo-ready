import unittest

from repo_ready.d28a_queue_depth_160 import (
    QueueDepthError,
    SimulationReport,
    TierReport,
    TierSpec,
    estimate_drain_ticks,
    simulate,
)


def tiers() -> list[TierSpec]:
    return [TierSpec("low", capacity=10, weight=1), TierSpec("high", capacity=10, weight=3)]


class TestTierSpec(unittest.TestCase):
    def test_valid_spec(self) -> None:
        spec = TierSpec("bulk", capacity=1, weight=1, initial_depth=1)
        self.assertEqual((spec.name, spec.capacity, spec.weight, spec.initial_depth), ("bulk", 1, 1, 1))

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            ({"name": "", "capacity": 1, "weight": 1}, "non-empty string"),
            ({"name": "  ", "capacity": 1, "weight": 1}, "non-empty string"),
            ({"name": 7, "capacity": 1, "weight": 1}, "non-empty string"),
            ({"name": "a", "capacity": 0, "weight": 1}, "capacity must be >= 1"),
            ({"name": "a", "capacity": 1.5, "weight": 1}, "capacity must be an integer"),
            ({"name": "a", "capacity": True, "weight": 1}, "capacity must be an integer"),
            ({"name": "a", "capacity": 1, "weight": 0}, "weight must be >= 1"),
            ({"name": "a", "capacity": 1, "weight": "2"}, "weight must be an integer"),
            ({"name": "a", "capacity": 1, "weight": 1, "initial_depth": -1}, "initial_depth must be >= 0"),
            ({"name": "a", "capacity": 2, "weight": 1, "initial_depth": 3}, "exceeds capacity 2"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(QueueDepthError, message):
                TierSpec(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))


class TestSimulate(unittest.TestCase):
    def test_weighted_service_and_starvation(self) -> None:
        report = simulate(tiers(), [{"high": 1, "low": 1}] * 4, workers=1, starvation_threshold=2)
        self.assertEqual(
            report,
            SimulationReport(
                ticks=4,
                workers=1,
                tiers=(
                    TierReport("high", arrived=4, dropped=0, served=3, remaining=1,
                               longest_starvation=1, starved=False, drain_ticks=1),
                    TierReport("low", arrived=4, dropped=0, served=1, remaining=3,
                               longest_starvation=2, starved=True, drain_ticks=4),
                ),
                starved=("low",),
                drain_ticks=4,
            ),
        )

    def test_weights_share_slots_proportionally(self) -> None:
        full = [TierSpec("a", capacity=100, weight=3, initial_depth=100),
                TierSpec("b", capacity=100, weight=1, initial_depth=100)]
        report = simulate(full, [{}] * 10, workers=4)
        self.assertEqual([tier.served for tier in report.tiers], [30, 10])
        self.assertEqual(report.starved, ())

    def test_capacity_overflow_is_dropped(self) -> None:
        spec = [TierSpec("only", capacity=3, weight=1, initial_depth=2)]
        report = simulate(spec, [{"only": 5}, {"only": 0}], workers=1)
        tier = report.tiers[0]
        self.assertEqual((tier.arrived, tier.dropped, tier.served, tier.remaining), (5, 4, 2, 1))
        self.assertEqual(report.drain_ticks, 1)

    def test_empty_arrivals_reports_initial_backlog(self) -> None:
        spec = [TierSpec("a", capacity=5, weight=2, initial_depth=5), TierSpec("b", capacity=5, weight=1)]
        report = simulate(spec, [], workers=2)
        self.assertEqual(report.ticks, 0)
        self.assertEqual([tier.remaining for tier in report.tiers], [5, 0])
        self.assertEqual([tier.drain_ticks for tier in report.tiers], [3, 0])
        self.assertEqual(report.drain_ticks, 3)

    def test_idle_queues(self) -> None:
        report = simulate(tiers(), [{}, {}], workers=3)
        self.assertEqual(report.drain_ticks, 0)
        self.assertTrue(all(tier.served == 0 and tier.remaining == 0 for tier in report.tiers))
        self.assertEqual(report.starved, ())

    def test_spare_workers_do_not_starve_anyone(self) -> None:
        report = simulate(tiers(), [{"high": 2, "low": 2}] * 5, workers=4, starvation_threshold=1)
        self.assertEqual([tier.served for tier in report.tiers], [10, 10])
        self.assertEqual(report.starved, ())

    def test_threshold_boundary(self) -> None:
        arrivals = [{"high": 1, "low": 1}] * 4
        self.assertEqual(simulate(tiers(), arrivals, workers=1, starvation_threshold=3).starved, ())
        self.assertEqual(simulate(tiers(), arrivals, workers=1, starvation_threshold=1).starved, ("high", "low"))

    def test_order_is_canonical_and_input_independent(self) -> None:
        specs = [TierSpec("b", 5, 2, 5), TierSpec("a", 5, 2, 5), TierSpec("z", 5, 9, 1)]
        arrivals = [{"a": 1}, {"b": 1}]
        forward = simulate(specs, arrivals, workers=1)
        backward = simulate(list(reversed(specs)), arrivals, workers=1)
        self.assertEqual([tier.name for tier in forward.tiers], ["z", "a", "b"])
        self.assertEqual(forward, backward)
        self.assertEqual(forward, simulate(specs, arrivals, workers=1))

    def test_drain_matches_work_conserving_bound(self) -> None:
        report = simulate(tiers(), [{"high": 7, "low": 6}], workers=2)
        remaining = sum(tier.remaining for tier in report.tiers)
        self.assertEqual(remaining, 11)
        self.assertEqual(report.drain_ticks, 6)

    def test_inputs_are_not_mutated(self) -> None:
        specs = tiers()
        arrivals = [{"high": 1}, {"low": 2}]
        simulate(specs, arrivals, workers=1)
        self.assertEqual([tier.name for tier in specs], ["low", "high"])
        self.assertEqual(arrivals, [{"high": 1}, {"low": 2}])

    def test_rejects_bad_tiers(self) -> None:
        cases = [
            ([], "at least one tier"),
            ("low", "sequence of TierSpec"),
            (None, "sequence of TierSpec"),
            ([{"name": "low"}], r"tiers\[0\] must be a TierSpec"),
            ([TierSpec("x", 1, 1), TierSpec("x", 2, 2)], "duplicate tier name 'x'"),
        ]
        for value, message in cases:
            with self.subTest(value=value), self.assertRaisesRegex(QueueDepthError, message):
                simulate(value, [], workers=1)

    def test_rejects_malformed_arrivals(self) -> None:
        cases = [
            (None, "arrivals must be a sequence"),
            ("high", "arrivals must be a sequence"),
            ([["high", 1]], r"arrivals\[0\] must be a mapping"),
            ([{}, {"mid": 1}], r"arrivals\[1\] names unknown tier 'mid'"),
            ([{"high": -1}], r"arrivals\[0\]\['high'\] must be >= 0"),
            ([{"high": 1.0}], "must be an integer, got float"),
            ([{"high": False}], "must be an integer, got bool"),
        ]
        for value, message in cases:
            with self.subTest(value=value), self.assertRaisesRegex(QueueDepthError, message):
                simulate(tiers(), value, workers=1)

    def test_rejects_bad_parameters(self) -> None:
        cases = [
            ({"workers": 0}, "workers must be >= 1"),
            ({"workers": "2"}, "workers must be an integer"),
            ({"workers": 1, "starvation_threshold": 0}, "starvation_threshold must be >= 1"),
            ({"workers": 1, "starvation_threshold": None}, "starvation_threshold must be an integer"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(QueueDepthError, message):
                simulate(tiers(), [], **kwargs)


class TestEstimateDrainTicks(unittest.TestCase):
    def test_per_tier_estimates_in_canonical_order(self) -> None:
        specs = [TierSpec("low", 10, 1, 3), TierSpec("high", 10, 3, 1)]
        estimate = estimate_drain_ticks(specs, workers=1)
        self.assertEqual(list(estimate), ["high", "low"])
        self.assertEqual(estimate, {"high": 1, "low": 4})

    def test_empty_backlog(self) -> None:
        self.assertEqual(estimate_drain_ticks(tiers(), workers=5), {"high": 0, "low": 0})

    def test_single_full_tier(self) -> None:
        self.assertEqual(estimate_drain_ticks([TierSpec("a", 7, 1, 7)], workers=3), {"a": 3})

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "workers must be >= 1"):
            estimate_drain_ticks(tiers(), workers=0)
        with self.assertRaisesRegex(QueueDepthError, "at least one tier"):
            estimate_drain_ticks((), workers=1)


if __name__ == "__main__":
    unittest.main()
