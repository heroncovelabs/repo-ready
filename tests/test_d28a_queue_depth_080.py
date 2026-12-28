"""Deterministic unit tests for repo_ready.d28a_queue_depth_080."""

from __future__ import annotations

import unittest
from fractions import Fraction

from repo_ready.d28a_queue_depth_080 import (
    Arrival,
    QueueModelError,
    TierSpec,
    estimate_drain_ticks,
    queue_depth,
    simulate_queues,
)


def report_by_tier(result):
    return {r.tier: r for r in result.tiers}


class TestTierSpecAndValidation(unittest.TestCase):
    def test_tier_spec_defaults_weight_to_one(self) -> None:
        self.assertEqual(TierSpec("a", 3).weight, 1)

    def test_empty_tiers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "at least one tier"):
            queue_depth([], {})

    def test_tiers_must_be_a_sequence_not_string(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "sequence of TierSpec"):
            queue_depth("abc", {})  # type: ignore[arg-type]

    def test_tier_entries_must_be_tierspec(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be TierSpec"):
            queue_depth([("a", 1, 1)], {})  # type: ignore[list-item]

    def test_duplicate_tier_names_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "duplicate tier name: 'a'"):
            queue_depth([TierSpec("a", 1), TierSpec("a", 2)], {})

    def test_blank_tier_name_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "non-empty"):
            queue_depth([TierSpec("  ", 1)], {})

    def test_non_string_tier_name_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be a str"):
            queue_depth([TierSpec(3, 1)], {})  # type: ignore[arg-type]

    def test_capacity_must_be_int(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "capacity .* must be an int"):
            queue_depth([TierSpec("a", 2.0)], {})  # type: ignore[arg-type]

    def test_capacity_bool_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be an int"):
            queue_depth([TierSpec("a", True)], {})  # type: ignore[arg-type]

    def test_capacity_zero_rejected_as_boundary(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "capacity of tier 'a' must be >= 1"):
            queue_depth([TierSpec("a", 0)], {})

    def test_capacity_one_accepted_as_boundary(self) -> None:
        snap = queue_depth([TierSpec("a", 1)], {})
        self.assertEqual(snap[0].capacity, 1)

    def test_weight_must_be_positive_int(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "weight of tier 'a' must be >= 1"):
            estimate_drain_ticks([TierSpec("a", 1, 0)], {}, 1)

    def test_weight_must_be_int_not_float(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be an int"):
            estimate_drain_ticks([TierSpec("a", 1, 1.5)], {}, 1)  # type: ignore[arg-type]


class TestQueueDepth(unittest.TestCase):
    def setUp(self) -> None:
        self.tiers = [TierSpec("gold", 4, 3), TierSpec("bronze", 2, 1), TierSpec("silver", 3, 2)]

    def test_output_sorted_by_tier_name(self) -> None:
        snap = queue_depth(self.tiers, {})
        self.assertEqual([s.tier for s in snap], ["bronze", "gold", "silver"])

    def test_missing_tiers_default_to_zero_depth(self) -> None:
        snap = {s.tier: s for s in queue_depth(self.tiers, {"gold": 1})}
        self.assertEqual(snap["bronze"].depth, 0)
        self.assertEqual(snap["gold"].depth, 1)

    def test_utilization_is_exact_fraction(self) -> None:
        snap = {s.tier: s for s in queue_depth(self.tiers, {"silver": 1})}
        self.assertEqual(snap["silver"].utilization, Fraction(1, 3))
        self.assertIsInstance(snap["silver"].utilization, Fraction)

    def test_full_flag_at_capacity_boundary(self) -> None:
        snap = {s.tier: s for s in queue_depth(self.tiers, {"bronze": 2, "gold": 3})}
        self.assertTrue(snap["bronze"].full)
        self.assertFalse(snap["gold"].full)

    def test_empty_queue_utilization_zero_and_not_full(self) -> None:
        snap = queue_depth([TierSpec("a", 5)], {})
        self.assertEqual(snap[0].utilization, Fraction(0))
        self.assertFalse(snap[0].full)

    def test_depth_above_capacity_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "exceeds capacity 2 of tier 'bronze'"):
            queue_depth(self.tiers, {"bronze": 3})

    def test_negative_depth_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be >= 0"):
            queue_depth(self.tiers, {"gold": -1})

    def test_unknown_tier_in_pending_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "unknown tier: 'platinum'"):
            queue_depth(self.tiers, {"platinum": 1})

    def test_pending_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be a mapping"):
            queue_depth(self.tiers, [("gold", 1)])  # type: ignore[arg-type]

    def test_non_int_depth_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be an int"):
            queue_depth(self.tiers, {"gold": "1"})  # type: ignore[dict-item]

    def test_pending_tier_name_must_be_string(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "pending tier name must be a str"):
            queue_depth(self.tiers, {1: 1})  # type: ignore[dict-item]


class TestDrainEstimate(unittest.TestCase):
    def test_single_tier_drain_is_ceil_depth_over_workers(self) -> None:
        est = estimate_drain_ticks([TierSpec("a", 10)], {"a": 7}, workers=3)
        self.assertEqual(est[0].estimated_ticks, 3)

    def test_empty_tier_drains_in_zero_ticks(self) -> None:
        est = estimate_drain_ticks([TierSpec("a", 10)], {}, workers=1)
        self.assertEqual(est[0].estimated_ticks, 0)

    def test_weighted_share_among_active_tiers(self) -> None:
        tiers = [TierSpec("hi", 10, 3), TierSpec("lo", 10, 1)]
        est = {e.tier: e for e in estimate_drain_ticks(tiers, {"hi": 6, "lo": 2}, workers=1)}
        # active weight 4: hi gets 3/4 unit per tick -> ceil(6 / 0.75) = 8
        self.assertEqual(est["hi"].estimated_ticks, 8)
        # lo gets 1/4 unit per tick -> ceil(2 / 0.25) = 8
        self.assertEqual(est["lo"].estimated_ticks, 8)

    def test_empty_tiers_do_not_consume_share(self) -> None:
        tiers = [TierSpec("a", 10, 1), TierSpec("b", 10, 9)]
        est = {e.tier: e for e in estimate_drain_ticks(tiers, {"a": 4}, workers=1)}
        self.assertEqual(est["a"].estimated_ticks, 4)
        self.assertEqual(est["b"].estimated_ticks, 0)

    def test_ceiling_rounding_partial_tick(self) -> None:
        est = estimate_drain_ticks([TierSpec("a", 5), TierSpec("b", 5)], {"a": 1, "b": 1}, 1)
        self.assertEqual(est[0].estimated_ticks, 2)

    def test_workers_must_be_positive(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "workers must be >= 1"):
            estimate_drain_ticks([TierSpec("a", 1)], {}, 0)

    def test_workers_must_be_int(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "workers must be an int"):
            estimate_drain_ticks([TierSpec("a", 1)], {}, 1.0)  # type: ignore[arg-type]

    def test_estimates_sorted_by_name(self) -> None:
        est = estimate_drain_ticks([TierSpec("z", 1), TierSpec("m", 1)], {}, 1)
        self.assertEqual([e.tier for e in est], ["m", "z"])

    def test_invalid_pending_propagates(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "unknown tier"):
            estimate_drain_ticks([TierSpec("a", 1)], {"b": 1}, 1)


class TestSimulateQueues(unittest.TestCase):
    def test_empty_arrivals_yield_zero_ticks_and_clean_reports(self) -> None:
        result = simulate_queues([TierSpec("a", 2), TierSpec("b", 2)], [])
        self.assertEqual(result.ticks, 0)
        self.assertEqual([r.tier for r in result.tiers], ["a", "b"])
        for r in result.tiers:
            self.assertEqual((r.accepted, r.dropped, r.completed, r.max_depth), (0, 0, 0, 0))
            self.assertFalse(r.starved)

    def test_single_job_completes_in_one_tick(self) -> None:
        result = simulate_queues([TierSpec("a", 1)], [Arrival("a", 0)])
        self.assertEqual(result.ticks, 1)
        self.assertEqual(report_by_tier(result)["a"].completed, 1)

    def test_bounded_capacity_drops_overflow(self) -> None:
        arrivals = [Arrival("a", 0)] * 5
        result = simulate_queues([TierSpec("a", 2)], arrivals, workers=1)
        r = report_by_tier(result)["a"]
        self.assertEqual(r.accepted, 2)
        self.assertEqual(r.dropped, 3)
        self.assertEqual(r.completed, 2)
        self.assertEqual(r.max_depth, 2)

    def test_capacity_freed_by_service_admits_later_arrival(self) -> None:
        arrivals = [Arrival("a", 0), Arrival("a", 0), Arrival("a", 1)]
        result = simulate_queues([TierSpec("a", 2)], arrivals, workers=1)
        r = report_by_tier(result)["a"]
        self.assertEqual((r.accepted, r.dropped), (3, 0))

    def test_weighted_service_ratio_under_saturation(self) -> None:
        tiers = [TierSpec("hi", 100, 3), TierSpec("lo", 100, 1)]
        arrivals = [Arrival("hi", 0)] * 40 + [Arrival("lo", 0)] * 40
        result = simulate_queues(tiers, arrivals, workers=1)
        reports = report_by_tier(result)
        # During the first 40 ticks both tiers are non-empty: 30 hi, 10 lo.
        self.assertEqual(reports["hi"].completed, 40)
        self.assertEqual(reports["lo"].completed, 40)
        self.assertEqual(result.ticks, 80)

    def test_weighted_service_prefix_is_deterministic(self) -> None:
        tiers = [TierSpec("hi", 100, 3), TierSpec("lo", 100, 1)]
        arrivals = [Arrival("hi", 0)] * 8 + [Arrival("lo", 0)] * 8
        first = simulate_queues(tiers, arrivals, workers=1)
        second = simulate_queues(tiers, list(reversed(arrivals)), workers=1)
        self.assertEqual(first, second)
        self.assertEqual(first.ticks, 16)

    def test_starvation_detected_for_low_weight_tier(self) -> None:
        tiers = [TierSpec("hi", 100, 1000), TierSpec("lo", 100, 1)]
        # lo's first job is served at tick 1; its second waits for ~1000 hi
        # passes, so it is starved for the remainder of the 50 hi jobs.
        arrivals = [Arrival("hi", 0)] * 50 + [Arrival("lo", 0)] * 2
        result = simulate_queues(tiers, arrivals, workers=1, starvation_threshold=5)
        lo = report_by_tier(result)["lo"]
        self.assertEqual(lo.completed, 2)
        self.assertGreaterEqual(lo.max_starvation_streak, 5)
        self.assertTrue(lo.starved)
        self.assertEqual(result.starved_tiers, ("lo",))

    def test_starvation_threshold_boundary_exact(self) -> None:
        tiers = [TierSpec("hi", 100, 1000), TierSpec("lo", 100, 1)]
        arrivals = [Arrival("hi", 0)] * 3 + [Arrival("lo", 0)]
        strict = simulate_queues(tiers, arrivals, workers=1, starvation_threshold=1)
        lo_streak = report_by_tier(strict)["lo"].max_starvation_streak
        exact = simulate_queues(tiers, arrivals, workers=1, starvation_threshold=lo_streak)
        above = simulate_queues(tiers, arrivals, workers=1, starvation_threshold=lo_streak + 1)
        self.assertTrue(report_by_tier(exact)["lo"].starved)
        self.assertFalse(report_by_tier(above)["lo"].starved)

    def test_no_starvation_when_every_tier_served(self) -> None:
        tiers = [TierSpec("a", 10, 1), TierSpec("b", 10, 1)]
        arrivals = [Arrival("a", 0)] * 3 + [Arrival("b", 0)] * 3
        result = simulate_queues(tiers, arrivals, workers=1, starvation_threshold=2)
        self.assertEqual(result.starved_tiers, ())
        self.assertEqual({r.max_starvation_streak for r in result.tiers}, {1})

    def test_idle_tier_is_not_starved(self) -> None:
        tiers = [TierSpec("a", 10), TierSpec("b", 10)]
        result = simulate_queues(tiers, [Arrival("a", 0)] * 5, workers=1, starvation_threshold=1)
        self.assertFalse(report_by_tier(result)["b"].starved)

    def test_more_workers_reduce_ticks(self) -> None:
        tiers = [TierSpec("a", 10)]
        arrivals = [Arrival("a", 0)] * 6
        one = simulate_queues(tiers, arrivals, workers=1)
        three = simulate_queues(tiers, arrivals, workers=3)
        self.assertEqual(one.ticks, 6)
        self.assertEqual(three.ticks, 2)

    def test_arrival_tick_gap_advances_clock(self) -> None:
        result = simulate_queues([TierSpec("a", 1)], [Arrival("a", 5)])
        self.assertEqual(result.ticks, 6)

    def test_arrival_in_future_not_admitted_early(self) -> None:
        arrivals = [Arrival("a", 0), Arrival("a", 0), Arrival("a", 2)]
        result = simulate_queues([TierSpec("a", 1)], arrivals, workers=1)
        r = report_by_tier(result)["a"]
        # tick 0: first accepted, second dropped (capacity 1); tick 2: third accepted.
        self.assertEqual((r.accepted, r.dropped), (2, 1))

    def test_reports_sorted_by_tier_name(self) -> None:
        result = simulate_queues([TierSpec("z", 1), TierSpec("a", 1)], [])
        self.assertEqual([r.tier for r in result.tiers], ["a", "z"])

    def test_same_input_gives_identical_result(self) -> None:
        tiers = [TierSpec("x", 3, 2), TierSpec("y", 3, 1)]
        arrivals = [Arrival("x", 0), Arrival("y", 0), Arrival("x", 1), Arrival("y", 1)]
        self.assertEqual(
            simulate_queues(tiers, arrivals, 2, 2), simulate_queues(tiers, arrivals, 2, 2)
        )

    def test_no_arrival_mutation_of_inputs(self) -> None:
        arrivals = [Arrival("a", 3), Arrival("a", 0)]
        simulate_queues([TierSpec("a", 5)], arrivals, workers=1)
        self.assertEqual([x.tick for x in arrivals], [3, 0])

    def test_unknown_arrival_tier_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "unknown tier: 'nope'"):
            simulate_queues([TierSpec("a", 1)], [Arrival("nope", 0)])

    def test_negative_arrival_tick_rejected(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "arrival tick .* must be >= 0"):
            simulate_queues([TierSpec("a", 1)], [Arrival("a", -1)])

    def test_arrival_tick_must_be_int(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be an int"):
            simulate_queues([TierSpec("a", 1)], [Arrival("a", 1.0)])  # type: ignore[arg-type]

    def test_arrival_entries_must_be_arrival(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "must be Arrival"):
            simulate_queues([TierSpec("a", 1)], [("a", 0)])  # type: ignore[list-item]

    def test_arrivals_must_be_sequence(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "sequence of Arrival"):
            simulate_queues([TierSpec("a", 1)], None)  # type: ignore[arg-type]

    def test_workers_and_threshold_validated(self) -> None:
        with self.assertRaisesRegex(QueueModelError, "workers must be >= 1"):
            simulate_queues([TierSpec("a", 1)], [], workers=0)
        with self.assertRaisesRegex(QueueModelError, "starvation_threshold must be >= 1"):
            simulate_queues([TierSpec("a", 1)], [], starvation_threshold=0)


if __name__ == "__main__":
    unittest.main()
