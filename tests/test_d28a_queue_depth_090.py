import dataclasses
import unittest

from repo_ready.d28a_queue_depth_090 import (
    DrainReport,
    QueueDepthError,
    QueueTier,
    TierResult,
    queue_depth_report,
    tier_from_mapping,
)


BIG = 10**9


def tier(name, weight=1, capacity=BIG, depth=0):
    return QueueTier(name=name, weight=weight, capacity=capacity, depth=depth)


def rec(name, weight=1, capacity=BIG, depth=0):
    return {"name": name, "weight": weight, "capacity": capacity, "depth": depth}


class TestQueueTierValidation(unittest.TestCase):
    def test_valid_tier_is_frozen(self):
        t = tier("a", 2, 5, 3)
        self.assertEqual((t.name, t.weight, t.capacity, t.depth), ("a", 2, 5, 3))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            t.depth = 1  # type: ignore[misc]

    def test_depth_equal_to_capacity_is_allowed(self):
        self.assertEqual(tier("a", capacity=4, depth=4).depth, 4)

    def test_depth_zero_is_allowed(self):
        self.assertEqual(tier("a", depth=0).depth, 0)

    def test_depth_above_capacity_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "must not exceed capacity"):
            tier("a", capacity=2, depth=3)

    def test_empty_name_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "non-empty"):
            tier("   ")

    def test_non_string_name_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "name must be a string"):
            QueueTier(name=3, weight=1, capacity=1, depth=0)  # type: ignore[arg-type]

    def test_weight_zero_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "weight must be >= 1"):
            tier("a", weight=0)

    def test_weight_bool_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "weight must be an integer"):
            tier("a", weight=True)

    def test_weight_float_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "weight must be an integer"):
            tier("a", weight=1.0)  # type: ignore[arg-type]

    def test_capacity_zero_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "capacity must be >= 1"):
            tier("a", capacity=0, depth=0)

    def test_negative_depth_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "depth must be >= 0"):
            tier("a", depth=-1)

    def test_error_message_does_not_echo_value(self):
        with self.assertRaises(QueueDepthError) as ctx:
            tier("a", depth=-424242)
        self.assertIn("depth", str(ctx.exception))
        self.assertNotIn("424242", str(ctx.exception))


class TestTierFromMapping(unittest.TestCase):
    def test_valid_mapping(self):
        self.assertEqual(tier_from_mapping(rec("x", 3, 7, 2)), tier("x", 3, 7, 2))

    def test_non_mapping_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "must be a mapping"):
            tier_from_mapping(["x", 1, 1, 0])

    def test_missing_field_rejected(self):
        record = rec("x")
        del record["weight"]
        with self.assertRaisesRegex(QueueDepthError, "missing field 'weight'"):
            tier_from_mapping(record)

    def test_unknown_field_rejected(self):
        record = rec("x")
        record["color"] = "red"
        with self.assertRaisesRegex(QueueDepthError, "unknown fields"):
            tier_from_mapping(record)

    def test_wrong_type_in_mapping_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "depth must be an integer"):
            tier_from_mapping(rec("x", depth="3"))


class TestReportBasics(unittest.TestCase):
    def test_empty_input_gives_empty_report(self):
        report = queue_depth_report([], workers=2)
        self.assertEqual(report, DrainReport(
            tiers=(), rounds=0, total_served=0, starved_tiers=(), estimated_drain_s=0.0))

    def test_all_empty_tiers_drain_immediately(self):
        report = queue_depth_report([rec("a"), rec("b")], workers=1)
        self.assertEqual(report.rounds, 0)
        self.assertEqual(report.total_served, 0)
        self.assertEqual(report.estimated_drain_s, 0.0)
        self.assertEqual([t.drained_round for t in report.tiers], [0, 0])
        self.assertEqual(report.starved_tiers, ())

    def test_single_tier_drains_at_workers_rate(self):
        report = queue_depth_report([rec("a", depth=10)], workers=3)
        self.assertEqual(report.rounds, 4)  # 3 + 3 + 3 + 1
        self.assertEqual(report.total_served, 10)
        self.assertEqual(report.tiers[0].served, 10)
        self.assertEqual(report.tiers[0].drained_round, 4)
        self.assertEqual(report.estimated_drain_s, 4.0)

    def test_round_seconds_scales_drain_estimate(self):
        report = queue_depth_report([rec("a", depth=10)], workers=3, round_seconds=2.5)
        self.assertEqual(report.estimated_drain_s, 10.0)

    def test_drain_round_of_each_tier_is_recorded(self):
        report = queue_depth_report(
            [rec("a", weight=1, depth=1), rec("b", weight=1, depth=5)], workers=2)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["a"].drained_round, 1)
        self.assertEqual(by_name["b"].drained_round, report.rounds)

    def test_accepts_queue_tier_objects(self):
        report = queue_depth_report([tier("a", depth=2)], workers=1)
        self.assertEqual(report.total_served, 2)

    def test_mixed_objects_and_mappings(self):
        report = queue_depth_report([tier("a", depth=2), rec("b", depth=2)], workers=1)
        self.assertEqual(report.total_served, 4)

    def test_result_types(self):
        report = queue_depth_report([rec("a", depth=1)], workers=1)
        self.assertIsInstance(report, DrainReport)
        self.assertIsInstance(report.tiers[0], TierResult)
        self.assertIsInstance(report.tiers[0].served, int)
        self.assertIsInstance(report.estimated_drain_s, float)

    def test_bounded_capacity_is_reported_through_depth(self):
        # Depth never exceeds capacity, so the total served equals the initial depth.
        report = queue_depth_report([rec("a", capacity=5, depth=5)], workers=2)
        self.assertEqual(report.total_served, 5)
        self.assertEqual(report.tiers[0].initial_depth, 5)


class TestWeightedAllocation(unittest.TestCase):
    def test_higher_weight_drains_first_with_equal_depth(self):
        report = queue_depth_report(
            [rec("low", weight=1, depth=8), rec("high", weight=3, depth=8)], workers=4)
        by_name = {t.name: t for t in report.tiers}
        self.assertLess(by_name["high"].drained_round, by_name["low"].drained_round)

    def test_exact_proportional_split_in_one_round(self):
        report = queue_depth_report(
            [rec("a", weight=1, depth=100), rec("b", weight=3, depth=100)], workers=4)
        one = queue_depth_report(
            [rec("a", weight=1, depth=1), rec("b", weight=3, depth=3)], workers=4)
        self.assertEqual(one.rounds, 1)
        self.assertEqual(report.rounds, 50)  # 200 items at 4 slots per round

    def test_largest_remainder_ties_broken_by_name(self):
        # 1 slot, equal weights: name order decides, "a" goes first.
        report = queue_depth_report(
            [rec("b", depth=1), rec("a", depth=1)], workers=1)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["a"].drained_round, 1)
        self.assertEqual(by_name["b"].drained_round, 2)

    def test_unused_slots_redistributed_to_nonempty_tiers(self):
        # "big" has 1 item; the spare slots go to "small" in the same round.
        report = queue_depth_report(
            [rec("big", weight=10, depth=1), rec("small", weight=1, depth=20)], workers=4)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["big"].drained_round, 1)
        # Round 1: big takes 1, small takes the 3 spare slots. Then 17 items
        # remain for small at 4 per round: 5 more rounds, 6 in total.
        self.assertEqual(report.rounds, 6)
        self.assertEqual(report.total_served, 21)

    def test_no_tier_served_beyond_its_depth(self):
        report = queue_depth_report(
            [rec("a", weight=5, depth=2), rec("b", weight=1, depth=50)], workers=10)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["a"].served, 2)
        self.assertEqual(by_name["b"].served, 50)

    def test_round_count_matches_slot_capacity(self):
        report = queue_depth_report(
            [rec("a", weight=1, depth=7), rec("b", weight=1, depth=7)], workers=2)
        self.assertEqual(report.rounds, 7)
        self.assertEqual(report.total_served, 14)


class TestStarvation(unittest.TestCase):
    def test_low_weight_tier_starved_with_single_worker(self):
        report = queue_depth_report(
            [rec("heavy", weight=10, depth=30), rec("light", weight=1, depth=3)],
            workers=1, starvation_threshold=3)
        by_name = {t.name: t for t in report.tiers}
        self.assertTrue(by_name["light"].starved)
        self.assertGreaterEqual(by_name["light"].max_starvation_streak, 3)
        self.assertEqual(report.starved_tiers, ("light",))

    def test_no_starvation_when_threshold_not_reached(self):
        report = queue_depth_report(
            [rec("heavy", weight=10, depth=30), rec("light", weight=1, depth=3)],
            workers=1, starvation_threshold=1000)
        self.assertEqual(report.starved_tiers, ())
        self.assertFalse(any(t.starved for t in report.tiers))

    def test_equal_weights_never_starve_with_enough_workers(self):
        report = queue_depth_report(
            [rec("a", depth=5), rec("b", depth=5)], workers=2, starvation_threshold=1)
        self.assertEqual(report.starved_tiers, ())
        self.assertTrue(all(t.max_starvation_streak == 0 for t in report.tiers))

    def test_streak_counts_consecutive_unserved_rounds(self):
        report = queue_depth_report(
            [rec("heavy", weight=1000, depth=2000), rec("light", weight=1, depth=1)],
            workers=1, starvation_threshold=1)
        by_name = {t.name: t for t in report.tiers}
        # Light never wins a slot while heavy has work (2000 rounds), then drains.
        self.assertEqual(by_name["light"].max_starvation_streak, 2000)
        self.assertEqual(by_name["light"].drained_round, 2001)

    def test_empty_tier_is_never_starved(self):
        report = queue_depth_report(
            [rec("heavy", weight=10, depth=30), rec("idle", weight=1, depth=0)],
            workers=1, starvation_threshold=1)
        by_name = {t.name: t for t in report.tiers}
        self.assertFalse(by_name["idle"].starved)
        self.assertEqual(by_name["idle"].max_starvation_streak, 0)


class TestDeterminism(unittest.TestCase):
    def test_output_independent_of_input_order(self):
        records = [rec("c", weight=2, depth=4), rec("a", weight=5, depth=9), rec("b", depth=1)]
        forward = queue_depth_report(records, workers=2)
        backward = queue_depth_report(list(reversed(records)), workers=2)
        self.assertEqual(forward, backward)

    def test_tiers_sorted_by_name(self):
        report = queue_depth_report([rec("z"), rec("m"), rec("a")], workers=1)
        self.assertEqual([t.name for t in report.tiers], ["a", "m", "z"])

    def test_repeated_calls_are_identical(self):
        records = [rec("a", weight=3, depth=10), rec("b", weight=1, depth=10)]
        self.assertEqual(queue_depth_report(records, workers=2),
                         queue_depth_report(records, workers=2))

    def test_input_records_not_mutated(self):
        record = rec("a", depth=3)
        queue_depth_report([record], workers=1)
        self.assertEqual(record, rec("a", depth=3))


class TestInvalidInput(unittest.TestCase):
    def test_records_must_be_sequence(self):
        with self.assertRaisesRegex(QueueDepthError, "sequence"):
            queue_depth_report(None, workers=1)  # type: ignore[arg-type]

    def test_string_records_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "sequence"):
            queue_depth_report("abc", workers=1)  # type: ignore[arg-type]

    def test_malformed_record_in_list_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "must be a mapping"):
            queue_depth_report([rec("a"), 42], workers=1)  # type: ignore[list-item]

    def test_duplicate_names_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "duplicate tier name 'a'"):
            queue_depth_report([rec("a"), rec("a")], workers=1)

    def test_workers_zero_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "workers must be >= 1"):
            queue_depth_report([rec("a")], workers=0)

    def test_workers_bool_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "workers must be an integer"):
            queue_depth_report([rec("a")], workers=True)

    def test_round_seconds_zero_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "greater than 0"):
            queue_depth_report([rec("a")], workers=1, round_seconds=0)

    def test_round_seconds_nan_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "finite"):
            queue_depth_report([rec("a")], workers=1, round_seconds=float("nan"))

    def test_round_seconds_inf_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "finite"):
            queue_depth_report([rec("a")], workers=1, round_seconds=float("inf"))

    def test_round_seconds_string_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "must be a number"):
            queue_depth_report([rec("a")], workers=1, round_seconds="1")  # type: ignore[arg-type]

    def test_starvation_threshold_zero_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "starvation_threshold must be >= 1"):
            queue_depth_report([rec("a")], workers=1, starvation_threshold=0)

    def test_max_rounds_zero_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "max_rounds must be >= 1"):
            queue_depth_report([rec("a")], workers=1, max_rounds=0)

    def test_max_rounds_exceeded_raises(self):
        with self.assertRaisesRegex(QueueDepthError, "exceeded max_rounds=5"):
            queue_depth_report([rec("a", depth=10)], workers=1, max_rounds=5)

    def test_max_rounds_exact_fit_succeeds(self):
        report = queue_depth_report([rec("a", depth=5)], workers=1, max_rounds=5)
        self.assertEqual(report.rounds, 5)

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(QueueDepthError, ValueError))


if __name__ == "__main__":
    unittest.main()
