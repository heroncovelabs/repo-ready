import dataclasses
import unittest

from repo_ready.d28a_queue_depth_020 import (
    QueueDepthError,
    QueueDepthReport,
    QueueItem,
    QueueTier,
    compute_queue_depth,
    parse_queue_item,
)


def tier(name, weight=1, capacity=10, service=1.0):
    return QueueTier(name=name, weight=weight, capacity=capacity, service_seconds=service)


def items(tier_name, count, prefix="i"):
    return [QueueItem(item_id=f"{prefix}{n}", tier=tier_name) for n in range(count)]


class TestHappyPath(unittest.TestCase):
    def test_depth_and_total_for_single_tier(self):
        report = compute_queue_depth([tier("a")], items("a", 3), workers=1)
        self.assertEqual(report.total_depth, 3)
        self.assertEqual(report.total_overflow, 0)
        self.assertEqual(report.tiers[0].depth, 3)
        self.assertEqual(report.tiers[0].offered, 3)

    def test_drain_seconds_is_rounds_times_service_time(self):
        report = compute_queue_depth([tier("a", service=2.5)], items("a", 5), workers=2)
        # ceil(5 / 2) = 3 rounds of 2.5 s
        self.assertEqual(report.tiers[0].drain_seconds, 7.5)
        self.assertEqual(report.drain_seconds, 7.5)

    def test_workers_split_by_weight(self):
        tiers = [tier("high", weight=3), tier("low", weight=1)]
        report = compute_queue_depth(tiers, items("high", 4) + items("low", 4, "l"), workers=4)
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["high"].workers, 3)
        self.assertEqual(by_name["low"].workers, 1)
        self.assertFalse(report.tiers[0].starved)

    def test_largest_remainder_allocation_sums_to_workers(self):
        tiers = [tier("a", weight=1), tier("b", weight=1), tier("c", weight=1)]
        report = compute_queue_depth(
            tiers, items("a", 1) + items("b", 1, "b") + items("c", 1, "c"), workers=4
        )
        self.assertEqual(sum(r.workers for r in report.tiers), 4)
        self.assertEqual(sorted(r.workers for r in report.tiers), [1, 1, 2])

    def test_idle_tier_gets_no_workers_and_zero_drain(self):
        tiers = [tier("busy"), tier("idle", weight=100)]
        report = compute_queue_depth(tiers, items("busy", 2), workers=2)
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["idle"].workers, 0)
        self.assertEqual(by_name["idle"].drain_seconds, 0.0)
        self.assertFalse(by_name["idle"].starved)
        self.assertEqual(by_name["busy"].workers, 2)

    def test_mapping_records_are_accepted(self):
        report = compute_queue_depth(
            [tier("a")], [{"item_id": "x", "tier": "a"}], workers=1
        )
        self.assertEqual(report.total_depth, 1)

    def test_report_is_frozen_dataclass(self):
        report = compute_queue_depth([tier("a")], items("a", 1), workers=1)
        self.assertIsInstance(report, QueueDepthReport)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.workers = 5


class TestBoundedCapacity(unittest.TestCase):
    def test_overflow_beyond_capacity_is_reported_not_admitted(self):
        report = compute_queue_depth([tier("a", capacity=3)], items("a", 5), workers=1)
        r = report.tiers[0]
        self.assertEqual(r.depth, 3)
        self.assertEqual(r.offered, 5)
        self.assertEqual(r.overflow, 2)
        self.assertEqual(report.total_overflow, 2)
        self.assertEqual(report.total_depth, 3)

    def test_depth_exactly_at_capacity_has_no_overflow(self):
        report = compute_queue_depth([tier("a", capacity=3)], items("a", 3), workers=1)
        self.assertEqual(report.tiers[0].overflow, 0)
        self.assertEqual(report.tiers[0].depth, 3)

    def test_capacity_one_boundary(self):
        report = compute_queue_depth([tier("a", capacity=1)], items("a", 2), workers=1)
        self.assertEqual(report.tiers[0].depth, 1)
        self.assertEqual(report.tiers[0].overflow, 1)


class TestStarvation(unittest.TestCase):
    def test_low_weight_tier_starves_when_workers_are_scarce(self):
        tiers = [tier("high", weight=10), tier("low", weight=1)]
        report = compute_queue_depth(tiers, items("high", 1) + items("low", 1, "l"), workers=1)
        by_name = {r.name: r for r in report.tiers}
        self.assertTrue(by_name["low"].starved)
        self.assertIsNone(by_name["low"].drain_seconds)
        self.assertFalse(by_name["high"].starved)
        self.assertEqual(report.starved_tiers, ("low",))

    def test_starved_tier_makes_overall_drain_unknown(self):
        tiers = [tier("high", weight=10), tier("low", weight=1)]
        report = compute_queue_depth(tiers, items("high", 1) + items("low", 1, "l"), workers=1)
        self.assertIsNone(report.drain_seconds)

    def test_no_starvation_when_every_active_tier_has_a_worker(self):
        tiers = [tier("a", weight=5), tier("b", weight=1)]
        report = compute_queue_depth(tiers, items("a", 1) + items("b", 1, "b"), workers=6)
        self.assertEqual(report.starved_tiers, ())
        self.assertIsNotNone(report.drain_seconds)

    def test_empty_tier_is_never_starved(self):
        tiers = [tier("a"), tier("b")]
        report = compute_queue_depth(tiers, items("a", 1), workers=1)
        self.assertEqual(report.starved_tiers, ())


class TestDrainEstimates(unittest.TestCase):
    def test_overall_drain_is_max_across_tiers(self):
        tiers = [tier("fast", service=1.0), tier("slow", service=4.0)]
        report = compute_queue_depth(tiers, items("fast", 2) + items("slow", 2, "s"), workers=2)
        by_name = {r.name: r for r in report.tiers}
        # one worker each: 2 rounds of 1.0 s vs 2 rounds of 4.0 s
        self.assertEqual(by_name["fast"].drain_seconds, 2.0)
        self.assertEqual(by_name["slow"].drain_seconds, 8.0)
        self.assertEqual(report.drain_seconds, 8.0)

    def test_no_pending_work_gives_no_overall_drain(self):
        report = compute_queue_depth([tier("a")], [], workers=1)
        self.assertIsNone(report.drain_seconds)
        self.assertEqual(report.total_depth, 0)

    def test_overflow_does_not_extend_drain(self):
        report = compute_queue_depth([tier("a", capacity=2)], items("a", 10), workers=1)
        self.assertEqual(report.tiers[0].drain_seconds, 2.0)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_tiers_and_no_items(self):
        report = compute_queue_depth([], [], workers=1)
        self.assertEqual(report.tiers, ())
        self.assertEqual(report.total_depth, 0)
        self.assertEqual(report.starved_tiers, ())

    def test_generators_are_accepted(self):
        report = compute_queue_depth(iter([tier("a")]), (i for i in items("a", 2)), workers=1)
        self.assertEqual(report.total_depth, 2)

    def test_minimum_positive_values_are_valid(self):
        report = compute_queue_depth(
            [QueueTier(name="a", weight=1, capacity=1, service_seconds=1e-9)],
            items("a", 1),
            workers=1,
        )
        self.assertEqual(report.tiers[0].depth, 1)

    def test_more_workers_than_items(self):
        report = compute_queue_depth([tier("a", service=3.0)], items("a", 1), workers=50)
        self.assertEqual(report.tiers[0].workers, 50)
        self.assertEqual(report.tiers[0].drain_seconds, 3.0)


class TestDeterminism(unittest.TestCase):
    def test_tier_order_is_by_name_regardless_of_input_order(self):
        a = compute_queue_depth([tier("z"), tier("a")], [], workers=1)
        b = compute_queue_depth([tier("a"), tier("z")], [], workers=1)
        self.assertEqual([r.name for r in a.tiers], ["a", "z"])
        self.assertEqual(a, b)

    def test_item_order_does_not_change_report(self):
        tiers = [tier("a", weight=2), tier("b", weight=1)]
        recs = items("a", 3) + items("b", 2, "b")
        self.assertEqual(
            compute_queue_depth(tiers, recs, workers=2),
            compute_queue_depth(tiers, list(reversed(recs)), workers=2),
        )

    def test_repeated_calls_are_identical(self):
        tiers = [tier("a", weight=2), tier("b", weight=2), tier("c", weight=1)]
        recs = items("a", 2) + items("b", 2, "b") + items("c", 2, "c")
        first = compute_queue_depth(tiers, recs, workers=2)
        for _ in range(3):
            self.assertEqual(compute_queue_depth(tiers, recs, workers=2), first)

    def test_equal_remainder_tie_goes_to_heavier_then_lower_name(self):
        tiers = [tier("b", weight=1), tier("a", weight=1)]
        report = compute_queue_depth(tiers, items("a", 1) + items("b", 1, "b"), workers=1)
        by_name = {r.name: r for r in report.tiers}
        self.assertEqual(by_name["a"].workers, 1)
        self.assertEqual(by_name["b"].workers, 0)


class TestQueueTierValidation(unittest.TestCase):
    def test_rejects_empty_name(self):
        with self.assertRaisesRegex(QueueDepthError, "tier name must be a non-empty string"):
            tier("   ")

    def test_rejects_non_string_name(self):
        with self.assertRaisesRegex(QueueDepthError, "tier name must be a string"):
            QueueTier(name=3, weight=1, capacity=1, service_seconds=1.0)

    def test_rejects_zero_weight(self):
        with self.assertRaisesRegex(QueueDepthError, "weight must be >= 1, got 0"):
            tier("a", weight=0)

    def test_rejects_bool_weight(self):
        with self.assertRaisesRegex(QueueDepthError, "weight must be an int, got bool"):
            tier("a", weight=True)

    def test_rejects_float_weight(self):
        with self.assertRaisesRegex(QueueDepthError, "weight must be an int, got float"):
            tier("a", weight=1.0)

    def test_rejects_zero_capacity(self):
        with self.assertRaisesRegex(QueueDepthError, "capacity must be >= 1, got 0"):
            tier("a", capacity=0)

    def test_rejects_non_int_capacity(self):
        with self.assertRaisesRegex(QueueDepthError, "capacity must be an int"):
            tier("a", capacity="3")

    def test_rejects_zero_service_seconds(self):
        with self.assertRaisesRegex(QueueDepthError, "service_seconds must be a finite number > 0"):
            tier("a", service=0.0)

    def test_rejects_nan_service_seconds(self):
        with self.assertRaisesRegex(QueueDepthError, "service_seconds must be a finite number"):
            tier("a", service=float("nan"))

    def test_rejects_infinite_service_seconds(self):
        with self.assertRaisesRegex(QueueDepthError, "service_seconds must be a finite number"):
            tier("a", service=float("inf"))

    def test_rejects_bool_service_seconds(self):
        with self.assertRaisesRegex(QueueDepthError, "service_seconds must be a number, got bool"):
            tier("a", service=True)

    def test_error_names_the_tier(self):
        with self.assertRaisesRegex(QueueDepthError, "tier 'bad'"):
            tier("bad", weight=0)


class TestQueueItemValidation(unittest.TestCase):
    def test_rejects_empty_item_id(self):
        with self.assertRaisesRegex(QueueDepthError, "item id must be a non-empty string"):
            QueueItem(item_id="", tier="a")

    def test_rejects_non_string_tier(self):
        with self.assertRaisesRegex(QueueDepthError, "item tier must be a string"):
            QueueItem(item_id="x", tier=None)

    def test_mapping_missing_key(self):
        with self.assertRaisesRegex(QueueDepthError, "missing tier"):
            parse_queue_item({"item_id": "x"})

    def test_mapping_unexpected_key(self):
        with self.assertRaisesRegex(QueueDepthError, "unexpected priority"):
            parse_queue_item({"item_id": "x", "tier": "a", "priority": 1})

    def test_non_mapping_record(self):
        with self.assertRaisesRegex(QueueDepthError, "must be a QueueItem or mapping, got str"):
            parse_queue_item("x")

    def test_parse_returns_existing_queue_item_unchanged(self):
        item = QueueItem(item_id="x", tier="a")
        self.assertIs(parse_queue_item(item), item)

    def test_unknown_tier_in_item_is_rejected_with_index(self):
        with self.assertRaisesRegex(QueueDepthError, "item 1: unknown tier 'nope'"):
            compute_queue_depth([tier("a")], [{"item_id": "x", "tier": "a"}, {"item_id": "y", "tier": "nope"}], workers=1)

    def test_malformed_record_in_stream_is_rejected(self):
        with self.assertRaisesRegex(QueueDepthError, "must be a QueueItem or mapping"):
            compute_queue_depth([tier("a")], [42], workers=1)


class TestSimulationValidation(unittest.TestCase):
    def test_rejects_non_tier_objects(self):
        with self.assertRaisesRegex(QueueDepthError, "tiers must be QueueTier instances, got dict"):
            compute_queue_depth([{"name": "a"}], [], workers=1)

    def test_rejects_duplicate_tier_names(self):
        with self.assertRaisesRegex(QueueDepthError, "duplicate tier names: a"):
            compute_queue_depth([tier("a"), tier("a")], [], workers=1)

    def test_rejects_zero_workers(self):
        with self.assertRaisesRegex(QueueDepthError, "workers must be >= 1, got 0"):
            compute_queue_depth([tier("a")], [], workers=0)

    def test_rejects_bool_workers(self):
        with self.assertRaisesRegex(QueueDepthError, "workers must be an int, got bool"):
            compute_queue_depth([tier("a")], [], workers=True)

    def test_error_type_is_value_error(self):
        self.assertTrue(issubclass(QueueDepthError, ValueError))


if __name__ == "__main__":
    unittest.main()
