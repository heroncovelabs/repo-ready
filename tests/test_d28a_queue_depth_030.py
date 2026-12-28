import ast
import dataclasses
import pathlib
import sys
import unittest

from repo_ready.d28a_queue_depth_030 import (
    DEFAULT_STARVATION_TICKS,
    QueueDepthError,
    QueueDepthReport,
    QueueTier,
    TierReport,
    estimate_queue_depth,
)

MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "src" / "repo_ready" / "d28a_queue_depth_030.py"


def tier(name: object = "a", weight: object = 1, capacity: object = 10, depth: object = 0) -> dict:
    return {"name": name, "weight": weight, "capacity": capacity, "depth": depth}


# Hand-traced with 1 worker: "hi" (w3, 6 items) finishes on tick 8; "lo" (w1, 4 items)
# finishes on tick 10 after waiting 3 consecutive ticks.
TWO_TIERS = [tier("hi", 3, 10, 6), tier("lo", 1, 10, 4)]


class TestHappyPath(unittest.TestCase):
    def test_two_tier_drain_matches_hand_trace(self) -> None:
        report = estimate_queue_depth(TWO_TIERS, workers=1, starvation_ticks=3)
        self.assertEqual(report.workers, 1)
        self.assertEqual(report.starvation_ticks, 3)
        self.assertEqual(report.total_depth, 10)
        self.assertEqual(report.drain_ticks, 10)
        self.assertEqual(
            report.tiers,
            (
                TierReport("hi", 3, 6, 6, 8, 1, False),
                TierReport("lo", 1, 4, 4, 10, 3, True),
            ),
        )
        self.assertEqual(report.starved_tiers, ("lo",))

    def test_single_tier_drains_at_worker_rate(self) -> None:
        report = estimate_queue_depth([tier("a", 1, 5, 5)], workers=2)
        self.assertEqual(report.drain_ticks, 3)
        self.assertEqual(report.tiers, (TierReport("a", 1, 5, 5, 3, 0, False),))
        self.assertEqual(report.starved_tiers, ())

    def test_enough_workers_drain_everything_in_one_tick(self) -> None:
        report = estimate_queue_depth([tier("a", 1, 5, 2), tier("b", 4, 5, 2), tier("c", 2, 5, 2)], workers=10)
        self.assertEqual(report.drain_ticks, 1)
        self.assertEqual([t.finish_tick for t in report.tiers], [1, 1, 1])
        self.assertEqual(report.starved_tiers, ())

    def test_higher_weight_finishes_no_later_than_lower_weight_with_same_depth(self) -> None:
        report = estimate_queue_depth([tier("low", 1, 20, 8), tier("high", 4, 20, 8)], workers=1)
        by_name = {t.name: t for t in report.tiers}
        self.assertLess(by_name["high"].finish_tick, by_name["low"].finish_tick)

    def test_report_is_frozen_dataclass(self) -> None:
        report = estimate_queue_depth(TWO_TIERS, workers=1)
        self.assertIsInstance(report, QueueDepthReport)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.drain_ticks = 0  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.tiers[0].processed = 0  # type: ignore[misc]

    def test_default_starvation_threshold(self) -> None:
        report = estimate_queue_depth(TWO_TIERS, workers=1)
        self.assertEqual(report.starvation_ticks, DEFAULT_STARVATION_TICKS)
        self.assertEqual(DEFAULT_STARVATION_TICKS, 10)
        self.assertEqual(report.starved_tiers, ())

    def test_accepts_queue_tier_instances(self) -> None:
        as_dicts = estimate_queue_depth(TWO_TIERS, workers=1)
        as_objects = estimate_queue_depth(
            [QueueTier("hi", 3, 10, 6), QueueTier("lo", 1, 10, 4)], workers=1
        )
        self.assertEqual(as_dicts, as_objects)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_tiers_give_empty_report(self) -> None:
        report = estimate_queue_depth([], workers=3)
        self.assertEqual(report, QueueDepthReport(3, DEFAULT_STARVATION_TICKS, 0, 0, (), ()))

    def test_all_tiers_empty_drain_in_zero_ticks(self) -> None:
        report = estimate_queue_depth([tier("a", depth=0), tier("b", depth=0)], workers=1)
        self.assertEqual(report.drain_ticks, 0)
        self.assertEqual(report.total_depth, 0)
        self.assertEqual(report.starved_tiers, ())
        for item in report.tiers:
            self.assertEqual((item.processed, item.finish_tick, item.max_wait_ticks), (0, 0, 0))
            self.assertFalse(item.starved)

    def test_empty_tier_next_to_busy_tier_is_not_starved(self) -> None:
        report = estimate_queue_depth([tier("a", 1, 5, 0), tier("b", 1, 5, 3)], workers=1)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["a"].finish_tick, 0)
        self.assertEqual(by_name["a"].max_wait_ticks, 0)
        self.assertFalse(by_name["a"].starved)

    def test_depth_equal_to_capacity_is_accepted(self) -> None:
        report = estimate_queue_depth([tier("a", 1, 4, 4)], workers=4)
        self.assertEqual(report.tiers[0].initial_depth, 4)

    def test_zero_capacity_empty_tier_is_accepted(self) -> None:
        report = estimate_queue_depth([tier("a", 1, 0, 0)], workers=1)
        self.assertEqual(report.drain_ticks, 0)

    def test_minimum_weight_and_workers_are_accepted(self) -> None:
        report = estimate_queue_depth([tier("a", 1, 1, 1)], workers=1, starvation_ticks=1)
        self.assertEqual(report.tiers[0].finish_tick, 1)

    def test_starvation_threshold_is_inclusive(self) -> None:
        # "lo" waits exactly 3 consecutive ticks in the two-tier trace.
        at_threshold = estimate_queue_depth(TWO_TIERS, workers=1, starvation_ticks=3)
        above_threshold = estimate_queue_depth(TWO_TIERS, workers=1, starvation_ticks=4)
        self.assertEqual(at_threshold.starved_tiers, ("lo",))
        self.assertEqual(above_threshold.starved_tiers, ())
        self.assertFalse(above_threshold.tiers[1].starved)

    def test_large_depth_terminates_with_all_items_processed(self) -> None:
        report = estimate_queue_depth([tier("a", 1, 10_000, 10_000)], workers=1)
        self.assertEqual(report.tiers[0].processed, 10_000)
        self.assertEqual(report.drain_ticks, 10_000)


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_output_sorted_by_name_regardless_of_input_order(self) -> None:
        forward = estimate_queue_depth([tier("a", 1, 5, 2), tier("b", 2, 5, 3), tier("c", 3, 5, 1)], workers=1)
        reverse = estimate_queue_depth([tier("c", 3, 5, 1), tier("b", 2, 5, 3), tier("a", 1, 5, 2)], workers=1)
        self.assertEqual(forward, reverse)
        self.assertEqual([t.name for t in forward.tiers], ["a", "b", "c"])

    def test_repeated_calls_are_identical(self) -> None:
        first = estimate_queue_depth(TWO_TIERS, workers=2)
        second = estimate_queue_depth(TWO_TIERS, workers=2)
        self.assertEqual(first, second)

    def test_input_records_are_not_mutated(self) -> None:
        records = [tier("hi", 3, 10, 6), tier("lo", 1, 10, 4)]
        snapshot = [dict(r) for r in records]
        estimate_queue_depth(records, workers=1)
        self.assertEqual(records, snapshot)

    def test_every_item_is_processed_exactly_once(self) -> None:
        report = estimate_queue_depth([tier("a", 5, 9, 7), tier("b", 2, 9, 4), tier("c", 1, 9, 9)], workers=3)
        for item in report.tiers:
            self.assertEqual(item.processed, item.initial_depth)
        self.assertEqual(report.total_depth, 20)

    def test_drain_ticks_is_latest_finish(self) -> None:
        report = estimate_queue_depth([tier("a", 1, 9, 2), tier("b", 1, 9, 5)], workers=1)
        self.assertEqual(report.drain_ticks, max(t.finish_tick for t in report.tiers))


class TestMalformedInputs(unittest.TestCase):
    def assertRaisesMessage(self, fragment: str, tiers: object, workers: object = 1, starvation: object = 10) -> None:
        with self.assertRaises(QueueDepthError) as ctx:
            estimate_queue_depth(tiers, workers, starvation)  # type: ignore[arg-type]
        self.assertIn(fragment, str(ctx.exception))

    def test_queue_depth_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))

    def test_tiers_must_be_a_sequence(self) -> None:
        self.assertRaisesMessage("tiers must be a sequence", {"name": "a"})
        self.assertRaisesMessage("tiers must be a sequence", "abc")
        self.assertRaisesMessage("tiers must be a sequence", None)

    def test_record_must_be_mapping(self) -> None:
        self.assertRaisesMessage("tier at index 1 must be a mapping", [tier("a"), 5])

    def test_missing_field_is_named(self) -> None:
        bad = tier("a")
        del bad["weight"]
        self.assertRaisesMessage("missing field(s): weight", [bad])

    def test_missing_multiple_fields_are_all_named(self) -> None:
        self.assertRaisesMessage("missing field(s): capacity, depth", [{"name": "a", "weight": 1}])

    def test_name_must_be_non_empty_string(self) -> None:
        self.assertRaisesMessage("name must be a non-empty string", [tier("")])
        self.assertRaisesMessage("name must be a non-empty string", [tier("   ")])
        self.assertRaisesMessage("name must be a non-empty string", [tier(7)])
        self.assertRaisesMessage("name must be a non-empty string", [tier(None)])

    def test_name_error_does_not_echo_value(self) -> None:
        with self.assertRaises(QueueDepthError) as ctx:
            estimate_queue_depth([tier(12345)], workers=1)
        self.assertNotIn("12345", str(ctx.exception))

    def test_duplicate_names_rejected(self) -> None:
        self.assertRaisesMessage("duplicate tier name 'a'", [tier("a"), tier("a")])

    def test_weight_must_be_integer_at_least_one(self) -> None:
        self.assertRaisesMessage("weight must be an integer", [tier(weight=True)])
        self.assertRaisesMessage("weight must be an integer", [tier(weight=2.0)])
        self.assertRaisesMessage("weight must be an integer", [tier(weight="3")])
        self.assertRaisesMessage("weight must be >= 1", [tier(weight=0)])
        self.assertRaisesMessage("weight must be >= 1", [tier(weight=-2)])

    def test_capacity_must_be_integer_at_least_zero(self) -> None:
        self.assertRaisesMessage("capacity must be an integer", [tier(capacity=None)])
        self.assertRaisesMessage("capacity must be an integer", [tier(capacity=False)])
        self.assertRaisesMessage("capacity must be >= 0", [tier(capacity=-1)])

    def test_depth_must_be_integer_at_least_zero(self) -> None:
        self.assertRaisesMessage("depth must be an integer", [tier(depth=1.5)])
        self.assertRaisesMessage("depth must be >= 0", [tier(depth=-1)])

    def test_depth_above_capacity_rejected(self) -> None:
        self.assertRaisesMessage("depth exceeds capacity", [tier(capacity=3, depth=4)])

    def test_workers_must_be_integer_at_least_one(self) -> None:
        self.assertRaisesMessage("workers must be >= 1", [tier()], workers=0)
        self.assertRaisesMessage("workers must be an integer", [tier()], workers=True)
        self.assertRaisesMessage("workers must be an integer", [tier()], workers="2")

    def test_starvation_ticks_must_be_integer_at_least_one(self) -> None:
        self.assertRaisesMessage("starvation_ticks must be >= 1", [tier()], starvation=0)
        self.assertRaisesMessage("starvation_ticks must be an integer", [tier()], starvation=2.5)
        self.assertRaisesMessage("starvation_ticks must be an integer", [tier()], starvation=False)

    def test_invalid_workers_rejected_even_without_tiers(self) -> None:
        self.assertRaisesMessage("workers must be >= 1", [], workers=0)


class TestStdlibOnly(unittest.TestCase):
    def test_module_imports_only_stdlib(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
        self.assertTrue(roots)
        for root in roots:
            self.assertIn(root, sys.stdlib_module_names, root)


if __name__ == "__main__":
    unittest.main()
