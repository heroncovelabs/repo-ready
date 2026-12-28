import dataclasses
import math
import unittest

from repo_ready.d28a_queue_depth_120 import (
    QueueDepthError,
    QueueDepthReport,
    QueueTier,
    TierReport,
    allocate_workers,
    analyze_queue_depth,
    parse_tier,
)


def tier(name: str = "a", **overrides: object) -> QueueTier:
    values: dict[str, object] = {
        "name": name,
        "capacity": 10,
        "pending": 4,
        "weight": 1,
        "per_worker_rate": 1.0,
    }
    values.update(overrides)
    return QueueTier(**values)  # type: ignore[arg-type]


def record(name: str = "a", **overrides: object) -> dict[str, object]:
    return {
        "name": name,
        "capacity": 10,
        "pending": 4,
        "weight": 1,
        "per_worker_rate": 1.0,
        **overrides,
    }


class TestHappyPath(unittest.TestCase):
    def setUp(self) -> None:
        self.tiers = [
            tier("bulk", capacity=100, pending=60, weight=1, per_worker_rate=2.0),
            tier("urgent", capacity=20, pending=10, weight=3, per_worker_rate=4.0),
            tier("idle", capacity=5, pending=0, weight=2, per_worker_rate=1.0),
        ]
        self.report = analyze_queue_depth(self.tiers, workers=4)

    def test_returns_typed_report(self) -> None:
        self.assertIsInstance(self.report, QueueDepthReport)
        self.assertTrue(all(isinstance(t, TierReport) for t in self.report.tiers))

    def test_totals(self) -> None:
        self.assertEqual(self.report.total_workers, 4)
        self.assertEqual(self.report.total_pending, 70)

    def test_weighted_allocation_sums_to_workers(self) -> None:
        # Active weights: urgent=3, bulk=1 -> quotas 3.0 and 1.0.
        by_name = {t.name: t for t in self.report.tiers}
        self.assertEqual(by_name["urgent"].workers, 3)
        self.assertEqual(by_name["bulk"].workers, 1)
        self.assertEqual(by_name["idle"].workers, 0)

    def test_drain_time_is_pending_over_rate(self) -> None:
        by_name = {t.name: t for t in self.report.tiers}
        # urgent: 10 / (3 * 4.0)
        self.assertAlmostEqual(by_name["urgent"].drain_time_s, 10 / 12)
        # bulk: 60 / (1 * 2.0)
        self.assertAlmostEqual(by_name["bulk"].drain_time_s, 30.0)

    def test_fill_ratio(self) -> None:
        by_name = {t.name: t for t in self.report.tiers}
        self.assertAlmostEqual(by_name["bulk"].fill_ratio, 0.6)
        self.assertAlmostEqual(by_name["urgent"].fill_ratio, 0.5)

    def test_max_drain_time(self) -> None:
        self.assertAlmostEqual(self.report.max_drain_time_s, 30.0)

    def test_no_starvation_under_default_threshold(self) -> None:
        self.assertEqual(self.report.starved_tiers, ())
        self.assertFalse(any(t.starved for t in self.report.tiers))

    def test_idle_tier_has_zero_drain_and_no_workers(self) -> None:
        idle = {t.name: t for t in self.report.tiers}["idle"]
        self.assertEqual(idle.workers, 0)
        self.assertEqual(idle.drain_time_s, 0.0)
        self.assertFalse(idle.starved)

    def test_report_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.report.total_workers = 9  # type: ignore[misc]

    def test_tier_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.tiers[0].pending = 1  # type: ignore[misc]


class TestOrdering(unittest.TestCase):
    def test_tiers_sorted_by_weight_then_name(self) -> None:
        tiers = [
            tier("c", weight=1),
            tier("b", weight=5),
            tier("a", weight=1),
        ]
        report = analyze_queue_depth(tiers, workers=3)
        self.assertEqual([t.name for t in report.tiers], ["b", "a", "c"])

    def test_output_independent_of_input_order(self) -> None:
        tiers = [tier("x", weight=2, pending=7), tier("y", weight=1, pending=9), tier("z")]
        forward = analyze_queue_depth(tiers, workers=5)
        backward = analyze_queue_depth(list(reversed(tiers)), workers=5)
        self.assertEqual(forward, backward)

    def test_starved_tiers_listed_sorted_by_name(self) -> None:
        tiers = [tier("zeta", weight=9), tier("alpha", weight=1), tier("mid", weight=5)]
        report = analyze_queue_depth(tiers, workers=0)
        self.assertEqual(report.starved_tiers, ("alpha", "mid", "zeta"))


class TestAllocation(unittest.TestCase):
    def test_largest_remainder_rounding_sums_exactly(self) -> None:
        tiers = [tier("a", weight=1), tier("b", weight=1), tier("c", weight=1)]
        shares = allocate_workers(tiers, 4)
        self.assertEqual(sum(shares.values()), 4)
        self.assertEqual(shares, {"a": 2, "b": 1, "c": 1})

    def test_remainder_tie_breaks_by_higher_weight(self) -> None:
        tiers = [tier("light", weight=1), tier("heavy", weight=2)]
        # quotas: light=1/3*... with 1 worker -> light 0.333, heavy 0.666
        shares = allocate_workers(tiers, 1)
        self.assertEqual(shares, {"light": 0, "heavy": 1})

    def test_remainder_tie_breaks_by_name_when_weights_equal(self) -> None:
        tiers = [tier("b"), tier("a")]
        self.assertEqual(allocate_workers(tiers, 1), {"a": 1, "b": 0})

    def test_idle_tiers_get_no_workers(self) -> None:
        tiers = [tier("busy", pending=1), tier("quiet", pending=0, weight=100)]
        self.assertEqual(allocate_workers(tiers, 3), {"busy": 3, "quiet": 0})

    def test_zero_workers_allocates_nothing(self) -> None:
        self.assertEqual(allocate_workers([tier("a")], 0), {"a": 0})

    def test_empty_tiers_allocation(self) -> None:
        self.assertEqual(allocate_workers([], 5), {})

    def test_all_idle_allocation(self) -> None:
        self.assertEqual(allocate_workers([tier("a", pending=0)], 5), {"a": 0})

    def test_allocation_is_deterministic(self) -> None:
        tiers = [tier("a", weight=3), tier("b", weight=7), tier("c", weight=5)]
        self.assertEqual(allocate_workers(tiers, 11), allocate_workers(tiers, 11))

    def test_allocation_rejects_bad_workers(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "workers must be an integer"):
            allocate_workers([tier()], 1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(QueueDepthError, "workers must be >= 0"):
            allocate_workers([tier()], -1)

    def test_allocation_rejects_non_tier(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, r"tier\[0\] must be a QueueTier"):
            allocate_workers([record()], 1)  # type: ignore[list-item]


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_tiers_yield_empty_report(self) -> None:
        report = analyze_queue_depth([], workers=3)
        self.assertEqual(report.tiers, ())
        self.assertEqual(report.total_pending, 0)
        self.assertEqual(report.max_drain_time_s, 0.0)
        self.assertEqual(report.starved_tiers, ())
        self.assertEqual(report.total_workers, 3)

    def test_generator_input_accepted(self) -> None:
        report = analyze_queue_depth((tier(n) for n in ["a", "b"]), workers=2)
        self.assertEqual(len(report.tiers), 2)

    def test_zero_workers_starves_every_pending_tier(self) -> None:
        report = analyze_queue_depth([tier("a"), tier("b", pending=0)], workers=0)
        by_name = {t.name: t for t in report.tiers}
        self.assertTrue(by_name["a"].starved)
        self.assertEqual(by_name["a"].drain_time_s, math.inf)
        self.assertFalse(by_name["b"].starved)
        self.assertEqual(report.starved_tiers, ("a",))
        self.assertEqual(report.max_drain_time_s, math.inf)

    def test_zero_pending_everywhere(self) -> None:
        report = analyze_queue_depth([tier("a", pending=0)], workers=0)
        self.assertEqual(report.tiers[0].drain_time_s, 0.0)
        self.assertFalse(report.tiers[0].starved)
        self.assertEqual(report.max_drain_time_s, 0.0)

    def test_pending_equal_to_capacity_is_valid(self) -> None:
        report = analyze_queue_depth([tier("a", capacity=6, pending=6)], workers=2)
        self.assertEqual(report.tiers[0].fill_ratio, 1.0)

    def test_empty_queue_has_zero_fill(self) -> None:
        report = analyze_queue_depth([tier("a", pending=0)], workers=1)
        self.assertEqual(report.tiers[0].fill_ratio, 0.0)

    def test_minimum_capacity_and_weight(self) -> None:
        report = analyze_queue_depth([tier("a", capacity=1, pending=1, weight=1)], workers=1)
        self.assertEqual(report.tiers[0].workers, 1)

    def test_zero_worker_threshold_flags_any_drain(self) -> None:
        report = analyze_queue_depth(
            [tier("a", pending=1, per_worker_rate=1000.0)],
            workers=1,
            starvation_threshold_s=0,
        )
        self.assertTrue(report.tiers[0].starved)

    def test_threshold_exact_boundary_is_not_starved(self) -> None:
        # drain = 10 / (1 * 1.0) = 10.0 exactly equals threshold.
        report = analyze_queue_depth([tier("a", pending=10)], workers=1, starvation_threshold_s=10.0)
        self.assertFalse(report.tiers[0].starved)

    def test_threshold_just_below_drain_is_starved(self) -> None:
        report = analyze_queue_depth([tier("a", pending=10)], workers=1, starvation_threshold_s=9.5)
        self.assertTrue(report.tiers[0].starved)
        self.assertEqual(report.starved_tiers, ("a",))

    def test_int_threshold_accepted(self) -> None:
        report = analyze_queue_depth([tier("a", pending=2)], workers=1, starvation_threshold_s=5)
        self.assertFalse(report.tiers[0].starved)


class TestStarvation(unittest.TestCase):
    def test_low_weight_tier_starved_when_workers_run_out(self) -> None:
        tiers = [tier("heavy", weight=10, pending=5), tier("light", weight=1, pending=5)]
        report = analyze_queue_depth(tiers, workers=1)
        by_name = {t.name: t for t in report.tiers}
        self.assertEqual(by_name["light"].workers, 0)
        self.assertTrue(by_name["light"].starved)
        self.assertFalse(by_name["heavy"].starved)

    def test_slow_drain_over_threshold_is_starved(self) -> None:
        report = analyze_queue_depth(
            [tier("slow", capacity=1000, pending=1000, per_worker_rate=0.5)],
            workers=1,
            starvation_threshold_s=100.0,
        )
        self.assertTrue(report.tiers[0].starved)
        self.assertAlmostEqual(report.tiers[0].drain_time_s, 2000.0)


class TestMalformedRecords(unittest.TestCase):
    def test_mapping_records_are_parsed(self) -> None:
        report = analyze_queue_depth([record("a"), record("b", weight=2)], workers=3)
        self.assertEqual({t.name for t in report.tiers}, {"a", "b"})

    def test_parse_tier_passes_queue_tier_through(self) -> None:
        original = tier("a")
        self.assertIs(parse_tier(original), original)

    def test_parse_tier_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, r"tier\[3\] must be a QueueTier or a mapping"):
            parse_tier("nope", 3)

    def test_parse_tier_reports_missing_fields(self) -> None:
        bad = record()
        del bad["weight"]
        del bad["capacity"]
        with self.assertRaisesRegex(
            QueueDepthError, r"tier\[0\] is missing field\(s\): capacity, weight"
        ):
            parse_tier(bad)

    def test_unknown_extra_keys_are_ignored(self) -> None:
        self.assertEqual(parse_tier({**record("a"), "extra": 1}).name, "a")

    def test_mapping_error_is_prefixed_with_index(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, r"tier\[2\]: pending must not exceed capacity"):
            analyze_queue_depth([record("a"), record("b"), record("c", pending=11)], workers=1)

    def test_non_iterable_tiers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tiers must be an iterable"):
            analyze_queue_depth(42, workers=1)  # type: ignore[arg-type]

    def test_string_tiers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tiers must be an iterable"):
            analyze_queue_depth("abc", workers=1)  # type: ignore[arg-type]

    def test_mapping_tiers_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "tiers must be an iterable"):
            analyze_queue_depth({"a": 1}, workers=1)  # type: ignore[arg-type]

    def test_none_entry_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, r"tier\[0\] must be a QueueTier or a mapping"):
            analyze_queue_depth([None], workers=1)  # type: ignore[list-item]

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "duplicate tier name: 'a'"):
            analyze_queue_depth([tier("a"), tier("a", weight=2)], workers=1)


class TestFieldValidation(unittest.TestCase):
    def assertInvalid(self, message: str, **overrides: object) -> None:
        with self.assertRaisesRegex(QueueDepthError, message):
            tier(**overrides)

    def test_name_must_be_non_empty_string(self) -> None:
        self.assertInvalid("name must be a non-empty string", name="")
        self.assertInvalid("name must be a non-empty string", name="   ")
        self.assertInvalid("name must be a non-empty string", name=3)

    def test_capacity_must_be_int_at_least_one(self) -> None:
        self.assertInvalid("capacity must be an integer", capacity=2.0)
        self.assertInvalid("capacity must be an integer", capacity=True)
        self.assertInvalid("capacity must be >= 1", capacity=0)
        self.assertInvalid("capacity must be >= 1", capacity=-3)

    def test_pending_must_be_int_at_least_zero(self) -> None:
        self.assertInvalid("pending must be an integer", pending="4")
        self.assertInvalid("pending must be >= 0", pending=-1)

    def test_pending_cannot_exceed_capacity(self) -> None:
        self.assertInvalid("pending must not exceed capacity", capacity=3, pending=4)

    def test_weight_must_be_positive_int(self) -> None:
        self.assertInvalid("weight must be an integer", weight=1.0)
        self.assertInvalid("weight must be an integer", weight=False)
        self.assertInvalid("weight must be >= 1", weight=0)

    def test_rate_must_be_finite_positive_number(self) -> None:
        self.assertInvalid("per_worker_rate must be a number", per_worker_rate="1")
        self.assertInvalid("per_worker_rate must be a number", per_worker_rate=True)
        self.assertInvalid("per_worker_rate must be finite and positive", per_worker_rate=0)
        self.assertInvalid("per_worker_rate must be finite and positive", per_worker_rate=-1.0)
        self.assertInvalid("per_worker_rate must be finite and positive", per_worker_rate=math.nan)
        self.assertInvalid("per_worker_rate must be finite and positive", per_worker_rate=math.inf)

    def test_workers_must_be_non_negative_int(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "workers must be an integer"):
            analyze_queue_depth([tier()], workers=2.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(QueueDepthError, "workers must be an integer"):
            analyze_queue_depth([tier()], workers=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(QueueDepthError, "workers must be >= 0"):
            analyze_queue_depth([tier()], workers=-1)

    def test_threshold_must_be_number(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "starvation_threshold_s must be a number"):
            analyze_queue_depth([tier()], workers=1, starvation_threshold_s="5")  # type: ignore[arg-type]
        with self.assertRaisesRegex(QueueDepthError, "starvation_threshold_s must be a number"):
            analyze_queue_depth([tier()], workers=1, starvation_threshold_s=True)  # type: ignore[arg-type]

    def test_threshold_must_be_finite_non_negative(self) -> None:
        with self.assertRaisesRegex(QueueDepthError, "finite and non-negative"):
            analyze_queue_depth([tier()], workers=1, starvation_threshold_s=-1.0)
        with self.assertRaisesRegex(QueueDepthError, "finite and non-negative"):
            analyze_queue_depth([tier()], workers=1, starvation_threshold_s=math.inf)
        with self.assertRaisesRegex(QueueDepthError, "finite and non-negative"):
            analyze_queue_depth([tier()], workers=1, starvation_threshold_s=math.nan)

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(QueueDepthError, ValueError))

    def test_error_messages_do_not_echo_values(self) -> None:
        secret = "sekrit-value-123"
        with self.assertRaises(QueueDepthError) as ctx:
            tier(name="", weight=secret)
        self.assertNotIn(secret, str(ctx.exception))


class TestSideEffects(unittest.TestCase):
    def test_input_records_not_mutated(self) -> None:
        records = [record("a"), record("b", weight=4)]
        snapshot = [dict(r) for r in records]
        analyze_queue_depth(records, workers=2)
        self.assertEqual(records, snapshot)

    def test_repeated_calls_are_identical(self) -> None:
        tiers = [tier("a", weight=2), tier("b", pending=9)]
        self.assertEqual(
            analyze_queue_depth(tiers, workers=4), analyze_queue_depth(tiers, workers=4)
        )


if __name__ == "__main__":
    unittest.main()
