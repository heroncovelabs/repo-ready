import dataclasses
import unittest

from repo_ready.d28a_queue_depth_100 import (
    DEFAULT_STARVATION_ROUNDS,
    QueueReport,
    QueueTier,
    TierReport,
    queue_depth,
)


def tier(name: str, weight: int = 1, capacity: int = 10, depth: int = 0, waiting: int = 0) -> dict:
    return {"name": name, "weight": weight, "capacity": capacity, "depth": depth,
            "waiting_rounds": waiting}


BASE = [
    tier("high", weight=4, capacity=10, depth=4),
    tier("low", weight=1, capacity=8, depth=2),
    tier("idle", weight=2, capacity=5, depth=0),
]


class TestHappyPath(unittest.TestCase):
    def setUp(self) -> None:
        self.report = queue_depth(BASE, service_rate=10.0)
        self.by_name = {t.name: t for t in self.report.tiers}

    def test_returns_typed_report(self) -> None:
        self.assertIsInstance(self.report, QueueReport)
        self.assertTrue(all(isinstance(t, TierReport) for t in self.report.tiers))

    def test_totals(self) -> None:
        self.assertEqual(self.report.total_depth, 6)
        self.assertEqual(self.report.total_capacity, 23)

    def test_total_drain_uses_full_service_rate(self) -> None:
        self.assertAlmostEqual(self.report.total_drain_seconds, 0.6)

    def test_utilization(self) -> None:
        self.assertAlmostEqual(self.by_name["high"].utilization, 0.4)
        self.assertAlmostEqual(self.by_name["low"].utilization, 0.25)
        self.assertEqual(self.by_name["idle"].utilization, 0.0)

    def test_weight_share_only_counts_non_empty_tiers(self) -> None:
        self.assertAlmostEqual(self.by_name["high"].weight_share, 4 / 5)
        self.assertAlmostEqual(self.by_name["low"].weight_share, 1 / 5)
        self.assertEqual(self.by_name["idle"].weight_share, 0.0)

    def test_drain_seconds_per_tier(self) -> None:
        # high: 4 items at 10 * 4/5 = 8 items/s -> 0.5 s; low: 2 at 2 items/s -> 1.0 s
        self.assertAlmostEqual(self.by_name["high"].drain_seconds, 0.5)
        self.assertAlmostEqual(self.by_name["low"].drain_seconds, 1.0)
        self.assertEqual(self.by_name["idle"].drain_seconds, 0.0)

    def test_no_starvation_when_waits_are_short(self) -> None:
        self.assertEqual(self.report.starved_tiers, ())
        self.assertFalse(any(t.starved for t in self.report.tiers))

    def test_tier_fields_echo_input(self) -> None:
        high = self.by_name["high"]
        self.assertEqual((high.weight, high.capacity, high.depth, high.waiting_rounds),
                         (4, 10, 4, 0))

    def test_accepts_queuetier_instances(self) -> None:
        report = queue_depth([QueueTier("a", 1, 5, 2)], service_rate=2.0)
        self.assertEqual(report.tiers[0].drain_seconds, 1.0)
        self.assertEqual(report.tiers[0].waiting_rounds, 0)

    def test_accepts_tuple_and_int_rate(self) -> None:
        report = queue_depth(tuple(BASE), service_rate=10)
        self.assertAlmostEqual(report.total_drain_seconds, 0.6)

    def test_reports_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.report.total_depth = 0  # type: ignore[misc]


class TestEmptyAndBoundaries(unittest.TestCase):
    def test_empty_input_gives_empty_report(self) -> None:
        report = queue_depth([], service_rate=1.0)
        self.assertEqual(report.tiers, ())
        self.assertEqual(report.total_depth, 0)
        self.assertEqual(report.total_capacity, 0)
        self.assertEqual(report.starved_tiers, ())
        self.assertEqual(report.total_drain_seconds, 0.0)

    def test_all_tiers_empty(self) -> None:
        report = queue_depth([tier("a"), tier("b", weight=3)], service_rate=5.0)
        self.assertEqual(report.total_drain_seconds, 0.0)
        self.assertTrue(all(t.drain_seconds == 0.0 and t.weight_share == 0.0 for t in report.tiers))

    def test_depth_equal_to_capacity_is_full(self) -> None:
        report = queue_depth([tier("full", capacity=3, depth=3)], service_rate=1.0)
        self.assertEqual(report.tiers[0].utilization, 1.0)

    def test_minimum_valid_values(self) -> None:
        report = queue_depth([tier("x", weight=1, capacity=1, depth=0)], service_rate=1e-9)
        self.assertEqual(report.tiers[0].depth, 0)

    def test_single_tier_gets_full_rate(self) -> None:
        report = queue_depth([tier("solo", weight=7, capacity=9, depth=6)], service_rate=3.0)
        self.assertEqual(report.tiers[0].weight_share, 1.0)
        self.assertAlmostEqual(report.tiers[0].drain_seconds, 2.0)

    def test_large_values_stay_finite(self) -> None:
        report = queue_depth([tier("big", weight=10**9, capacity=10**12, depth=10**12)],
                             service_rate=1e12)
        self.assertAlmostEqual(report.total_drain_seconds, 1.0)


class TestStarvation(unittest.TestCase):
    def test_default_threshold_is_three(self) -> None:
        self.assertEqual(DEFAULT_STARVATION_ROUNDS, 3)

    def test_starved_at_threshold(self) -> None:
        report = queue_depth([tier("a", depth=1, waiting=3)], service_rate=1.0)
        self.assertTrue(report.tiers[0].starved)
        self.assertEqual(report.starved_tiers, ("a",))

    def test_not_starved_just_below_threshold(self) -> None:
        report = queue_depth([tier("a", depth=1, waiting=2)], service_rate=1.0)
        self.assertFalse(report.tiers[0].starved)

    def test_custom_threshold(self) -> None:
        report = queue_depth([tier("a", depth=1, waiting=5)], service_rate=1.0,
                             starvation_rounds=6)
        self.assertFalse(report.tiers[0].starved)
        report = queue_depth([tier("a", depth=1, waiting=5)], service_rate=1.0,
                             starvation_rounds=5)
        self.assertTrue(report.tiers[0].starved)

    def test_empty_tier_never_starved(self) -> None:
        report = queue_depth([tier("a", depth=0, waiting=99)], service_rate=1.0)
        self.assertFalse(report.tiers[0].starved)
        self.assertEqual(report.starved_tiers, ())

    def test_starved_tiers_sorted_by_name(self) -> None:
        report = queue_depth(
            [tier("zeta", depth=1, waiting=9), tier("alpha", depth=1, waiting=9),
             tier("mid", depth=1, waiting=0)],
            service_rate=1.0,
        )
        self.assertEqual(report.starved_tiers, ("alpha", "zeta"))


class TestOrdering(unittest.TestCase):
    def test_tiers_sorted_by_name(self) -> None:
        report = queue_depth([tier("c"), tier("a"), tier("b")], service_rate=1.0)
        self.assertEqual([t.name for t in report.tiers], ["a", "b", "c"])

    def test_output_independent_of_input_order(self) -> None:
        forward = queue_depth(BASE, service_rate=10.0)
        backward = queue_depth(list(reversed(BASE)), service_rate=10.0)
        self.assertEqual(forward, backward)

    def test_repeated_calls_are_identical(self) -> None:
        self.assertEqual(queue_depth(BASE, service_rate=2.5), queue_depth(BASE, service_rate=2.5))

    def test_input_is_not_mutated(self) -> None:
        records = [tier("b", depth=1), tier("a", depth=2)]
        snapshot = [dict(r) for r in records]
        queue_depth(records, service_rate=1.0)
        self.assertEqual(records, snapshot)


class TestInvalidContainer(unittest.TestCase):
    def test_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "sequence"):
            queue_depth("abc", service_rate=1.0)  # type: ignore[arg-type]

    def test_bytes_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            queue_depth(b"abc", service_rate=1.0)  # type: ignore[arg-type]

    def test_non_sequence_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            queue_depth(None, service_rate=1.0)  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, r"tiers\[1\] must be a mapping"):
            queue_depth([tier("a"), 42], service_rate=1.0)  # type: ignore[list-item]


class TestMalformedRecords(unittest.TestCase):
    def assertInvalid(self, exc: type, pattern: str, record: dict) -> None:
        with self.assertRaisesRegex(exc, pattern):
            queue_depth([record], service_rate=1.0)

    def test_missing_key(self) -> None:
        record = tier("a")
        del record["weight"]
        self.assertInvalid(ValueError, r"tiers\[0\]: missing required key 'weight'", record)

    def test_unknown_key(self) -> None:
        self.assertInvalid(ValueError, "unknown keys", {**tier("a"), "color": "red"})

    def test_name_must_be_string(self) -> None:
        self.assertInvalid(TypeError, r"tiers\[0\]\.name must be a string", tier(None))  # type: ignore[arg-type]

    def test_name_must_be_non_empty(self) -> None:
        self.assertInvalid(ValueError, "must be non-empty", tier("   "))

    def test_weight_must_be_int(self) -> None:
        self.assertInvalid(TypeError, r"weight must be an integer", tier("a", weight=1.5))  # type: ignore[arg-type]

    def test_weight_bool_rejected(self) -> None:
        self.assertInvalid(TypeError, r"weight must be an integer", tier("a", weight=True))  # type: ignore[arg-type]

    def test_weight_below_one(self) -> None:
        self.assertInvalid(ValueError, r"weight must be at least 1", tier("a", weight=0))

    def test_capacity_below_one(self) -> None:
        self.assertInvalid(ValueError, r"capacity must be at least 1", tier("a", capacity=0))

    def test_capacity_must_be_int(self) -> None:
        self.assertInvalid(TypeError, r"capacity must be an integer", tier("a", capacity="10"))  # type: ignore[arg-type]

    def test_depth_negative(self) -> None:
        self.assertInvalid(ValueError, r"depth must be non-negative", tier("a", depth=-1))

    def test_depth_over_capacity(self) -> None:
        self.assertInvalid(ValueError, r"depth exceeds capacity 2", tier("a", capacity=2, depth=3))

    def test_depth_must_be_int(self) -> None:
        self.assertInvalid(TypeError, r"depth must be an integer", tier("a", depth=None))  # type: ignore[arg-type]

    def test_waiting_rounds_negative(self) -> None:
        self.assertInvalid(ValueError, r"waiting_rounds must be non-negative", tier("a", waiting=-1))

    def test_waiting_rounds_must_be_int(self) -> None:
        self.assertInvalid(TypeError, r"waiting_rounds must be an integer", tier("a", waiting=0.5))  # type: ignore[arg-type]

    def test_error_names_position_not_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            queue_depth([tier("ok"), tier("secret-name", depth=-987)], service_rate=1.0)
        message = str(ctx.exception)
        self.assertIn("tiers[1]", message)
        self.assertNotIn("987", message)
        self.assertNotIn("secret-name", message)

    def test_invalid_queuetier_instance_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "depth exceeds capacity"):
            queue_depth([QueueTier("a", 1, 2, 5)], service_rate=1.0)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate tier name 'a'"):
            queue_depth([tier("a"), tier("a")], service_rate=1.0)


class TestServiceRateAndThreshold(unittest.TestCase):
    def test_rate_zero_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite positive"):
            queue_depth([tier("a")], service_rate=0)

    def test_rate_negative_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite positive"):
            queue_depth([tier("a")], service_rate=-1.0)

    def test_rate_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite positive"):
            queue_depth([tier("a")], service_rate=float("nan"))

    def test_rate_infinite_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite positive"):
            queue_depth([tier("a")], service_rate=float("inf"))

    def test_rate_must_be_number(self) -> None:
        with self.assertRaisesRegex(TypeError, "service_rate must be a number"):
            queue_depth([tier("a")], service_rate="10")  # type: ignore[arg-type]

    def test_rate_bool_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "service_rate must be a number"):
            queue_depth([tier("a")], service_rate=True)  # type: ignore[arg-type]

    def test_starvation_rounds_zero_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "starvation_rounds must be at least 1"):
            queue_depth([tier("a")], service_rate=1.0, starvation_rounds=0)

    def test_starvation_rounds_must_be_int(self) -> None:
        with self.assertRaisesRegex(TypeError, "starvation_rounds must be an integer"):
            queue_depth([tier("a")], service_rate=1.0, starvation_rounds=2.0)  # type: ignore[arg-type]

    def test_rate_required_keyword(self) -> None:
        with self.assertRaises(TypeError):
            queue_depth([tier("a")], 1.0)  # type: ignore[misc]


class TestTierReportTypes(unittest.TestCase):
    def test_tier_report_has_expected_fields(self) -> None:
        names = {f.name for f in dataclasses.fields(TierReport)}
        self.assertEqual(names, {"name", "weight", "capacity", "depth", "waiting_rounds",
                                 "utilization", "weight_share", "drain_seconds", "starved"})

    def test_queue_tier_defaults_waiting_rounds(self) -> None:
        self.assertEqual(QueueTier("a", 1, 1, 0).waiting_rounds, 0)


if __name__ == "__main__":
    unittest.main()
