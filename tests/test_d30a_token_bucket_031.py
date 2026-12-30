import dataclasses
import unittest
from fractions import Fraction

from repo_ready.d30a_token_bucket_031 import (
    AcquireResult,
    BucketConfig,
    BucketSnapshot,
    TokenBucketLimiter,
    parse_bucket_overrides,
)


def limiter(capacity=3, refill_tokens=1, refill_period_ms=1000, overrides=None):
    return TokenBucketLimiter(
        BucketConfig(capacity, refill_tokens, refill_period_ms),
        overrides=overrides or {},
    )


def record(key="a", capacity=2, refill_tokens=1, refill_period_ms=100):
    return {
        "key": key,
        "capacity": capacity,
        "refill_tokens": refill_tokens,
        "refill_period_ms": refill_period_ms,
    }


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_is_frozen(self) -> None:
        cfg = BucketConfig(5, 2, 1000)
        self.assertEqual((cfg.capacity, cfg.refill_tokens, cfg.refill_period_ms), (5, 2, 1000))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.capacity = 9  # type: ignore[misc]

    def test_capacity_minimum_is_one(self) -> None:
        self.assertEqual(BucketConfig(1, 1, 1).capacity, 1)
        with self.assertRaises(ValueError):
            BucketConfig(0, 1, 1)

    def test_refill_tokens_minimum_is_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(1, 0, 1)

    def test_refill_period_minimum_is_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(1, 1, 0)

    def test_negative_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(-1, 1, 1)

    def test_float_capacity_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(2.0, 1, 1)  # type: ignore[arg-type]

    def test_bool_capacity_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(True, 1, 1)  # type: ignore[arg-type]

    def test_string_refill_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(1, "1", 1)  # type: ignore[arg-type]

    def test_none_refill_period_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(1, 1, None)  # type: ignore[arg-type]


class TestLimiterConstruction(unittest.TestCase):
    def test_default_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]

    def test_overrides_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketConfig(1, 1, 1), overrides=[("a", BucketConfig(1, 1, 1))])  # type: ignore[arg-type]

    def test_override_values_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            limiter(overrides={"a": (1, 1, 1)})  # type: ignore[dict-item]

    def test_override_keys_must_be_non_empty_strings(self) -> None:
        with self.assertRaises(ValueError):
            limiter(overrides={"": BucketConfig(1, 1, 1)})
        with self.assertRaises(TypeError):
            limiter(overrides={7: BucketConfig(1, 1, 1)})  # type: ignore[dict-item]

    def test_config_for_uses_override_then_default(self) -> None:
        lim = limiter(overrides={"vip": BucketConfig(10, 5, 500)})
        self.assertEqual(lim.config_for("vip"), BucketConfig(10, 5, 500))
        self.assertEqual(lim.config_for("other"), BucketConfig(3, 1, 1000))


class TestTryAcquire(unittest.TestCase):
    def test_new_bucket_starts_full_and_drains(self) -> None:
        lim = limiter(capacity=3)
        results = [lim.try_acquire("k", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results], [2, 1, 0, 0])
        self.assertIsInstance(results[0], AcquireResult)

    def test_denied_result_reports_retry_after(self) -> None:
        lim = limiter(capacity=1, refill_tokens=1, refill_period_ms=1000)
        lim.try_acquire("k", 0)
        denied = lim.try_acquire("k", 250)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_ms, 750)
        self.assertEqual(denied.cost, 1)

    def test_allowed_result_has_zero_retry(self) -> None:
        lim = limiter(capacity=2)
        self.assertEqual(lim.try_acquire("k", 0).retry_after_ms, 0)

    def test_keys_are_independent(self) -> None:
        lim = limiter(capacity=1)
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertFalse(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("b", 0).allowed)

    def test_refill_is_proportional_to_elapsed_time(self) -> None:
        lim = limiter(capacity=5, refill_tokens=2, refill_period_ms=1000)
        for _ in range(5):
            lim.try_acquire("k", 0)
        self.assertEqual(lim.available("k", 500).available, 1)
        self.assertEqual(lim.available("k", 1000).available, 2)

    def test_refill_is_capped_at_capacity(self) -> None:
        lim = limiter(capacity=3, refill_tokens=1, refill_period_ms=100)
        lim.try_acquire("k", 0)
        self.assertEqual(lim.available("k", 10_000_000).available, 3)

    def test_fractional_refill_accumulates_exactly(self) -> None:
        lim = limiter(capacity=1, refill_tokens=1, refill_period_ms=3)
        lim.try_acquire("k", 0)
        self.assertFalse(lim.try_acquire("k", 1).allowed)
        self.assertFalse(lim.try_acquire("k", 2).allowed)
        self.assertTrue(lim.try_acquire("k", 3).allowed)

    def test_weighted_cost_consumes_multiple_tokens(self) -> None:
        lim = limiter(capacity=5)
        result = lim.try_acquire("k", 0, cost=3)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 2)
        self.assertEqual(result.cost, 3)
        self.assertFalse(lim.try_acquire("k", 0, cost=3).allowed)

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        lim = limiter(capacity=4)
        self.assertTrue(lim.try_acquire("k", 0, cost=4).allowed)

    def test_cost_above_burst_capacity_raises(self) -> None:
        lim = limiter(capacity=4)
        with self.assertRaises(ValueError):
            lim.try_acquire("k", 0, cost=5)

    def test_zero_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("k", 0, cost=0)

    def test_bool_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire("k", 0, cost=True)  # type: ignore[arg-type]

    def test_float_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire("k", 0, cost=1.0)  # type: ignore[arg-type]

    def test_per_key_override_capacity(self) -> None:
        lim = limiter(capacity=1, overrides={"vip": BucketConfig(3, 1, 1000)})
        self.assertTrue(all(lim.try_acquire("vip", 0).allowed for _ in range(3)))
        self.assertFalse(lim.try_acquire("vip", 0).allowed)
        self.assertTrue(lim.try_acquire("plain", 0).allowed)
        self.assertFalse(lim.try_acquire("plain", 0).allowed)

    def test_override_applies_to_refill(self) -> None:
        lim = limiter(capacity=1, refill_tokens=1, refill_period_ms=1000,
                      overrides={"fast": BucketConfig(1, 1, 10)})
        lim.try_acquire("fast", 0)
        self.assertTrue(lim.try_acquire("fast", 10).allowed)


class TestTimeHandling(unittest.TestCase):
    def test_clock_going_backwards_raises(self) -> None:
        lim = limiter()
        lim.try_acquire("a", 100)
        with self.assertRaises(ValueError):
            lim.try_acquire("b", 99)

    def test_same_instant_is_allowed(self) -> None:
        lim = limiter(capacity=2)
        lim.try_acquire("a", 5)
        self.assertTrue(lim.try_acquire("a", 5).allowed)

    def test_negative_time_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("k", -1)

    def test_float_time_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire("k", 1.5)  # type: ignore[arg-type]

    def test_bool_time_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire("k", True)  # type: ignore[arg-type]

    def test_huge_time_is_exact_integer(self) -> None:
        lim = limiter(capacity=2, refill_tokens=1, refill_period_ms=10)
        huge = 10**30
        lim.try_acquire("k", 0)
        lim.try_acquire("k", 0)
        result = lim.try_acquire("k", huge)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 1)

    def test_available_does_not_consume_or_move_clock(self) -> None:
        lim = limiter(capacity=2)
        lim.try_acquire("k", 0)
        self.assertEqual(lim.available("k", 0).available, 1)
        self.assertEqual(lim.available("k", 0).available, 1)
        self.assertTrue(lim.try_acquire("k", 0).allowed)


class TestAvailableAndWait(unittest.TestCase):
    def test_available_for_unknown_key_is_capacity(self) -> None:
        snap = limiter(capacity=7).available("new", 123)
        self.assertEqual(snap, BucketSnapshot(key="new", available=7, capacity=7))

    def test_available_validates_key(self) -> None:
        with self.assertRaises(ValueError):
            limiter().available("", 0)
        with self.assertRaises(TypeError):
            limiter().available(None, 0)  # type: ignore[arg-type]

    def test_wait_zero_when_tokens_present(self) -> None:
        self.assertEqual(limiter(capacity=2).wait_time_ms("k", 0, cost=2), 0)

    def test_wait_is_ceiling_of_refill_time(self) -> None:
        lim = limiter(capacity=1, refill_tokens=1, refill_period_ms=3)
        lim.try_acquire("k", 0)
        # need 1 token at 1 token / 3 ms: exactly 3 ms from t=0, 2 ms from t=1
        self.assertEqual(lim.wait_time_ms("k", 0), 3)
        self.assertEqual(lim.wait_time_ms("k", 1), 2)

    def test_wait_for_multiple_tokens(self) -> None:
        lim = limiter(capacity=5, refill_tokens=2, refill_period_ms=1000)
        for _ in range(5):
            lim.try_acquire("k", 0)
        # 4 tokens at 2 per second = 2000 ms
        self.assertEqual(lim.wait_time_ms("k", 0, cost=4), 2000)

    def test_wait_matches_retry_after(self) -> None:
        lim = limiter(capacity=2, refill_tokens=3, refill_period_ms=7)
        lim.try_acquire("k", 0)
        lim.try_acquire("k", 0)
        wait = lim.wait_time_ms("k", 0)
        self.assertEqual(lim.try_acquire("k", 0).retry_after_ms, wait)
        early = limiter(capacity=2, refill_tokens=3, refill_period_ms=7)
        early.try_acquire("k", 0)
        early.try_acquire("k", 0)
        self.assertFalse(early.try_acquire("k", wait - 1).allowed)
        self.assertTrue(lim.try_acquire("k", wait).allowed)

    def test_wait_does_not_consume(self) -> None:
        lim = limiter(capacity=1)
        lim.try_acquire("k", 0)
        lim.wait_time_ms("k", 0)
        self.assertEqual(lim.available("k", 0).available, 0)

    def test_wait_above_burst_raises(self) -> None:
        with self.assertRaises(ValueError):
            limiter(capacity=2).wait_time_ms("k", 0, cost=3)

    def test_wait_rejects_bad_cost(self) -> None:
        with self.assertRaises(TypeError):
            limiter().wait_time_ms("k", 0, cost="1")  # type: ignore[arg-type]


class TestKeysAndOrdering(unittest.TestCase):
    def test_empty_limiter_has_no_keys(self) -> None:
        self.assertEqual(limiter().keys(), ())

    def test_keys_sorted_and_only_seen_ones(self) -> None:
        lim = limiter()
        lim.try_acquire("zeta", 0)
        lim.try_acquire("alpha", 0)
        lim.available("peek", 0)
        self.assertEqual(lim.keys(), ("alpha", "zeta"))

    def test_parse_output_is_sorted_regardless_of_input_order(self) -> None:
        first = parse_bucket_overrides([record("b"), record("a")])
        second = parse_bucket_overrides([record("a"), record("b")])
        self.assertEqual(list(first), ["a", "b"])
        self.assertEqual(first, second)

    def test_fraction_state_not_exposed_as_float(self) -> None:
        lim = limiter(capacity=1, refill_tokens=1, refill_period_ms=3)
        lim.try_acquire("k", 0)
        bucket = lim._buckets["k"]
        self.assertIsInstance(bucket.tokens, Fraction)


class TestParseBucketOverrides(unittest.TestCase):
    def test_valid_records_build_configs(self) -> None:
        result = parse_bucket_overrides([record("a", 2, 3, 4)])
        self.assertEqual(result, {"a": BucketConfig(2, 3, 4)})

    def test_empty_iterable_gives_empty_mapping(self) -> None:
        self.assertEqual(parse_bucket_overrides([]), {})

    def test_generator_input_accepted(self) -> None:
        result = parse_bucket_overrides(record(k) for k in ("x", "y"))
        self.assertEqual(sorted(result), ["x", "y"])

    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            parse_bucket_overrides(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_bucket_overrides(record())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_bucket_overrides("abc")  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            parse_bucket_overrides([["a", 1, 1, 1]])  # type: ignore[list-item]

    def test_missing_field_rejected(self) -> None:
        bad = record()
        del bad["capacity"]
        with self.assertRaises(ValueError):
            parse_bucket_overrides([bad])

    def test_unknown_field_rejected(self) -> None:
        bad = record()
        bad["extra"] = 1
        with self.assertRaises(ValueError):
            parse_bucket_overrides([bad])

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_bucket_overrides([record("a"), record("a")])

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_bucket_overrides([record("")])

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_bucket_overrides([record(5)])  # type: ignore[arg-type]

    def test_unhashable_key_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_bucket_overrides([record(["a"])])  # type: ignore[arg-type]

    def test_invalid_numeric_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_bucket_overrides([record(capacity=0)])
        with self.assertRaises(TypeError):
            parse_bucket_overrides([record(refill_period_ms="100")])  # type: ignore[arg-type]

    def test_invalid_record_does_not_partially_build(self) -> None:
        with self.assertRaises(TypeError):
            parse_bucket_overrides([record("a"), None])  # type: ignore[list-item]


class TestSnapshotDataclasses(unittest.TestCase):
    def test_snapshot_and_result_are_frozen(self) -> None:
        snap = limiter().available("k", 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.available = 0  # type: ignore[misc]
        result = limiter().try_acquire("k", 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.allowed = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
