import dataclasses
import math
import unittest

from repo_ready.d30b_token_bucket_141 import (
    AcquireResult,
    BucketConfig,
    BucketSnapshot,
    MultiKeyTokenBucket,
    estimate_wait_s,
    refill_tokens,
)


def make_bucket(capacity: int = 3, rate: float = 1.0, per_key=None) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(BucketConfig(capacity, rate), per_key=per_key or {})


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_normalizes_rate_to_float(self) -> None:
        cfg = BucketConfig(5, 2)
        self.assertEqual(cfg.capacity, 5)
        self.assertIsInstance(cfg.refill_per_second, float)
        self.assertEqual(cfg.refill_per_second, 2.0)

    def test_capacity_must_be_int_not_bool(self) -> None:
        for value in (2.0, "3", None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketConfig(value, 1.0)

    def test_capacity_must_be_at_least_one(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketConfig(value, 1.0)

    def test_rate_must_be_number_not_bool(self) -> None:
        for value in ("1", None, True, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketConfig(1, value)

    def test_rate_must_be_finite_and_positive(self) -> None:
        for value in (0, -0.5, math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketConfig(1, value)

    def test_huge_int_rate_is_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(1, 10 ** 400)

    def test_config_is_frozen(self) -> None:
        cfg = BucketConfig(1, 1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.capacity = 2  # type: ignore[misc]


class TestRefillTokens(unittest.TestCase):
    def test_refill_adds_elapsed_times_rate(self) -> None:
        self.assertEqual(refill_tokens(1.0, 2.0, 0.5, 10), 2.0)

    def test_refill_caps_at_capacity(self) -> None:
        self.assertEqual(refill_tokens(4.0, 100.0, 1.0, 5), 5.0)

    def test_zero_elapsed_is_identity(self) -> None:
        self.assertEqual(refill_tokens(2.5, 0.0, 1.0, 5), 2.5)

    def test_negative_elapsed_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(1.0, -0.1, 1.0, 5)

    def test_bad_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill_tokens("1", 1.0, 1.0, 5)
        with self.assertRaises(TypeError):
            refill_tokens(1.0, 1.0, 1.0, 5.0)
        with self.assertRaises(TypeError):
            refill_tokens(1.0, True, 1.0, 5)

    def test_bad_capacity_and_rate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(1.0, 1.0, 1.0, 0)
        with self.assertRaises(ValueError):
            refill_tokens(1.0, 1.0, 0.0, 5)


class TestEstimateWait(unittest.TestCase):
    def test_wait_is_deficit_over_rate(self) -> None:
        self.assertEqual(estimate_wait_s(0.0, 2.0, 0.5), 4.0)

    def test_no_wait_when_enough_tokens(self) -> None:
        self.assertEqual(estimate_wait_s(3.0, 2.0, 1.0), 0.0)

    def test_non_positive_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            estimate_wait_s(1.0, 0.0, 1.0)

    def test_non_finite_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            estimate_wait_s(math.nan, 1.0, 1.0)
        with self.assertRaises(ValueError):
            estimate_wait_s(1.0, 1.0, math.inf)


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full_and_spends(self) -> None:
        bucket = make_bucket(capacity=3)
        result = bucket.acquire("a", now=0)
        self.assertEqual(result, AcquireResult("a", True, 2.0, 0.0))

    def test_burst_ceiling_denies_after_capacity_used(self) -> None:
        bucket = make_bucket(capacity=2, rate=1.0)
        self.assertTrue(bucket.acquire("a", now=0).allowed)
        self.assertTrue(bucket.acquire("a", now=0).allowed)
        denied = bucket.acquire("a", now=0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 1.0)
        self.assertEqual(denied.remaining_tokens, 0.0)

    def test_denied_request_does_not_deduct(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0)
        bucket.acquire("a", now=0)
        bucket.acquire("a", cost=1, now=0.5)
        self.assertEqual(bucket.wait_time("a", now=0.5), 0.5)

    def test_refill_restores_tokens_over_time(self) -> None:
        bucket = make_bucket(capacity=2, rate=1.0)
        bucket.acquire("a", cost=2, now=0)
        self.assertFalse(bucket.acquire("a", now=0.5).allowed)
        self.assertTrue(bucket.acquire("a", now=1.0).allowed)

    def test_refill_never_exceeds_capacity(self) -> None:
        bucket = make_bucket(capacity=2, rate=10.0)
        bucket.acquire("a", now=0)
        result = bucket.acquire("a", cost=2, now=1000)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining_tokens, 0.0)

    def test_fractional_cost_supported(self) -> None:
        bucket = make_bucket(capacity=1, rate=2.0)
        result = bucket.acquire("a", cost=0.25, now=0)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining_tokens, 0.75)

    def test_retry_after_for_fractional_deficit(self) -> None:
        bucket = make_bucket(capacity=1, rate=4.0)
        bucket.acquire("a", now=0)
        denied = bucket.acquire("a", cost=1, now=0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)

    def test_keys_are_independent(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0)
        self.assertTrue(bucket.acquire("a", now=0).allowed)
        self.assertFalse(bucket.acquire("a", now=0).allowed)
        self.assertTrue(bucket.acquire("b", now=0).allowed)

    def test_per_key_config_overrides_default(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0, per_key={"vip": BucketConfig(5, 1.0)})
        self.assertEqual(bucket.config_for("vip").capacity, 5)
        self.assertEqual(bucket.config_for("std").capacity, 1)
        for _ in range(5):
            self.assertTrue(bucket.acquire("vip", now=0).allowed)
        self.assertFalse(bucket.acquire("vip", now=0).allowed)

    def test_cost_above_capacity_rejected(self) -> None:
        bucket = make_bucket(capacity=2)
        with self.assertRaises(ValueError):
            bucket.acquire("a", cost=3, now=0)

    def test_non_positive_cost_rejected(self) -> None:
        bucket = make_bucket()
        for cost in (0, -1, 0.0):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.acquire("a", cost=cost, now=0)

    def test_bool_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_bucket().acquire("a", cost=True, now=0)

    def test_non_numeric_cost_rejected(self) -> None:
        for cost in ("1", None, [1], {"x": 1}):
            with self.subTest(cost=cost):
                with self.assertRaises(TypeError):
                    make_bucket().acquire("a", cost=cost, now=0)

    def test_nan_and_inf_cost_rejected(self) -> None:
        for cost in (math.nan, math.inf):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    make_bucket().acquire("a", cost=cost, now=0)

    def test_huge_int_cost_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            make_bucket().acquire("a", cost=10 ** 400, now=0)

    def test_huge_int_now_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            make_bucket().acquire("a", now=10 ** 400)

    def test_bool_and_non_numeric_now_rejected(self) -> None:
        for now in (True, "0", None):
            with self.subTest(now=now):
                with self.assertRaises(TypeError):
                    make_bucket().acquire("a", now=now)

    def test_non_finite_now_rejected(self) -> None:
        for now in (math.nan, math.inf):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    make_bucket().acquire("a", now=now)

    def test_time_going_backwards_rejected(self) -> None:
        bucket = make_bucket()
        bucket.acquire("a", now=5)
        with self.assertRaises(ValueError):
            bucket.acquire("a", now=4)

    def test_same_time_is_allowed(self) -> None:
        bucket = make_bucket(capacity=1)
        bucket.acquire("a", now=5)
        self.assertFalse(bucket.acquire("a", now=5).allowed)

    def test_key_validation(self) -> None:
        bucket = make_bucket()
        for key in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    bucket.acquire(key, now=0)
        with self.assertRaises(ValueError):
            bucket.acquire("", now=0)

    def test_rejected_request_leaves_state_untouched(self) -> None:
        bucket = make_bucket(capacity=2)
        bucket.acquire("a", now=0)
        before = bucket.snapshot()
        with self.assertRaises(ValueError):
            bucket.acquire("a", cost=5, now=1)
        self.assertEqual(bucket.snapshot(), before)


class TestWaitTime(unittest.TestCase):
    def test_wait_zero_when_available(self) -> None:
        self.assertEqual(make_bucket().wait_time("a", now=0), 0.0)

    def test_wait_estimate_after_drain(self) -> None:
        bucket = make_bucket(capacity=2, rate=2.0)
        bucket.acquire("a", cost=2, now=0)
        self.assertEqual(bucket.wait_time("a", cost=2, now=0), 1.0)
        self.assertEqual(bucket.wait_time("a", cost=1, now=0), 0.5)

    def test_wait_time_does_not_mutate(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0)
        bucket.acquire("a", now=0)
        before = bucket.snapshot()
        bucket.wait_time("a", now=0.5)
        self.assertEqual(bucket.snapshot(), before)
        self.assertTrue(bucket.acquire("a", now=1.0).allowed)

    def test_wait_time_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_bucket(capacity=2).wait_time("a", cost=3, now=0)

    def test_wait_time_backwards_time_rejected(self) -> None:
        bucket = make_bucket()
        bucket.acquire("a", now=10)
        with self.assertRaises(ValueError):
            bucket.wait_time("a", now=9)


class TestConsumeBatch(unittest.TestCase):
    def test_results_follow_input_order(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0)
        results = bucket.consume_batch(
            [
                {"key": "a", "cost": 1, "now": 0},
                {"key": "b", "cost": 1, "now": 0},
                {"key": "a", "cost": 1, "now": 0},
            ]
        )
        self.assertEqual([r.key for r in results], ["a", "b", "a"])
        self.assertEqual([r.allowed for r in results], [True, True, False])

    def test_empty_batch_returns_empty_tuple(self) -> None:
        self.assertEqual(make_bucket().consume_batch([]), ())

    def test_requests_must_be_list_or_tuple(self) -> None:
        record = {"key": "a", "cost": 1, "now": 0}
        for value in (record, "abc", None, iter([record])):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(TypeError):
                    make_bucket().consume_batch(value)

    def test_record_must_be_mapping(self) -> None:
        for record in (["a", 1, 0], "a", None, 5):
            with self.subTest(record=type(record).__name__):
                with self.assertRaises(TypeError):
                    make_bucket().consume_batch([record])

    def test_record_fields_must_match_exactly(self) -> None:
        bad = [
            {"key": "a", "cost": 1},
            {"key": "a", "cost": 1, "now": 0, "extra": 1},
            {"key": "a", "now": 0, "cost": 1, "ttl": 9},
        ]
        for record in bad:
            with self.subTest(record=sorted(record)):
                with self.assertRaises(ValueError):
                    make_bucket().consume_batch([record])

    def test_bad_record_value_rolls_back_whole_batch(self) -> None:
        bucket = make_bucket(capacity=2, rate=1.0)
        bucket.acquire("a", now=0)
        before = bucket.snapshot()
        with self.assertRaises(ValueError):
            bucket.consume_batch(
                [
                    {"key": "a", "cost": 1, "now": 1},
                    {"key": "b", "cost": 1, "now": 1},
                    {"key": "a", "cost": 0, "now": 1},
                ]
            )
        self.assertEqual(bucket.snapshot(), before)

    def test_backwards_time_inside_batch_rolls_back(self) -> None:
        bucket = make_bucket()
        with self.assertRaises(ValueError):
            bucket.consume_batch(
                [
                    {"key": "a", "cost": 1, "now": 5},
                    {"key": "a", "cost": 1, "now": 4},
                ]
            )
        self.assertEqual(bucket.snapshot(), ())


class TestSnapshotAndConstruction(unittest.TestCase):
    def test_snapshot_sorted_by_key(self) -> None:
        bucket = make_bucket()
        bucket.acquire("zeta", now=0)
        bucket.acquire("alpha", now=0)
        bucket.acquire("mid", now=0)
        keys = [s.key for s in bucket.snapshot()]
        self.assertEqual(keys, ["alpha", "mid", "zeta"])

    def test_snapshot_reports_stored_state(self) -> None:
        bucket = make_bucket(capacity=4, rate=2.0)
        bucket.acquire("a", cost=1, now=3)
        (snap,) = bucket.snapshot()
        self.assertEqual(snap, BucketSnapshot("a", 3.0, 3, 4, 2.0))

    def test_empty_snapshot(self) -> None:
        self.assertEqual(make_bucket().snapshot(), ())

    def test_default_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1, "refill_per_second": 1.0})  # type: ignore[arg-type]

    def test_per_key_must_be_mapping(self) -> None:
        for value in ([("a", BucketConfig(1, 1.0))], "a", None):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(TypeError):
                    MultiKeyTokenBucket(BucketConfig(1, 1.0), per_key=value)  # type: ignore[arg-type]

    def test_per_key_values_must_be_config(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(BucketConfig(1, 1.0), per_key={"a": (1, 1.0)})  # type: ignore[dict-item]

    def test_per_key_keys_must_be_non_empty_strings(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(BucketConfig(1, 1.0), per_key={1: BucketConfig(1, 1.0)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(BucketConfig(1, 1.0), per_key={"": BucketConfig(1, 1.0)})

    def test_config_for_validates_key(self) -> None:
        with self.assertRaises(TypeError):
            make_bucket().config_for(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
