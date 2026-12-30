import dataclasses
import unittest

from repo_ready.d30a_token_bucket_001 import (
    AcquireRequest,
    AcquireResult,
    BucketConfig,
    BucketSnapshot,
    MultiKeyTokenBucket,
    acquire_batch,
)


def make(capacity: int = 3, rate: float = 1.0) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(BucketConfig(capacity=capacity, rate=rate))


class TestBucketConfig(unittest.TestCase):
    def test_stores_values(self) -> None:
        cfg = BucketConfig(capacity=5, rate=2)
        self.assertEqual(cfg.capacity, 5)
        self.assertEqual(cfg.rate, 2.0)
        self.assertIsInstance(cfg.rate, float)

    def test_is_frozen(self) -> None:
        cfg = BucketConfig(capacity=1, rate=1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.capacity = 2  # type: ignore[misc]

    def test_rejects_bad_capacity(self) -> None:
        for value in (0, -1, True, 1.0, "3", None):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    BucketConfig(capacity=value, rate=1.0)  # type: ignore[arg-type]

    def test_capacity_wrong_type_is_type_error(self) -> None:
        for value in (1.0, "3", None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=value, rate=1.0)  # type: ignore[arg-type]

    def test_rejects_bad_rate(self) -> None:
        for value in (0, -0.5, float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, rate=value)

    def test_rate_wrong_type_is_type_error(self) -> None:
        for value in ("1", None, True, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=1, rate=value)  # type: ignore[arg-type]

    def test_rate_above_ceiling_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, rate=1e13)

    def test_huge_int_rate_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, rate=10**400)

    def test_huge_int_capacity_is_accepted_as_int(self) -> None:
        self.assertEqual(BucketConfig(capacity=10**30, rate=1.0).capacity, 10**30)


class TestAcquireRequest(unittest.TestCase):
    def test_defaults_cost_to_one(self) -> None:
        self.assertEqual(AcquireRequest(key="a", now=0).cost, 1)

    def test_rejects_empty_or_non_str_key(self) -> None:
        with self.assertRaises(ValueError):
            AcquireRequest(key="", now=0)
        for value in (None, 1, b"a", ("a",)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    AcquireRequest(key=value, now=0)  # type: ignore[arg-type]

    def test_rejects_bad_now(self) -> None:
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    AcquireRequest(key="a", now=value)
        for value in ("0", None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    AcquireRequest(key="a", now=value)  # type: ignore[arg-type]

    def test_huge_int_now_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            AcquireRequest(key="a", now=10**400)

    def test_rejects_bad_cost(self) -> None:
        for value in (0, -2):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    AcquireRequest(key="a", now=0, cost=value)
        for value in (1.0, "1", None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    AcquireRequest(key="a", now=0, cost=value)  # type: ignore[arg-type]


class TestTryAcquire(unittest.TestCase):
    def test_new_bucket_starts_full(self) -> None:
        bucket = make(capacity=3)
        for _ in range(3):
            self.assertTrue(bucket.try_acquire("a", 0).granted)
        self.assertFalse(bucket.try_acquire("a", 0).granted)

    def test_grant_result_fields(self) -> None:
        bucket = make(capacity=2, rate=1.0)
        result = bucket.try_acquire("a", 0)
        self.assertEqual(result, AcquireResult("a", True, 1.0, 0.0))

    def test_denial_reports_wait_and_consumes_nothing(self) -> None:
        bucket = make(capacity=1, rate=2.0)
        self.assertTrue(bucket.try_acquire("a", 0).granted)
        denied = bucket.try_acquire("a", 0)
        self.assertFalse(denied.granted)
        self.assertAlmostEqual(denied.wait_seconds, 0.5)
        self.assertAlmostEqual(denied.tokens_remaining, 0.0)
        # Still denied at the same instant: the denial consumed nothing.
        self.assertFalse(bucket.try_acquire("a", 0).granted)

    def test_refill_is_linear_in_elapsed_time(self) -> None:
        bucket = make(capacity=10, rate=2.0)
        for _ in range(10):
            bucket.try_acquire("a", 0)
        self.assertFalse(bucket.try_acquire("a", 0.4).granted)  # 0.8 tokens
        self.assertTrue(bucket.try_acquire("a", 0.5).granted)  # 1.0 tokens

    def test_refill_clamps_at_capacity(self) -> None:
        bucket = make(capacity=3, rate=1.0)
        bucket.try_acquire("a", 0)
        result = bucket.try_acquire("a", 1000)
        self.assertTrue(result.granted)
        self.assertAlmostEqual(result.tokens_remaining, 2.0)

    def test_burst_ceiling_limits_grants_after_long_idle(self) -> None:
        bucket = make(capacity=4, rate=1.0)
        for _ in range(4):
            bucket.try_acquire("a", 0)
        grants = [bucket.try_acquire("a", 10_000).granted for _ in range(6)]
        self.assertEqual(grants, [True, True, True, True, False, False])

    def test_multi_token_cost(self) -> None:
        bucket = make(capacity=5, rate=1.0)
        self.assertTrue(bucket.try_acquire("a", 0, cost=3).granted)
        denied = bucket.try_acquire("a", 0, cost=3)
        self.assertFalse(denied.granted)
        self.assertAlmostEqual(denied.wait_seconds, 1.0)
        self.assertTrue(bucket.try_acquire("a", 0, cost=2).granted)

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        bucket = make(capacity=3, rate=1.0)
        self.assertTrue(bucket.try_acquire("a", 0, cost=3).granted)

    def test_cost_above_capacity_is_value_error(self) -> None:
        bucket = make(capacity=3, rate=1.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 0, cost=4)
        # Rejected before any state was created.
        self.assertEqual(bucket.keys(), [])

    def test_time_backwards_is_value_error(self) -> None:
        bucket = make()
        bucket.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 4)

    def test_same_timestamp_is_allowed(self) -> None:
        bucket = make(capacity=1)
        bucket.try_acquire("a", 7)
        self.assertFalse(bucket.try_acquire("a", 7).granted)

    def test_invalid_arguments_raise_documented_errors(self) -> None:
        bucket = make()
        with self.assertRaises(ValueError):
            bucket.try_acquire("", 0)
        with self.assertRaises(TypeError):
            bucket.try_acquire(3, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", float("nan"))
        with self.assertRaises(TypeError):
            bucket.try_acquire("a", "0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket.try_acquire("a", 0, cost=[1])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 0, cost=0)
        self.assertEqual(bucket.keys(), [])

    def test_huge_int_arguments_are_value_errors_not_overflow(self) -> None:
        bucket = make()
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 10**400)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 0, cost=10**400)


class TestKeysAreIndependent(unittest.TestCase):
    def test_exhausting_one_key_leaves_others_full(self) -> None:
        bucket = make(capacity=2)
        bucket.try_acquire("a", 0)
        bucket.try_acquire("a", 0)
        self.assertFalse(bucket.try_acquire("a", 0).granted)
        self.assertTrue(bucket.try_acquire("b", 0).granted)
        self.assertTrue(bucket.try_acquire("b", 0).granted)

    def test_keys_are_sorted(self) -> None:
        bucket = make()
        for key in ("zeta", "alpha", "mid"):
            bucket.try_acquire(key, 0)
        self.assertEqual(bucket.keys(), ["alpha", "mid", "zeta"])

    def test_keys_are_case_sensitive(self) -> None:
        bucket = make(capacity=1)
        bucket.try_acquire("A", 0)
        self.assertTrue(bucket.try_acquire("a", 0).granted)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        bucket = make(capacity=2)
        self.assertEqual(bucket.wait_time("a", 0), 0.0)

    def test_estimates_time_until_cost_available(self) -> None:
        bucket = make(capacity=4, rate=2.0)
        for _ in range(4):
            bucket.try_acquire("a", 0)
        self.assertAlmostEqual(bucket.wait_time("a", 0), 0.5)
        self.assertAlmostEqual(bucket.wait_time("a", 0, cost=3), 1.5)

    def test_wait_time_is_consistent_with_acquire(self) -> None:
        bucket = make(capacity=2, rate=4.0)
        bucket.try_acquire("a", 0)
        bucket.try_acquire("a", 0)
        wait = bucket.wait_time("a", 0)
        self.assertFalse(bucket.try_acquire("a", wait - 1e-6).granted)
        self.assertTrue(bucket.try_acquire("a", wait).granted)

    def test_does_not_consume(self) -> None:
        bucket = make(capacity=1, rate=1.0)
        bucket.try_acquire("a", 0)
        bucket.wait_time("a", 0.5)
        self.assertAlmostEqual(bucket.snapshot("a", 0.5).tokens, 0.5)

    def test_wait_time_validates_cost_and_key(self) -> None:
        bucket = make(capacity=2)
        with self.assertRaises(ValueError):
            bucket.wait_time("a", 0, cost=3)
        with self.assertRaises(TypeError):
            bucket.wait_time(None, 0)  # type: ignore[arg-type]


class TestSnapshotAndReset(unittest.TestCase):
    def test_snapshot_refills_without_consuming(self) -> None:
        bucket = make(capacity=5, rate=1.0)
        for _ in range(5):
            bucket.try_acquire("a", 0)
        snap = bucket.snapshot("a", 2.0)
        self.assertEqual(snap, BucketSnapshot("a", 2.0, 5, 2.0))
        self.assertTrue(bucket.try_acquire("a", 2.0, cost=2).granted)

    def test_snapshot_of_unknown_key_is_full(self) -> None:
        snap = make(capacity=3).snapshot("new", 0)
        self.assertEqual(snap.tokens, 3.0)

    def test_snapshot_validates_arguments(self) -> None:
        bucket = make()
        with self.assertRaises(ValueError):
            bucket.snapshot("", 0)
        with self.assertRaises(TypeError):
            bucket.snapshot("a", None)  # type: ignore[arg-type]

    def test_reset_forgets_key(self) -> None:
        bucket = make(capacity=1)
        bucket.try_acquire("a", 0)
        self.assertTrue(bucket.reset("a"))
        self.assertTrue(bucket.try_acquire("a", 0).granted)

    def test_reset_unknown_key_returns_false(self) -> None:
        self.assertFalse(make().reset("nobody"))

    def test_reset_validates_key(self) -> None:
        with self.assertRaises(TypeError):
            make().reset(1)  # type: ignore[arg-type]


class TestConstructorValidation(unittest.TestCase):
    def test_config_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(config={"capacity": 1, "rate": 1.0})  # type: ignore[arg-type]


class TestAcquireBatch(unittest.TestCase):
    def test_empty_batch_returns_empty_list(self) -> None:
        self.assertEqual(acquire_batch(make(), []), [])

    def test_applies_in_input_order(self) -> None:
        bucket = make(capacity=1, rate=1.0)
        results = acquire_batch(
            bucket,
            [
                {"key": "a", "now": 0},
                {"key": "a", "now": 0},
                {"key": "b", "now": 0, "cost": 1},
            ],
        )
        self.assertEqual([r.granted for r in results], [True, False, True])
        self.assertEqual(results[1].key, "a")

    def test_accepts_acquire_requests(self) -> None:
        bucket = make(capacity=2)
        results = acquire_batch(bucket, [AcquireRequest("a", 0, 2)])
        self.assertTrue(results[0].granted)

    def test_malformed_record_leaves_limiter_untouched(self) -> None:
        bucket = make(capacity=1)
        bad_batches = [
            [{"key": "a", "now": 0}, {"key": "", "now": 0}],
            [{"key": "a", "now": 0}, {"now": 0}],
            [{"key": "a", "now": 0}, {"key": "b", "now": 0, "extra": 1}],
            [{"key": "a", "now": 0}, "not a record"],
            [{"key": "a", "now": 0}, None],
            [{"key": "a", "now": 0}, {"key": "b", "now": 0, "cost": 9}],
        ]
        for batch in bad_batches:
            with self.subTest(batch=batch):
                with self.assertRaises((TypeError, ValueError)):
                    acquire_batch(bucket, batch)
                self.assertEqual(bucket.keys(), [])

    def test_wrong_record_types_are_type_errors(self) -> None:
        bucket = make()
        with self.assertRaises(TypeError):
            acquire_batch(bucket, [["a", 0]])
        with self.assertRaises(TypeError):
            acquire_batch(bucket, [{"key": ["a"], "now": 0}])
        with self.assertRaises(TypeError):
            acquire_batch(bucket, [{"key": "a", "now": "0"}])
        with self.assertRaises(TypeError):
            acquire_batch(bucket, [{"key": "a", "now": 0, "cost": 1.5}])

    def test_missing_fields_are_value_errors(self) -> None:
        bucket = make()
        with self.assertRaises(ValueError):
            acquire_batch(bucket, [{"key": "a"}])
        with self.assertRaises(ValueError):
            acquire_batch(bucket, [{"now": 0}])

    def test_backwards_time_in_batch_rejected_before_applying(self) -> None:
        bucket = make(capacity=5)
        with self.assertRaises(ValueError):
            acquire_batch(
                bucket,
                [{"key": "a", "now": 5}, {"key": "b", "now": 1}, {"key": "a", "now": 4}],
            )
        self.assertEqual(bucket.keys(), [])

    def test_backwards_time_against_existing_state_rejected(self) -> None:
        bucket = make(capacity=5)
        bucket.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            acquire_batch(bucket, [{"key": "b", "now": 0}, {"key": "a", "now": 9}])
        self.assertEqual(bucket.keys(), ["a"])

    def test_non_iterable_records_rejected(self) -> None:
        bucket = make()
        for value in (None, 5, "ab", b"ab", {"key": "a", "now": 0}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    acquire_batch(bucket, value)  # type: ignore[arg-type]

    def test_limiter_must_be_limiter(self) -> None:
        with self.assertRaises(TypeError):
            acquire_batch(object(), [])  # type: ignore[arg-type]

    def test_result_order_is_deterministic(self) -> None:
        records = [{"key": k, "now": i} for i, k in enumerate("cabcab")]
        first = acquire_batch(make(capacity=2, rate=0.5), records)
        second = acquire_batch(make(capacity=2, rate=0.5), records)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
