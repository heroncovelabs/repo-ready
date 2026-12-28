import dataclasses
import math
import unittest

from repo_ready.d28f_token_bucket_001 import (
    AcquireResult,
    BucketSnapshot,
    BucketSpec,
    MultiKeyTokenBucket,
    refill_tokens,
    time_until_available,
)


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec_is_stored(self) -> None:
        spec = BucketSpec(capacity=5, refill_per_second=2)
        self.assertEqual(spec.capacity, 5)
        self.assertEqual(spec.refill_per_second, 2.0)
        self.assertIsInstance(spec.refill_per_second, float)

    def test_capacity_boundary_one_accepted(self) -> None:
        self.assertEqual(BucketSpec(1, 0.5).capacity, 1)

    def test_capacity_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(0, 1.0)

    def test_capacity_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(-3, 1.0)

    def test_capacity_wrong_type_rejected(self) -> None:
        for value in (2.0, "2", None, [2]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketSpec(value, 1.0)

    def test_capacity_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(True, 1.0)

    def test_rate_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, 0)

    def test_rate_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, -0.1)

    def test_rate_non_finite_rejected(self) -> None:
        for value in (math.inf, -math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketSpec(1, value)

    def test_rate_too_large_int_raises_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, 10**400)

    def test_rate_wrong_type_rejected(self) -> None:
        for value in ("1.0", None, [1.0]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketSpec(1, value)

    def test_rate_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(1, True)

    def test_is_frozen(self) -> None:
        spec = BucketSpec(1, 1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.capacity = 2  # type: ignore[misc]


class TestRefillTokens(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = BucketSpec(capacity=10, refill_per_second=2.0)

    def test_linear_refill(self) -> None:
        self.assertEqual(refill_tokens(1.0, 1.5, self.spec), 4.0)

    def test_zero_elapsed_is_identity(self) -> None:
        self.assertEqual(refill_tokens(3.0, 0, self.spec), 3.0)

    def test_capped_at_capacity(self) -> None:
        self.assertEqual(refill_tokens(9.0, 100, self.spec), 10.0)

    def test_exactly_at_capacity(self) -> None:
        self.assertEqual(refill_tokens(8.0, 1.0, self.spec), 10.0)

    def test_negative_elapsed_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(1.0, -0.001, self.spec)

    def test_negative_tokens_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(-1.0, 1.0, self.spec)

    def test_non_finite_elapsed_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(1.0, math.inf, self.spec)

    def test_huge_int_elapsed_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(1.0, 10**400, self.spec)

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill_tokens("1", 1.0, self.spec)
        with self.assertRaises(TypeError):
            refill_tokens(1.0, None, self.spec)
        with self.assertRaises(TypeError):
            refill_tokens(1.0, 1.0, {"capacity": 1})  # type: ignore[arg-type]


class TestTimeUntilAvailable(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = BucketSpec(capacity=4, refill_per_second=2.0)

    def test_enough_tokens_means_no_wait(self) -> None:
        self.assertEqual(time_until_available(2.0, 2, self.spec), 0.0)

    def test_wait_is_deficit_over_rate(self) -> None:
        self.assertEqual(time_until_available(0.0, 3, self.spec), 1.5)

    def test_cost_equal_capacity_from_empty(self) -> None:
        self.assertEqual(time_until_available(0.0, 4, self.spec), 2.0)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            time_until_available(4.0, 5, self.spec)

    def test_cost_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            time_until_available(1.0, 0, self.spec)

    def test_cost_bool_and_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            time_until_available(1.0, True, self.spec)
        with self.assertRaises(TypeError):
            time_until_available(1.0, 1.0, self.spec)

    def test_negative_tokens_rejected(self) -> None:
        with self.assertRaises(ValueError):
            time_until_available(-1.0, 1, self.spec)


class TestMultiKeyTokenBucketConstruction(unittest.TestCase):
    def test_default_only(self) -> None:
        bucket = MultiKeyTokenBucket(BucketSpec(2, 1.0))
        self.assertEqual(bucket.spec_for("anything"), BucketSpec(2, 1.0))

    def test_overrides_apply_per_key(self) -> None:
        bucket = MultiKeyTokenBucket(
            BucketSpec(2, 1.0), overrides={"api": BucketSpec(9, 3.0)}
        )
        self.assertEqual(bucket.spec_for("api"), BucketSpec(9, 3.0))
        self.assertEqual(bucket.spec_for("web"), BucketSpec(2, 1.0))

    def test_default_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_overrides_wrong_container_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(BucketSpec(1, 1.0), overrides=[("a", BucketSpec(1, 1.0))])  # type: ignore[arg-type]

    def test_override_value_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(BucketSpec(1, 1.0), overrides={"a": (1, 1.0)})  # type: ignore[dict-item]

    def test_override_key_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(BucketSpec(1, 1.0), overrides={1: BucketSpec(1, 1.0)})  # type: ignore[dict-item]

    def test_override_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(BucketSpec(1, 1.0), overrides={"": BucketSpec(1, 1.0)})

    def test_none_overrides_means_no_overrides(self) -> None:
        bucket = MultiKeyTokenBucket(BucketSpec(1, 1.0), overrides=None)
        self.assertEqual(bucket.spec_for("k"), BucketSpec(1, 1.0))


class TestTryAcquire(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = MultiKeyTokenBucket(BucketSpec(capacity=3, refill_per_second=1.0))

    def test_new_bucket_starts_full_and_drains(self) -> None:
        results = [self.bucket.try_acquire("a", now=0) for _ in range(3)]
        self.assertTrue(all(r.allowed for r in results))
        self.assertEqual([r.remaining for r in results], [2.0, 1.0, 0.0])

    def test_denied_when_empty_reports_retry_after(self) -> None:
        for _ in range(3):
            self.bucket.try_acquire("a", now=0)
        denied = self.bucket.try_acquire("a", now=0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 1.0)
        self.assertEqual(denied.remaining, 0.0)

    def test_denied_does_not_consume(self) -> None:
        for _ in range(3):
            self.bucket.try_acquire("a", now=0)
        self.bucket.try_acquire("a", now=0)
        self.bucket.try_acquire("a", now=0)
        self.assertEqual(self.bucket.available("a", now=1), 1.0)

    def test_refill_restores_access(self) -> None:
        for _ in range(3):
            self.bucket.try_acquire("a", now=0)
        self.assertFalse(self.bucket.try_acquire("a", now=0.5).allowed)
        self.assertTrue(self.bucket.try_acquire("a", now=1.0).allowed)

    def test_burst_ceiling_caps_idle_accumulation(self) -> None:
        self.bucket.try_acquire("a", now=0)
        self.assertEqual(self.bucket.available("a", now=1000), 3.0)

    def test_multi_token_cost(self) -> None:
        result = self.bucket.try_acquire("a", 2, now=0)
        self.assertTrue(result.allowed)
        self.assertEqual(result.cost, 2)
        self.assertEqual(result.remaining, 1.0)
        denied = self.bucket.try_acquire("a", 2, now=0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 1.0)

    def test_cost_above_capacity_rejected_without_touching_clock(self) -> None:
        self.bucket.try_acquire("a", now=0)
        with self.assertRaises(ValueError):
            self.bucket.try_acquire("a", 4, now=5)
        # Clock was not advanced, so the earlier time is still valid.
        self.assertEqual(self.bucket.available("a", now=0), 2.0)

    def test_invalid_cost_rejected(self) -> None:
        for cost in (0, -1, 1.0, True, "1", None):
            with self.subTest(cost=cost):
                with self.assertRaises((TypeError, ValueError)):
                    self.bucket.try_acquire("a", cost, now=0)

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.try_acquire("", now=0)

    def test_non_str_key_rejected(self) -> None:
        for key in (None, 1, b"a", ["a"]):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    self.bucket.try_acquire(key, now=0)  # type: ignore[arg-type]

    def test_now_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            self.bucket.try_acquire("a", 1, 0)  # type: ignore[misc]

    def test_now_wrong_type_rejected(self) -> None:
        for now in ("0", None, True):
            with self.subTest(now=now):
                with self.assertRaises(TypeError):
                    self.bucket.try_acquire("a", now=now)  # type: ignore[arg-type]

    def test_now_non_finite_or_huge_rejected(self) -> None:
        for now in (math.nan, math.inf, 10**400):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    self.bucket.try_acquire("a", now=now)

    def test_backwards_clock_rejected(self) -> None:
        self.bucket.try_acquire("a", now=10)
        with self.assertRaises(ValueError):
            self.bucket.try_acquire("a", now=9)

    def test_backwards_clock_is_per_key(self) -> None:
        self.bucket.try_acquire("a", now=10)
        # A different key has its own clock, so an earlier time is fine for it.
        self.assertTrue(self.bucket.try_acquire("b", now=1).allowed)

    def test_result_is_frozen_dataclass(self) -> None:
        result = self.bucket.try_acquire("a", now=0)
        self.assertIsInstance(result, AcquireResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.allowed = False  # type: ignore[misc]


class TestKeyIsolationAndOverrides(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        bucket = MultiKeyTokenBucket(BucketSpec(1, 1.0))
        self.assertTrue(bucket.try_acquire("a", now=0).allowed)
        self.assertFalse(bucket.try_acquire("a", now=0).allowed)
        self.assertTrue(bucket.try_acquire("b", now=0).allowed)

    def test_override_capacity_and_rate_used(self) -> None:
        bucket = MultiKeyTokenBucket(
            BucketSpec(1, 1.0), overrides={"big": BucketSpec(5, 5.0)}
        )
        for _ in range(5):
            self.assertTrue(bucket.try_acquire("big", now=0).allowed)
        self.assertFalse(bucket.try_acquire("big", now=0).allowed)
        self.assertEqual(bucket.wait_time("big", 1, now=0), 0.2)
        self.assertTrue(bucket.try_acquire("small", 1, now=0).allowed)
        self.assertFalse(bucket.try_acquire("small", 1, now=0).allowed)

    def test_cost_checked_against_override_capacity(self) -> None:
        bucket = MultiKeyTokenBucket(
            BucketSpec(1, 1.0), overrides={"big": BucketSpec(5, 5.0)}
        )
        self.assertTrue(bucket.try_acquire("big", 5, now=0).allowed)
        with self.assertRaises(ValueError):
            bucket.try_acquire("small", 2, now=0)


class TestWaitTime(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = MultiKeyTokenBucket(BucketSpec(capacity=2, refill_per_second=4.0))

    def test_zero_when_available(self) -> None:
        self.assertEqual(self.bucket.wait_time("a", 2, now=0), 0.0)

    def test_estimate_matches_actual_wait(self) -> None:
        self.bucket.try_acquire("a", 2, now=0)
        wait = self.bucket.wait_time("a", 1, now=0)
        self.assertEqual(wait, 0.25)
        self.assertFalse(self.bucket.try_acquire("a", 1, now=wait - 0.01).allowed)
        self.assertTrue(self.bucket.try_acquire("a", 1, now=wait).allowed)

    def test_wait_time_does_not_consume(self) -> None:
        self.bucket.wait_time("a", 2, now=0)
        self.assertEqual(self.bucket.available("a", now=0), 2.0)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.wait_time("a", 3, now=0)

    def test_invalid_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.bucket.wait_time("a", 1.5, now=0)  # type: ignore[arg-type]


class TestAcquireBatch(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = MultiKeyTokenBucket(BucketSpec(capacity=2, refill_per_second=1.0))

    def test_processes_in_given_order(self) -> None:
        results = self.bucket.acquire_batch(
            [("a", 1), ("b", 2), ("a", 1), ("a", 1)], now=0
        )
        self.assertEqual(
            [(r.key, r.allowed) for r in results],
            [("a", True), ("b", True), ("a", True), ("a", False)],
        )
        self.assertIsInstance(results, tuple)

    def test_empty_batch_returns_empty_tuple(self) -> None:
        self.assertEqual(self.bucket.acquire_batch([], now=0), ())

    def test_generator_input_accepted(self) -> None:
        results = self.bucket.acquire_batch((("a", 1) for _ in range(2)), now=0)
        self.assertEqual(len(results), 2)

    def test_malformed_record_leaves_state_untouched(self) -> None:
        with self.assertRaises(TypeError):
            self.bucket.acquire_batch([("a", 1), ("b",)], now=0)
        # The valid first record must not have been applied.
        self.assertEqual(self.bucket.available("a", now=0), 2.0)

    def test_record_not_a_pair_rejected(self) -> None:
        for record in ("ab", 5, None, ("a", 1, 2), {"a": 1}):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    self.bucket.acquire_batch([record], now=0)  # type: ignore[list-item]

    def test_record_with_bad_key_or_cost_rejected(self) -> None:
        bad = [(["a"], 1), ("", 1), ("a", 0), ("a", True), ("a", 3)]
        for record in bad:
            with self.subTest(record=record):
                with self.assertRaises((TypeError, ValueError)):
                    self.bucket.acquire_batch([record], now=0)  # type: ignore[list-item]

    def test_requests_must_be_iterable(self) -> None:
        for value in (None, 5, "ab", b"ab"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    self.bucket.acquire_batch(value, now=0)  # type: ignore[arg-type]

    def test_list_record_accepted(self) -> None:
        results = self.bucket.acquire_batch([["a", 1]], now=0)
        self.assertTrue(results[0].allowed)

    def test_bad_now_rejected_before_mutation(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.acquire_batch([("a", 1)], now=math.nan)
        self.assertEqual(self.bucket.available("a", now=0), 2.0)

    def test_batch_is_checked_against_capacity_before_mutation(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.acquire_batch([("a", 1), ("a", 3)], now=0)
        self.assertEqual(self.bucket.available("a", now=0), 2.0)


class TestSnapshot(unittest.TestCase):
    def test_empty_bucket_snapshot_is_empty_tuple(self) -> None:
        bucket = MultiKeyTokenBucket(BucketSpec(1, 1.0))
        self.assertEqual(bucket.snapshot(now=0), ())

    def test_sorted_by_key_regardless_of_insertion_order(self) -> None:
        bucket = MultiKeyTokenBucket(BucketSpec(3, 1.0))
        for key in ("zeta", "alpha", "mid"):
            bucket.try_acquire(key, now=0)
        keys = [row.key for row in bucket.snapshot(now=0)]
        self.assertEqual(keys, ["alpha", "mid", "zeta"])

    def test_snapshot_reports_refilled_tokens(self) -> None:
        bucket = MultiKeyTokenBucket(BucketSpec(4, 2.0))
        bucket.try_acquire("a", 4, now=0)
        (row,) = bucket.snapshot(now=1)
        self.assertIsInstance(row, BucketSnapshot)
        self.assertEqual(row.tokens, 2.0)
        self.assertEqual(row.capacity, 4)
        self.assertEqual(row.refill_per_second, 2.0)

    def test_snapshot_bad_now_rejected(self) -> None:
        bucket = MultiKeyTokenBucket(BucketSpec(1, 1.0))
        with self.assertRaises(TypeError):
            bucket.snapshot(now="0")  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def _run(self) -> list[tuple[str, bool, float]]:
        bucket = MultiKeyTokenBucket(
            BucketSpec(3, 1.5), overrides={"fast": BucketSpec(2, 10.0)}
        )
        script = [
            ("a", 1, 0.0), ("b", 2, 0.0), ("fast", 2, 0.1), ("a", 2, 0.2),
            ("a", 1, 0.9), ("fast", 1, 0.25), ("b", 1, 2.0),
        ]
        out = []
        for key, cost, now in script:
            r = bucket.try_acquire(key, cost, now=now)
            out.append((r.key, r.allowed, r.retry_after))
        return out

    def test_same_script_same_output(self) -> None:
        self.assertEqual(self._run(), self._run())


if __name__ == "__main__":
    unittest.main()
