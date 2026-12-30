import unittest

from repo_ready.d30b_token_bucket_221 import (
    AcquireResult,
    BucketPolicy,
    MultiKeyTokenBucket,
    refill_tokens,
)


class TestBucketPolicy(unittest.TestCase):
    def test_valid_policy(self) -> None:
        policy = BucketPolicy(capacity=5, refill_rate=2)
        self.assertEqual(policy.capacity, 5.0)
        self.assertEqual(policy.refill_rate, 2.0)
        self.assertIsInstance(policy.capacity, float)

    def test_rejects_zero_and_negative(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=0, refill_rate=1)
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=1, refill_rate=0)
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=-1, refill_rate=1)
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=1, refill_rate=-0.5)

    def test_rejects_non_finite(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketPolicy(capacity=bad, refill_rate=1)
                with self.assertRaises(ValueError):
                    BucketPolicy(capacity=1, refill_rate=bad)

    def test_rejects_non_numbers_and_bools(self) -> None:
        for bad in ("5", None, True, False, [1]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    BucketPolicy(capacity=bad, refill_rate=1)
                with self.assertRaises(TypeError):
                    BucketPolicy(capacity=1, refill_rate=bad)

    def test_is_frozen(self) -> None:
        policy = BucketPolicy(capacity=1, refill_rate=1)
        with self.assertRaises(AttributeError):
            policy.capacity = 2  # type: ignore[misc]


class TestRefillTokens(unittest.TestCase):
    def test_linear_refill(self) -> None:
        self.assertEqual(refill_tokens(1, 10, 2, 3), 7.0)

    def test_capped_at_capacity(self) -> None:
        self.assertEqual(refill_tokens(9, 10, 5, 100), 10.0)

    def test_zero_elapsed_is_identity(self) -> None:
        self.assertEqual(refill_tokens(4, 10, 1, 0), 4.0)

    def test_empty_bucket_refills(self) -> None:
        self.assertEqual(refill_tokens(0, 3, 1, 1.5), 1.5)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(-1, 10, 1, 1)
        with self.assertRaises(ValueError):
            refill_tokens(1, 0, 1, 1)
        with self.assertRaises(ValueError):
            refill_tokens(1, 10, 0, 1)
        with self.assertRaises(ValueError):
            refill_tokens(1, 10, 1, -1)
        with self.assertRaises(ValueError):
            refill_tokens(1, 10, 1, float("nan"))
        with self.assertRaises(TypeError):
            refill_tokens(True, 10, 1, 1)
        with self.assertRaises(TypeError):
            refill_tokens(1, 10, 1, "1")


class TestConstruction(unittest.TestCase):
    def test_requires_policy(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket((1, 1))  # type: ignore[arg-type]

    def test_policy_property(self) -> None:
        policy = BucketPolicy(capacity=2, refill_rate=1)
        self.assertIs(MultiKeyTokenBucket(policy).policy, policy)

    def test_no_keys_initially(self) -> None:
        self.assertEqual(MultiKeyTokenBucket(BucketPolicy(1, 1)).keys(), ())


class TestAcquire(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = MultiKeyTokenBucket(BucketPolicy(capacity=3, refill_rate=1))

    def test_fresh_key_starts_full_and_spends(self) -> None:
        result = self.bucket.acquire("a", now=0)
        self.assertEqual(result, AcquireResult(allowed=True, remaining=2.0, retry_after=0.0))

    def test_burst_then_denied(self) -> None:
        results = [self.bucket.acquire("a", now=0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        denied = results[-1]
        self.assertEqual(denied.remaining, 0.0)
        self.assertAlmostEqual(denied.retry_after, 1.0)

    def test_denied_does_not_spend(self) -> None:
        for _ in range(3):
            self.bucket.acquire("a", now=0)
        self.assertFalse(self.bucket.acquire("a", now=0).allowed)
        self.assertFalse(self.bucket.acquire("a", now=0.5).allowed)
        self.assertTrue(self.bucket.acquire("a", now=1).allowed)

    def test_refill_over_time(self) -> None:
        for _ in range(3):
            self.bucket.acquire("a", now=0)
        result = self.bucket.acquire("a", now=2.5)
        self.assertTrue(result.allowed)
        self.assertAlmostEqual(result.remaining, 1.5)

    def test_refill_never_exceeds_burst_ceiling(self) -> None:
        self.bucket.acquire("a", now=0)
        result = self.bucket.acquire("a", now=1000)
        self.assertAlmostEqual(result.remaining, 2.0)

    def test_keys_are_independent(self) -> None:
        for _ in range(3):
            self.bucket.acquire("a", now=0)
        self.assertFalse(self.bucket.acquire("a", now=0).allowed)
        self.assertTrue(self.bucket.acquire("b", now=0).allowed)
        self.assertEqual(self.bucket.keys(), ("a", "b"))

    def test_custom_cost(self) -> None:
        result = self.bucket.acquire("a", now=0, cost=2.5)
        self.assertTrue(result.allowed)
        self.assertAlmostEqual(result.remaining, 0.5)
        denied = self.bucket.acquire("a", now=0, cost=1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after, 0.5)

    def test_cost_equal_to_capacity_allowed(self) -> None:
        result = self.bucket.acquire("a", now=0, cost=3)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 0.0)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.acquire("a", now=0, cost=3.1)

    def test_invalid_cost(self) -> None:
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.bucket.acquire("a", now=0, cost=bad)
        with self.assertRaises(TypeError):
            self.bucket.acquire("a", now=0, cost="1")
        with self.assertRaises(TypeError):
            self.bucket.acquire("a", now=0, cost=True)

    def test_float_drift_does_not_deny_exact_refill(self) -> None:
        bucket = MultiKeyTokenBucket(BucketPolicy(capacity=1, refill_rate=0.1))
        self.assertTrue(bucket.acquire("a", now=0).allowed)
        self.assertTrue(bucket.acquire("a", now=10).allowed)


class TestWaitTime(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = MultiKeyTokenBucket(BucketPolicy(capacity=2, refill_rate=4))

    def test_unknown_key_has_no_wait(self) -> None:
        self.assertEqual(self.bucket.wait_time("new", now=0), 0.0)
        self.assertEqual(self.bucket.keys(), ())

    def test_wait_after_exhaustion(self) -> None:
        self.bucket.acquire("a", now=0, cost=2)
        self.assertAlmostEqual(self.bucket.wait_time("a", now=0), 0.25)
        self.assertAlmostEqual(self.bucket.wait_time("a", now=0, cost=2), 0.5)

    def test_wait_is_zero_when_available(self) -> None:
        self.bucket.acquire("a", now=0, cost=2)
        self.assertEqual(self.bucket.wait_time("a", now=0.25), 0.0)

    def test_wait_does_not_mutate(self) -> None:
        self.bucket.acquire("a", now=0, cost=2)
        self.bucket.wait_time("a", now=0.1)
        self.assertAlmostEqual(self.bucket.available("a", now=0.1), 0.4)
        self.assertAlmostEqual(self.bucket.available("a", now=0.25), 1.0)

    def test_wait_matches_acquire_retry_after(self) -> None:
        self.bucket.acquire("a", now=0, cost=2)
        expected = self.bucket.wait_time("a", now=0.1)
        denied = self.bucket.acquire("a", now=0.1)
        self.assertAlmostEqual(denied.retry_after, expected)

    def test_wait_rejects_cost_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.wait_time("a", now=0, cost=5)


class TestAvailable(unittest.TestCase):
    def test_available_unknown_key_is_full(self) -> None:
        bucket = MultiKeyTokenBucket(BucketPolicy(capacity=7, refill_rate=1))
        self.assertEqual(bucket.available("x", now=0), 7.0)

    def test_available_caps_at_capacity(self) -> None:
        bucket = MultiKeyTokenBucket(BucketPolicy(capacity=2, refill_rate=1))
        bucket.acquire("x", now=0)
        self.assertEqual(bucket.available("x", now=100), 2.0)


class TestKeyValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = MultiKeyTokenBucket(BucketPolicy(capacity=1, refill_rate=1))

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.acquire("", now=0)
        with self.assertRaises(ValueError):
            self.bucket.wait_time("", now=0)
        with self.assertRaises(ValueError):
            self.bucket.available("", now=0)

    def test_non_string_key_rejected(self) -> None:
        for bad in (None, 1, b"a", ("a",)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    self.bucket.acquire(bad, now=0)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    self.bucket.wait_time(bad, now=0)  # type: ignore[arg-type]


class TestTimeValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = MultiKeyTokenBucket(BucketPolicy(capacity=1, refill_rate=1))

    def test_non_finite_or_non_numeric_now_rejected(self) -> None:
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.bucket.acquire("a", now=bad)
        for bad in ("0", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    self.bucket.acquire("a", now=bad)  # type: ignore[arg-type]

    def test_time_moving_backwards_rejected(self) -> None:
        self.bucket.acquire("a", now=5)
        with self.assertRaises(ValueError):
            self.bucket.acquire("a", now=4)
        with self.assertRaises(ValueError):
            self.bucket.wait_time("a", now=4)
        with self.assertRaises(ValueError):
            self.bucket.available("a", now=4)

    def test_time_moving_backwards_is_per_key(self) -> None:
        self.bucket.acquire("a", now=5)
        self.assertTrue(self.bucket.acquire("b", now=1).allowed)

    def test_same_timestamp_allowed(self) -> None:
        self.assertTrue(self.bucket.acquire("a", now=5).allowed)
        self.assertFalse(self.bucket.acquire("a", now=5).allowed)


class TestDeterminism(unittest.TestCase):
    def test_keys_sorted(self) -> None:
        bucket = MultiKeyTokenBucket(BucketPolicy(capacity=1, refill_rate=1))
        for key in ("zeta", "alpha", "mid"):
            bucket.acquire(key, now=0)
        self.assertEqual(bucket.keys(), ("alpha", "mid", "zeta"))

    def test_same_sequence_same_results(self) -> None:
        script = [("a", 0, 1), ("a", 0.5, 1), ("b", 0.5, 2), ("a", 2, 2), ("b", 3, 1)]

        def run() -> list[AcquireResult]:
            bucket = MultiKeyTokenBucket(BucketPolicy(capacity=2, refill_rate=0.5))
            return [bucket.acquire(k, now=t, cost=c) for k, t, c in script]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
