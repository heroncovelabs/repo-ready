import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_121 import (
    AcquireResult,
    BucketConfig,
    BucketState,
    TokenBucketLimiter,
)


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_is_stored_as_float(self) -> None:
        config = BucketConfig(capacity=5, rate=2)
        self.assertEqual(config.capacity, 5.0)
        self.assertEqual(config.rate, 2.0)

    def test_rejects_non_positive_values(self) -> None:
        for capacity, rate in ((0, 1), (-1, 1), (1, 0), (1, -0.5)):
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, rate=rate)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        for capacity in (True, "5", None, float("nan"), float("inf")):
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, rate=1)
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, rate=False)

    def test_is_frozen(self) -> None:
        config = BucketConfig(capacity=1, rate=1)
        with self.assertRaises(FrozenInstanceError):
            config.rate = 3  # type: ignore[misc]


class TestTryAcquire(unittest.TestCase):
    def test_burst_up_to_capacity_then_denied(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=3, rate=1))
        results = [limiter.try_acquire("a", now=0.0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual(results[2].remaining, 0.0)
        self.assertEqual(results[3].wait_seconds, 1.0)
        self.assertEqual(results[3].remaining, 0.0)

    def test_refill_math(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=10, rate=2))
        for _ in range(10):
            limiter.try_acquire("a", now=0.0)
        # 1.5s at 2 tokens/s refills 3 tokens.
        result = limiter.try_acquire("a", now=1.5)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 2.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=4, rate=10))
        limiter.try_acquire("a", now=0.0)
        state = limiter.snapshot("a", now=100.0)
        self.assertEqual(state.tokens, 4.0)

    def test_wait_seconds_for_fractional_deficit(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=4))
        limiter.try_acquire("a", now=0.0)
        result = limiter.try_acquire("a", now=0.1)
        self.assertFalse(result.allowed)
        self.assertAlmostEqual(result.wait_seconds, 0.15)
        self.assertAlmostEqual(result.remaining, 0.4)

    def test_custom_cost(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=5, rate=1))
        result = limiter.try_acquire("a", now=0.0, cost=3)
        self.assertEqual(result, AcquireResult("a", True, 2.0, 0.0))
        denied = limiter.try_acquire("a", now=0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.wait_seconds, 1.0)

    def test_cost_equal_to_capacity_allowed(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, rate=1))
        self.assertTrue(limiter.try_acquire("a", now=0.0, cost=2).allowed)

    def test_cost_above_capacity_raises(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, rate=1))
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", now=0.0, cost=2.5)

    def test_invalid_cost_raises(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, rate=1))
        for cost in (0, -1, True, "1", None):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    limiter.try_acquire("a", now=0.0, cost=cost)


class TestMultiKeyIsolation(unittest.TestCase):
    def test_keys_have_independent_buckets(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=1))
        self.assertTrue(limiter.try_acquire("alice", now=0.0).allowed)
        self.assertFalse(limiter.try_acquire("alice", now=0.0).allowed)
        self.assertTrue(limiter.try_acquire("bob", now=0.0).allowed)
        self.assertEqual(limiter.keys(), ["alice", "bob"])

    def test_per_key_config_overrides_default(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=1))
        limiter.configure("vip", BucketConfig(capacity=3, rate=1))
        self.assertEqual(limiter.snapshot("vip", now=0.0).capacity, 3.0)
        self.assertEqual(limiter.snapshot("guest", now=0.0).capacity, 1.0)

    def test_configure_after_use_raises(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=1))
        limiter.try_acquire("a", now=0.0)
        with self.assertRaises(ValueError):
            limiter.configure("a", BucketConfig(capacity=5, rate=5))

    def test_configure_validates_inputs(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=1))
        with self.assertRaises(ValueError):
            limiter.configure("", BucketConfig(capacity=1, rate=1))
        with self.assertRaises(ValueError):
            limiter.configure("a", {"capacity": 1})  # type: ignore[arg-type]

    def test_default_must_be_config(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_tokens_available(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, rate=1))
        self.assertEqual(limiter.wait_time("a", now=0.0), 0.0)

    def test_wait_for_empty_bucket(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, rate=2))
        limiter.try_acquire("a", now=0.0, cost=2)
        self.assertEqual(limiter.wait_time("a", now=0.0), 0.5)
        self.assertEqual(limiter.wait_time("a", now=0.0, cost=2), 1.0)
        self.assertEqual(limiter.wait_time("a", now=0.5), 0.0)

    def test_wait_time_does_not_consume(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=1))
        limiter.wait_time("a", now=0.0)
        self.assertTrue(limiter.try_acquire("a", now=0.0).allowed)

    def test_wait_time_rejects_cost_above_capacity(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=1))
        with self.assertRaises(ValueError):
            limiter.wait_time("a", now=0.0, cost=2)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_fields(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=4, rate=2))
        limiter.try_acquire("a", now=1.0, cost=3)
        state = limiter.snapshot("a", now=2.0)
        self.assertEqual(
            state,
            BucketState(
                key="a", tokens=3.0, capacity=4.0, rate=2.0, updated_at=2.0
            ),
        )

    def test_snapshot_of_unknown_key_is_full(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=4, rate=2))
        state = limiter.snapshot("new", now=0.0)
        self.assertEqual(state.tokens, 4.0)
        self.assertEqual(limiter.keys(), ["new"])


class TestTimeAndInputValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=2, rate=1))

    def test_time_moving_backwards_raises(self) -> None:
        self.limiter.try_acquire("a", now=10.0)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", now=9.0)
        with self.assertRaises(ValueError):
            self.limiter.snapshot("a", now=9.5)

    def test_same_timestamp_is_allowed(self) -> None:
        self.limiter.try_acquire("a", now=5.0)
        self.assertTrue(self.limiter.try_acquire("a", now=5.0).allowed)

    def test_invalid_now_raises(self) -> None:
        for now in (True, None, float("nan"), float("inf"), "0"):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire("a", now=now)  # type: ignore[arg-type]

    def test_invalid_keys_raise(self) -> None:
        for key in ("", "   ", None, 7):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire(key, now=0.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    self.limiter.snapshot(key, now=0.0)  # type: ignore[arg-type]

    def test_keys_empty_initially(self) -> None:
        self.assertEqual(self.limiter.keys(), [])

    def test_acquire_succeeds_right_after_refused_call_once_refilled(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=2))
        self.assertTrue(limiter.try_acquire("a", now=0.0).allowed)
        refused = limiter.try_acquire("a", now=0.25)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.wait_seconds, 0.25)
        self.assertTrue(limiter.try_acquire("a", now=0.5).allowed)

    def test_bool_cost_is_rejected(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, rate=1))
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", now=0.0, cost=True)

    def test_keys_sorted_deterministically(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, rate=1))
        for key in ("zeta", "alpha", "mid"):
            limiter.try_acquire(key, now=0.0)
        self.assertEqual(limiter.keys(), ["alpha", "mid", "zeta"])


if __name__ == "__main__":
    unittest.main()
