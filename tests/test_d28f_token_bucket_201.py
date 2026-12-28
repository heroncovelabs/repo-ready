import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_201 import (
    AcquireResult,
    BucketConfig,
    TokenBucketLimiter,
)


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_stored_as_floats(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=2)
        self.assertEqual(config.capacity, 5.0)
        self.assertEqual(config.refill_rate, 2.0)
        self.assertIsInstance(config.capacity, float)

    def test_rejects_non_positive(self) -> None:
        for capacity, rate in ((0, 1), (-1, 1), (1, 0), (1, -0.5)):
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, refill_rate=rate)

    def test_rejects_non_numbers_and_non_finite(self) -> None:
        for bad in (True, "5", None, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=bad, refill_rate=1)
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=bad)

    def test_is_frozen(self) -> None:
        config = BucketConfig(capacity=1, refill_rate=1)
        with self.assertRaises(FrozenInstanceError):
            config.capacity = 2  # type: ignore[misc]


class TestTokenBucketLimiterInit(unittest.TestCase):
    def test_requires_bucket_config(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(config=(5, 1))  # type: ignore[arg-type]


class TestTryAcquire(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1))

    def test_burst_up_to_capacity_then_denied(self) -> None:
        results = [self.limiter.try_acquire("api", now=0.0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results], [2.0, 1.0, 0.0, 0.0])

    def test_denied_result_has_exact_wait(self) -> None:
        for _ in range(3):
            self.limiter.try_acquire("api", now=0.0)
        result = self.limiter.try_acquire("api", now=0.0)
        self.assertEqual(
            result,
            AcquireResult(key="api", allowed=False, remaining=0.0, wait_seconds=1.0),
        )

    def test_refill_math(self) -> None:
        for _ in range(3):
            self.limiter.try_acquire("api", now=0.0)
        # 0.5s at 1 token/s gives 0.5 tokens: not enough for a cost of 1.
        denied = self.limiter.try_acquire("api", now=0.5)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.5)
        self.assertEqual(denied.wait_seconds, 0.5)
        # At t=1.0 a full token has refilled.
        allowed = self.limiter.try_acquire("api", now=1.0)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.wait_seconds, 0.0)
        self.assertEqual(allowed.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        self.limiter.try_acquire("api", now=0.0)
        self.assertEqual(self.limiter.available("api", now=1000.0), 3.0)

    def test_fractional_cost(self) -> None:
        result = self.limiter.try_acquire("api", now=0.0, cost=2.5)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 0.5)
        denied = self.limiter.try_acquire("api", now=0.0, cost=1.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.wait_seconds, 0.5)

    def test_cost_equal_to_capacity_allowed_once(self) -> None:
        result = self.limiter.try_acquire("big", now=0.0, cost=3)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 0.0)

    def test_keys_are_independent(self) -> None:
        for _ in range(3):
            self.limiter.try_acquire("a", now=0.0)
        self.assertFalse(self.limiter.try_acquire("a", now=0.0).allowed)
        other = self.limiter.try_acquire("b", now=0.0)
        self.assertTrue(other.allowed)
        self.assertEqual(other.remaining, 2.0)

    def test_result_carries_key(self) -> None:
        self.assertEqual(self.limiter.try_acquire("svc-1", now=0.0).key, "svc-1")

    def test_invalid_key_raises(self) -> None:
        for key in ("", "   ", None, 7):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire(key, now=0.0)  # type: ignore[arg-type]

    def test_invalid_cost_raises(self) -> None:
        for cost in (0, -1, 3.5, True, "1", float("nan")):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire("api", now=0.0, cost=cost)  # type: ignore[arg-type]

    def test_invalid_now_raises(self) -> None:
        for now in (None, "0", True, float("inf")):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire("api", now=now)  # type: ignore[arg-type]

    def test_clock_moving_backwards_raises(self) -> None:
        self.limiter.try_acquire("api", now=10.0)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("api", now=9.0)

    def test_same_timestamp_allowed(self) -> None:
        self.limiter.try_acquire("api", now=5.0)
        self.assertTrue(self.limiter.try_acquire("api", now=5.0).allowed)


class TestWaitTime(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=4, refill_rate=2))

    def test_zero_when_available(self) -> None:
        self.assertEqual(self.limiter.wait_time("k", now=0.0), 0.0)
        self.assertEqual(self.limiter.wait_time("k", now=0.0, cost=4), 0.0)

    def test_estimates_time_for_missing_tokens(self) -> None:
        for _ in range(4):
            self.limiter.try_acquire("k", now=0.0)
        self.assertEqual(self.limiter.wait_time("k", now=0.0), 0.5)
        self.assertEqual(self.limiter.wait_time("k", now=0.0, cost=3), 1.5)

    def test_wait_shrinks_with_refill(self) -> None:
        for _ in range(4):
            self.limiter.try_acquire("k", now=0.0)
        self.assertEqual(self.limiter.wait_time("k", now=0.25), 0.25)
        self.assertEqual(self.limiter.wait_time("k", now=0.5), 0.0)

    def test_wait_does_not_consume(self) -> None:
        self.limiter.wait_time("k", now=0.0, cost=2)
        self.assertEqual(self.limiter.available("k", now=0.0), 4.0)

    def test_wait_matches_acquire_outcome(self) -> None:
        for _ in range(4):
            self.limiter.try_acquire("k", now=0.0)
        wait = self.limiter.wait_time("k", now=0.0)
        self.assertFalse(self.limiter.try_acquire("k", now=wait - 0.01).allowed)
        self.assertTrue(self.limiter.try_acquire("k", now=wait).allowed)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.limiter.wait_time("", now=0.0)
        with self.assertRaises(ValueError):
            self.limiter.wait_time("k", now=0.0, cost=0)
        with self.assertRaises(ValueError):
            self.limiter.wait_time("k", now=0.0, cost=5)
        with self.assertRaises(ValueError):
            self.limiter.wait_time("k", now=None)  # type: ignore[arg-type]


class TestAvailableAndSnapshot(unittest.TestCase):
    def test_available_new_key_is_full(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
        self.assertEqual(limiter.available("new", now=100.0), 2.0)

    def test_available_rejects_invalid(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
        with self.assertRaises(ValueError):
            limiter.available("  ", now=0.0)
        with self.assertRaises(ValueError):
            limiter.available("k", now="0")  # type: ignore[arg-type]

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=5, refill_rate=1))
        limiter.try_acquire("zeta", now=0.0, cost=2)
        limiter.try_acquire("alpha", now=0.0)
        self.assertEqual(list(limiter.snapshot().items()), [("alpha", 4.0), ("zeta", 3.0)])

    def test_snapshot_empty(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=1))
        self.assertEqual(dict(limiter.snapshot()), {})


class TestAwkwardCases(unittest.TestCase):
    def test_refused_request_does_not_consume_tokens(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1))
        limiter.try_acquire("k", now=0.0, cost=2)
        denied = limiter.try_acquire("k", now=0.0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 1.0)
        self.assertEqual(limiter.available("k", now=0.0), 1.0)

    def test_request_right_after_refusal_uses_refilled_tokens(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=2))
        self.assertTrue(limiter.try_acquire("k", now=0.0).allowed)
        self.assertFalse(limiter.try_acquire("k", now=0.25).allowed)
        result = limiter.try_acquire("k", now=0.5)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 0.0)

    def test_fractional_rate_wait_time(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=0.5))
        limiter.try_acquire("k", now=0.0, cost=2)
        self.assertEqual(limiter.wait_time("k", now=0.0), 2.0)
        self.assertEqual(limiter.wait_time("k", now=0.0, cost=1.5), 3.0)

    def test_invalid_request_does_not_create_bucket(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
        with self.assertRaises(ValueError):
            limiter.try_acquire("ghost", now=0.0, cost=-1)
        self.assertEqual(dict(limiter.snapshot()), {})

    def test_rejected_backwards_clock_leaves_state_intact(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
        limiter.try_acquire("k", now=10.0)
        with self.assertRaises(ValueError):
            limiter.try_acquire("k", now=5.0)
        self.assertEqual(limiter.available("k", now=10.0), 1.0)


class TestDeterminism(unittest.TestCase):
    def test_same_script_same_results(self) -> None:
        script = [("a", 0.0), ("b", 0.0), ("a", 0.1), ("a", 0.2), ("b", 3.0), ("a", 3.0)]

        def run() -> list[AcquireResult]:
            limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
            return [limiter.try_acquire(key, now=t) for key, t in script]

        self.assertEqual(run(), run())

    def test_exact_sequence(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
        out = [
            limiter.try_acquire("a", now=0.0).allowed,
            limiter.try_acquire("a", now=0.0).allowed,
            limiter.try_acquire("a", now=0.0).allowed,
            limiter.try_acquire("a", now=1.0).allowed,
            limiter.try_acquire("a", now=1.0).allowed,
        ]
        self.assertEqual(out, [True, True, False, True, False])


if __name__ == "__main__":
    unittest.main()
