import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_111 import (
    AcquireResult,
    BucketState,
    TokenBucketLimiter,
)


class TestConstruction(unittest.TestCase):
    def test_stores_rate_and_burst(self) -> None:
        limiter = TokenBucketLimiter(rate=2, burst=5)
        self.assertEqual(limiter.rate, 2.0)
        self.assertEqual(limiter.burst, 5.0)

    def test_rejects_invalid_rate_and_burst(self) -> None:
        bad_values = (0, -1, float("nan"), float("inf"), True, "2", None)
        for bad in bad_values:
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucketLimiter(rate=bad, burst=1)
            with self.subTest(burst=bad), self.assertRaises(ValueError):
                TokenBucketLimiter(rate=1, burst=bad)


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full_and_spends_tokens(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=3)
        first = limiter.acquire("a", now=0)
        self.assertEqual(first, AcquireResult(key="a", allowed=True, remaining=2.0, retry_after=0.0))
        limiter.acquire("a", now=0)
        third = limiter.acquire("a", now=0)
        self.assertTrue(third.allowed)
        self.assertEqual(third.remaining, 0.0)

    def test_denied_when_empty_with_retry_after(self) -> None:
        limiter = TokenBucketLimiter(rate=2, burst=1)
        self.assertTrue(limiter.acquire("a", now=0).allowed)
        denied = limiter.acquire("a", now=0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)
        self.assertEqual(denied.retry_after, 0.5)

    def test_denied_does_not_consume(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        limiter.acquire("a", now=0)
        limiter.acquire("a", now=0)
        self.assertAlmostEqual(limiter.state("a", now=0).tokens, 0.0)
        self.assertTrue(limiter.acquire("a", now=1).allowed)

    def test_refill_is_linear_and_capped_at_burst(self) -> None:
        limiter = TokenBucketLimiter(rate=2, burst=4)
        limiter.acquire("a", now=0, cost=4)
        self.assertAlmostEqual(limiter.state("a", now=1).tokens, 2.0)
        self.assertAlmostEqual(limiter.state("a", now=10).tokens, 4.0)

    def test_fractional_cost(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        result = limiter.acquire("a", now=0, cost=0.25)
        self.assertTrue(result.allowed)
        self.assertAlmostEqual(result.remaining, 0.75)

    def test_cost_equal_to_burst_allowed_and_above_rejected(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=2)
        self.assertTrue(limiter.acquire("a", now=0, cost=2).allowed)
        with self.assertRaises(ValueError):
            limiter.acquire("a", now=0, cost=2.5)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        self.assertTrue(limiter.acquire("a", now=0).allowed)
        self.assertFalse(limiter.acquire("a", now=0).allowed)
        self.assertTrue(limiter.acquire("b", now=0).allowed)

    def test_tuple_keys_supported(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        self.assertTrue(limiter.acquire(("tenant", 1), now=0).allowed)
        self.assertEqual(limiter.keys(), (("tenant", 1),))


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=2)
        self.assertEqual(limiter.wait_time("a", now=0), 0.0)

    def test_estimates_time_until_cost_available(self) -> None:
        limiter = TokenBucketLimiter(rate=4, burst=2)
        limiter.acquire("a", now=0, cost=2)
        self.assertEqual(limiter.wait_time("a", now=0), 0.25)
        self.assertEqual(limiter.wait_time("a", now=0, cost=2), 0.5)
        self.assertEqual(limiter.wait_time("a", now=0.25), 0.0)

    def test_does_not_consume(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        limiter.wait_time("a", now=0)
        self.assertTrue(limiter.acquire("a", now=0).allowed)

    def test_wait_matches_acquire_retry_after(self) -> None:
        limiter = TokenBucketLimiter(rate=3, burst=1)
        limiter.acquire("a", now=0)
        expected = limiter.wait_time("a", now=0)
        self.assertEqual(limiter.acquire("a", now=0).retry_after, expected)


class TestStateAndClock(unittest.TestCase):
    def test_state_snapshot(self) -> None:
        limiter = TokenBucketLimiter(rate=2, burst=3)
        limiter.acquire("a", now=0, cost=3)
        state = limiter.state("a", now=0.5)
        self.assertEqual(
            state,
            BucketState(key="a", tokens=1.0, burst=3.0, rate=2.0, updated_at=0.5),
        )
        with self.assertRaises(FrozenInstanceError):
            state.tokens = 9.0  # type: ignore[misc]

    def test_result_is_frozen(self) -> None:
        result = TokenBucketLimiter(rate=1, burst=1).acquire("a", now=0)
        with self.assertRaises(FrozenInstanceError):
            result.allowed = False  # type: ignore[misc]

    def test_backwards_clock_rejected(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        limiter.acquire("a", now=5)
        with self.assertRaises(ValueError):
            limiter.acquire("a", now=4)
        with self.assertRaises(ValueError):
            limiter.wait_time("a", now=4)

    def test_invalid_time_rejected(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        for bad in (-1, float("nan"), float("inf"), True, "0", None):
            with self.subTest(now=bad), self.assertRaises(ValueError):
                limiter.acquire("a", now=bad)

    def test_invalid_cost_rejected(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=5)
        for bad in (0, -1, float("nan"), True, "1"):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                limiter.acquire("a", now=0, cost=bad)

    def test_invalid_key_rejected(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        with self.assertRaises(ValueError):
            limiter.acquire(None, now=0)
        with self.assertRaises(ValueError):
            limiter.acquire(["unhashable"], now=0)

    def test_keys_sorted_deterministically(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        for key in ("b", "a", "c"):
            limiter.acquire(key, now=0)
        self.assertEqual(limiter.keys(), ("a", "b", "c"))

    def test_keys_empty_initially(self) -> None:
        self.assertEqual(TokenBucketLimiter(rate=1, burst=1).keys(), ())

    def test_keys_mixed_types_ordered_by_type_then_repr(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        limiter.acquire(2, now=0)
        limiter.acquire("z", now=0)
        limiter.acquire(1, now=0)
        self.assertEqual(limiter.keys(), (1, 2, "z"))

    def test_same_time_twice_is_allowed(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=1)
        self.assertTrue(limiter.acquire("a", now=3.0).allowed)
        self.assertFalse(limiter.acquire("a", now=3.0).allowed)

    def test_refused_call_does_not_block_next_valid_call(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=2)
        with self.assertRaises(ValueError):
            limiter.acquire("a", now=0, cost=5)
        self.assertTrue(limiter.acquire("a", now=0, cost=2).allowed)

    def test_bool_cost_rejected_even_when_one(self) -> None:
        limiter = TokenBucketLimiter(rate=1, burst=5)
        with self.assertRaises(ValueError):
            limiter.acquire("a", now=0, cost=True)


if __name__ == "__main__":
    unittest.main()
