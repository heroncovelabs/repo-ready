import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_136 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3.0), [0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_refill_is_proportional_to_elapsed_time(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=2.0)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        allowed = bucket.acquire(2.0)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_never_exceeds_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 1.0)

    def test_retry_after_is_time_to_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        bucket.acquire(0.0, cost=2.0)
        decision = bucket.acquire(0.25, cost=2.0)
        self.assertEqual(decision, Decision(0.25, False, 0.25, 1.0))

    def test_retrying_exactly_after_retry_after_is_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1 + 0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.1 / 3.0)
        retry_at = denied.timestamp + denied.retry_after_s
        self.assertTrue(bucket.acquire(retry_at).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1.0).acquire(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)
        self.assertAlmostEqual(result.rejection_rate, 0.2)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        denied = limiter.acquire(4.0)
        # Next window starts at 10; the previous count of 4 must decay to 3.
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        denied = limiter.acquire(10.0)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertAlmostEqual(denied.remaining, 0.0)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.5)
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.5, 0.5, 2.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_trace_before_limiter_history_is_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.acquire(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])


class TestValidation(unittest.TestCase):
    BAD_NUMBERS = (0, 0.0, -1.0, math.nan, math.inf, True, "1", None)

    def test_rejects_invalid_token_bucket_parameters(self) -> None:
        for bad in self.BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)

    def test_rejects_invalid_sliding_window_parameters(self) -> None:
        for bad in self.BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_rejects_invalid_costs(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                for bad in (0.0, -1.0, math.nan, 3.0):
                    with self.assertRaises(ValueError):
                        limiter.acquire(0.0, cost=bad)
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0], cost=3.0)

    def test_rejects_backwards_or_invalid_timestamps(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(1.0)
                for bad in (0.5, math.nan, math.inf, "2", None):
                    with self.assertRaises(ValueError):
                        limiter.acquire(bad)

    def test_rejects_invalid_first_timestamp(self) -> None:
        for make in (lambda: TokenBucket(1.0, 2.0), lambda: SlidingWindowCounter(2, 1.0)):
            for bad in (math.nan, math.inf, "0", None):
                limiter = make()
                with self.subTest(limiter=type(limiter).__name__, bad=bad):
                    with self.assertRaises(ValueError):
                        limiter.acquire(bad)
                    with self.assertRaises(ValueError):
                        simulate(limiter, [bad])


if __name__ == "__main__":
    unittest.main()
