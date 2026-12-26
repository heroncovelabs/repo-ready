import math
import unittest

from repo_ready.rate_limit_sim_d26o7b_048 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_over_fractional_intervals(self) -> None:
        bucket = TokenBucket(capacity=10, refill_rate_per_s=0.1, initial_tokens=0)
        self.assertFalse(bucket.request(0.0).allowed)
        for step in range(1, 10):
            decision = bucket.request(step * 1.0)
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining, step * 0.1, places=12)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=12)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after_is_exact_wait_for_missing_tokens(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (2 - 0.4) / 4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        decision = TokenBucket(capacity=1, refill_rate_per_s=1).request(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (1, math.nan), (True, 1)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity, rate)
        with self.assertRaises(ValueError):
            TokenBucket(2, 1, initial_tokens=3)
        bucket = TokenBucket(2, 1)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=cost)

    def test_backwards_timestamp_raises(self) -> None:
        bucket = TokenBucket(2, 1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(math.inf)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_retry_after_in_next_window_when_current_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(2.0)
        denied = limiter.request(2.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; previous weight must fall to 3/4, i.e. 2.5s in.
        self.assertAlmostEqual(denied.retry_after_s, 10.5)
        self.assertFalse(limiter.request(12.0).allowed)
        self.assertTrue(limiter.request(2.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_window_as_previous_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(5.0)
        # Halfway into the next window the previous count weighs 2 of 4.
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertTrue(limiter.request(15.0).allowed)
        denied = limiter.request(15.0)
        # Estimate = 4 * (1 - offset/10) + 2; one more needs weight 1/4 (offset 7.5).
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.request(17.0).allowed)
        self.assertTrue(limiter.request(15.0 + denied.retry_after_s).allowed)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1)
        for _ in range(10):
            limiter.request(0.5)
        decision = limiter.request(1.25)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 10 - 7.5 - 1)

    def test_skipped_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(2.0).remaining, 1.0)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1), (math.nan, 1), (1, math.inf), ("5", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1).request(0.0, cost=5)

    def test_backwards_timestamp_raises(self) -> None:
        limiter = SlidingWindowCounter(2, 1)
        limiter.request(3.0)
        with self.assertRaises(ValueError):
            limiter.request(2.5)


class TestSimulate(unittest.TestCase):
    def test_accepts_cost_pairs_and_reports_max_retry(self) -> None:
        result = simulate(TokenBucket(4, 2), [(0.0, 3), (0.0, 2), (1.0, 3)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)
        self.assertEqual(result.decisions[1].cost, 2.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_before_consuming_quota(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.request(0.0).remaining, 1.0)

    def test_malformed_trace_entries_raise(self) -> None:
        for trace in ([(0.0,)], [(0.0, 0)], [math.nan], ["1.0"]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1, 1), trace)

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 0.9, 1.5, 1.5, 1.5, 3.0]
        first = simulate(SlidingWindowCounter(3, 1), trace)
        second = simulate(SlidingWindowCounter(3, 1), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
