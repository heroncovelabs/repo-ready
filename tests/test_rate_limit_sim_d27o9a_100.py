import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_100 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=10, refill_rate_per_s=0.1)
        for _ in range(10):
            self.assertTrue(bucket.check(0.0).allowed)
        self.assertFalse(bucket.check(9.99).allowed)
        decision = bucket.check(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2)
        bucket.check(0.0)
        self.assertEqual(bucket.check(100.0).remaining, 2.0)

    def test_retry_after_and_request_at_retry_time_allowed(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.check(0.0)
        bucket.check(0.0)
        denied = bucket.check(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.check(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_for_weighted_cost(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate_per_s=0.5)
        bucket.check(0.0, cost=4)
        denied = bucket.check(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 4.0)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1, 1).check(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.check(5.0)
        # 25% into the next window, 75% of the previous 4 requests still count.
        decision = limiter.check(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.check(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.check(5.0)
        denied = limiter.check(11.0)
        # Need 4 * (1 - e/10) + 1 <= 4, i.e. e >= 2.5 into the window at 10.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.check(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.check(4.0)
        limiter.check(4.0)
        denied = limiter.check(6.0)
        # Wait 4s to reach the next window, then 2 * (1 - e/10) + 1 <= 2 needs e >= 5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.check(14.9).allowed)
        self.assertTrue(limiter.check(15.0).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        self.assertTrue(limiter.check(0.0).allowed)
        self.assertTrue(limiter.check(2.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats_for_bursty_trace(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 5.0]
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, False, True],
        )
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 4)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.tokens, 2.0)
        self.assertTrue(simulate(bucket, [0.0, 0.0]).decisions[1].allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_limiter_parameters(self) -> None:
        for bad in (0, -1, math.nan, math.inf, True, "5", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=bad, refill_rate_per_s=1)
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=1, refill_rate_per_s=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_backwards_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.check(5.0)
                with self.assertRaises(ValueError):
                    limiter.check(4.0)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1, 1), [bad])

    def test_invalid_cost_rejected(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        counter = SlidingWindowCounter(limit=2, window_s=1)
        for bad in (0, -1, 3):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bucket.check(0.0, cost=bad)
                with self.assertRaises(ValueError):
                    counter.check(0.0, cost=bad)


if __name__ == "__main__":
    unittest.main()
