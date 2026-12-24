import unittest

from repo_ready.rate_limit_sim_m23_b06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_burst_absorbed_then_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)

    def test_initial_tokens_limit_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0, initial_tokens=2.0)
        self.assertEqual(bucket.tokens, 2.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)

    def test_idle_time_does_not_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3.0)
        bucket.try_acquire(0.0, cost=3.0)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_cost_greater_than_one_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4.0)
        self.assertTrue(bucket.try_acquire(0.0, cost=3.0).allowed)
        decision = bucket.try_acquire(0.0, cost=2.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.0)


class TestTokenBucketRefill(unittest.TestCase):
    def test_partial_refill_denied_with_exact_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=5.0, initial_tokens=0.0)
        decision = bucket.try_acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)

    def test_refill_precision_across_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10.0, initial_tokens=0.0)
        self.assertFalse(bucket.try_acquire(0.1).allowed)  # 0.4 tokens
        self.assertFalse(bucket.try_acquire(0.2).allowed)  # 0.8 tokens
        decision = bucket.try_acquire(0.25)  # 1.0 tokens
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_measured_from_start_s(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=0.0, start_s=10.0)
        self.assertFalse(bucket.try_acquire(10.5).allowed)
        self.assertTrue(bucket.try_acquire(11.0).allowed)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 1.0, start_s=float("nan"))
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 1.0, start_s=5.0).try_acquire(4.0)

    def test_refill_after_drain_restores_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        bucket.try_acquire(0.0, cost=2.0)
        self.assertTrue(bucket.try_acquire(0.5).allowed)
        self.assertFalse(bucket.try_acquire(0.5).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_is_zero_when_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_retry_after_matches_wait_for_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)
        self.assertTrue(bucket.try_acquire(decision.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_denied(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        decisions = [counter.try_acquire(t) for t in (0.0, 0.1, 0.2, 0.3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[0].remaining, 2.0)
        self.assertEqual(decisions[2].remaining, 0.0)

    def test_retry_after_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for t in (0.0, 0.1, 0.2):
            counter.try_acquire(t)
        decision = counter.try_acquire(0.5)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.5)
        self.assertEqual(decision.remaining, 0.0)

    def test_slot_frees_exactly_at_window_end(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for t in (0.0, 0.1, 0.2):
            counter.try_acquire(t)
        self.assertFalse(counter.try_acquire(0.999).allowed)
        self.assertTrue(counter.try_acquire(1.0).allowed)

    def test_window_slides_across_trace(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=2.0)
        allowed = [counter.try_acquire(t).allowed for t in (0.0, 1.0, 1.5, 2.0, 3.5)]
        self.assertEqual(allowed, [True, True, False, True, True])


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_with_bucket(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual(len(result.decisions), 6)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, True, False],
        )
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 6)

    def test_bursty_trace_with_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate_trace(counter, [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(result.stats.rejected, 1)
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 1.0)
        self.assertTrue(result.decisions[3].allowed)

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_non_monotonic_trace_rejected_without_mutation(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.tokens, 2.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_trace_continues_from_limiter_clock(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            simulate_trace(counter, [4.0])
        result = simulate_trace(counter, [6.0])
        self.assertTrue(result.decisions[0].allowed)

    def test_invalid_timestamp_in_trace_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        for bad in (float("nan"), float("inf"), "1.0", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate_trace(counter, [0.0, bad])


class TestMonotonicTimestamps(unittest.TestCase):
    def test_bucket_rejects_backwards_time(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        bucket.try_acquire(2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(1.0)

    def test_window_rejects_backwards_time(self) -> None:
        counter = SlidingWindowCounter(1, 1.0)
        counter.try_acquire(2.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(1.0)

    def test_equal_timestamps_allowed(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        bucket.try_acquire(2.0)
        self.assertFalse(bucket.try_acquire(2.0).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_bucket_rejects_non_finite_parameters(self) -> None:
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=value, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=value)

    def test_bucket_rejects_bad_initial_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2.0, initial_tokens=-0.5)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2.0, initial_tokens=2.5)

    def test_bucket_rejects_non_numeric_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1", capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=None, capacity=1.0)

    def test_bucket_rejects_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        for cost in (0.0, -1.0, float("nan")):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.try_acquire(0.0, cost=cost)

    def test_bucket_rejects_cost_above_capacity(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=2.5)
        self.assertEqual(bucket.tokens, 2.0)

    def test_bucket_rejects_non_numeric_timestamp(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire("0.0")
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("nan"))

    def test_window_rejects_invalid_limit(self) -> None:
        for limit in (0, -1, 1.5, True, "3", None):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_window_rejects_invalid_window(self) -> None:
        for window in (0, -1.0, float("inf"), float("nan"), "1"):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=window)

    def test_window_rejects_non_numeric_timestamp(self) -> None:
        counter = SlidingWindowCounter(1, 1.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(float("inf"))
        with self.assertRaises(ValueError):
            counter.try_acquire(None)


if __name__ == "__main__":
    unittest.main()
