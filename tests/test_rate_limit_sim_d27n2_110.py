import unittest

from repo_ready.rate_limit_sim_d27n2_110 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TokenBucketBurstTests(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.try_acquire(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)
        self.assertEqual(decisions[4].remaining, 0.0)

    def test_burst_absorption_is_per_bucket_not_per_second(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3, start_s=10.0)
        self.assertTrue(all(bucket.try_acquire(10.0).allowed for _ in range(3)))
        self.assertFalse(bucket.try_acquire(10.0).allowed)

    def test_tokens_capped_at_capacity_after_long_idle(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class RefillPrecisionTests(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10, start_s=0.0)
        for _ in range(10):
            bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        # Ten refills of 0.1 tokens each, at timestamps k * 0.1.
        admitted = [bucket.try_acquire(k * 0.1) for k in range(1, 11)]
        self.assertTrue(admitted[-1].allowed)
        self.assertEqual(sum(d.allowed for d in admitted), 1)

    def test_rate_0_3_refill_counts_whole_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=10)
        for _ in range(10):
            self.assertTrue(bucket.try_acquire(0.0).allowed)
        # 0.3 tokens/s over 10 s is exactly 3 tokens.
        admitted = [bucket.try_acquire(10.0).allowed for _ in range(4)]
        self.assertEqual(admitted, [True, True, True, False])

    def test_rate_1_1_refill_counts_whole_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=20)
        for _ in range(20):
            self.assertTrue(bucket.try_acquire(0.0).allowed)
        # 1.1 tokens/s over 10 s is exactly 11 tokens.
        admitted = [bucket.try_acquire(10.0).allowed for _ in range(12)]
        self.assertEqual(sum(admitted), 11)

    def test_large_timestamps_keep_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, start_s=1e9)
        self.assertTrue(bucket.try_acquire(1e9).allowed)
        # 10 seconds at 0.1 tokens/s is exactly one token, even at 1e9 seconds.
        self.assertTrue(bucket.try_acquire(1e9 + 10.0).allowed)


class RetryAfterTests(unittest.TestCase):
    def assert_retry_admits(self, bucket: TokenBucket, now: float) -> None:
        denied = bucket.try_acquire(now)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(bucket.try_acquire(now + denied.retry_after_s).allowed)

    def test_denied_request_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.0)

    def test_retry_after_admits_exactly_at_rate_0_3(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        bucket.try_acquire(0.0)
        self.assert_retry_admits(bucket, 0.0)

    def test_retry_after_admits_exactly_at_rate_1_1(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=1)
        bucket.try_acquire(0.0)
        self.assert_retry_admits(bucket, 0.0)

    def test_retry_after_admits_at_large_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1, start_s=1.7e9)
        bucket.try_acquire(1.7e9)
        self.assert_retry_admits(bucket, 1.7e9 + 0.1)

    def test_retry_after_admits_with_fractional_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=0.7, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.4)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(0.4 + denied.retry_after_s).allowed)

    def test_retry_after_admits_when_delay_is_below_timestamp_ulp(self) -> None:
        bucket = TokenBucket(rate_per_s=3.3, capacity=1, start_s=1e9 + 0.1)
        bucket.try_acquire(1e9 + 0.1)
        denied = bucket.try_acquire(1e9 + 0.1)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(bucket.try_acquire(1e9 + 0.1 + denied.retry_after_s).allowed)

    def test_retry_after_reflects_partial_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)

    def test_cost_greater_than_one_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4)
        self.assertTrue(bucket.try_acquire(0.0, cost=4).allowed)
        decision = bucket.try_acquire(0.5, cost=3)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 2.5)
        self.assertTrue(bucket.try_acquire(0.5 + decision.retry_after_s, cost=3).allowed)


class SlidingWindowTests(unittest.TestCase):
    def test_admits_up_to_limit_within_one_window(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [counter.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_previous_window_weighted_by_overlap(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(counter.try_acquire(5.0).allowed)
        # At t=15 the previous window overlaps by 50%: estimate 5 + 0 -> 5 admits.
        for _ in range(5):
            self.assertTrue(counter.try_acquire(15.0).allowed)
        self.assertFalse(counter.try_acquire(15.0).allowed)

    def test_retry_after_admits_exactly(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        denied = counter.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.try_acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_follows_previous_window_decay(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            counter.try_acquire(5.0)
        for _ in range(5):
            self.assertTrue(counter.try_acquire(15.0).allowed)
        denied = counter.try_acquire(15.0)
        # prev 10 * (1 - offset/10) + cur 5 + 1 <= 10 first holds at offset 6 (t=16).
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(counter.try_acquire(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_at_rate_0_3_window_large_timestamp(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=0.3, start_s=1.7e9)
        counter.try_acquire(1.7e9)
        denied = counter.try_acquire(1.7e9 + 0.01)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_acquire(1.7e9 + 0.01 + denied.retry_after_s).allowed)


class SimulationTests(unittest.TestCase):
    def test_burst_trace_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True, False])
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.4)
        self.assertGreater(result.stats.max_retry_after_s, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_simulate_with_costs_and_sliding_window(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        result = simulate(counter, [(0.0, 2), (0.0, 2), (0.0, 1)])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])

    def test_non_monotone_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [1.0, 0.5])

    def test_limiter_rejects_time_going_backwards(self) -> None:
        bucket = TokenBucket(1.0, 1)
        bucket.try_acquire(2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(1.0)


class InvalidParameterTests(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_rejects_non_finite_parameters(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=value, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=value)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=value)

    def test_rejects_bool_and_non_numeric_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity="2")

    def test_sliding_window_rejects_invalid_limit_and_window(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=0.0)

    def test_rejects_negative_or_non_finite_timestamps(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            bucket.try_acquire(-0.5)
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("nan"))
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [0.0, float("inf")])

    def test_rejects_non_positive_or_impossible_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3)
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(0.0, cost=3)

    def test_rejects_malformed_request_tuple(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [(0.0, 1, 2)])


if __name__ == "__main__":
    unittest.main()
