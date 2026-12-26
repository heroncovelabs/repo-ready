import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_124 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        results = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.remaining for d in results], [2, 1, 0, 0])

    def test_denied_request_does_not_consume(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertEqual(bucket.tokens, 0.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3)
        for _ in range(3):
            bucket.request(0.0)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertEqual(bucket.tokens, 0.5)
        allowed = bucket.request(0.5)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.remaining, 0)
        self.assertEqual(bucket.tokens, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1)
        bucket.request(0.0)
        decision = bucket.request(0.1)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.15)
        self.assertEqual(decision.remaining, 0)
        refilled = bucket.request(0.25)
        self.assertTrue(refilled.allowed)
        self.assertEqual(refilled.retry_after_s, 0.0)
        again = bucket.request(0.25)
        self.assertFalse(again.allowed)
        self.assertEqual(again.retry_after_s, 0.25)

    def test_allowed_retry_after_is_zero(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decision = bucket.request(7.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)
        self.assertEqual(decision.remaining, 4)

    def test_cost_greater_than_one(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decision = bucket.request(0.0, cost=3.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2)
        denied = bucket.request(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 1.0)

    def test_invalid_rate_and_capacity(self) -> None:
        bad = [0, -1.0, math.nan, math.inf, True, "2", None]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                TokenBucket(rate=value, capacity=1)
            with self.subTest(value=value), self.assertRaises(ValueError):
                TokenBucket(rate=1, capacity=value)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for cost in (0, -1, math.nan, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_invalid_and_out_of_order_timestamps(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for stamp in (math.nan, math.inf, "1.0", None):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                bucket.request(stamp)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.9)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        first = counter.request(0.0)
        second = counter.request(1.0)
        self.assertTrue(first.allowed and second.allowed)
        self.assertEqual([first.remaining, second.remaining], [1, 0])

    def test_retry_after_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(1.0)
        denied = counter.request(5.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 5.0)
        self.assertEqual(denied.remaining, 0)

    def test_window_boundary_is_half_open(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(1.0)
        self.assertTrue(counter.request(10.0).allowed)
        denied = counter.request(10.5)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)

    def test_invalid_parameters(self) -> None:
        for limit in (0, -1, 1.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window in (0, -2.0, math.nan, math.inf, False):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_out_of_order_timestamp(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.request(3.0)
        with self.assertRaises(ValueError):
            counter.request(2.0)
        with self.assertRaises(ValueError):
            counter.request(math.nan)


class TestSimulations(unittest.TestCase):
    def test_token_bucket_trace_stats(self) -> None:
        result = simulate_token_bucket([0, 0, 0, 0], rate=1.0, capacity=3)
        self.assertEqual(result.stats.total, 4)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 1)
        self.assertEqual(result.stats.rejection_rate, 0.25)
        self.assertFalse(result.decisions[3].allowed)
        self.assertEqual(result.decisions[3].retry_after_s, 1.0)

    def test_sliding_window_trace_stats(self) -> None:
        result = simulate_sliding_window([0.0, 1.0, 5.0, 10.0, 10.5], limit=2, window_s=10.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True, False])
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 2)
        self.assertEqual(result.stats.rejection_rate, 0.4)
        self.assertEqual(result.decisions[2].retry_after_s, 5.0)
        self.assertEqual(result.decisions[4].retry_after_s, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate=1.0, capacity=1)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        sliding = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(sliding.stats.total, 0)

    def test_simulation_rejects_bad_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, 2.0, 1.0], rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0, math.nan], limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)


if __name__ == "__main__":
    unittest.main()
