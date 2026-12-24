import math
import unittest

from repo_ready.rate_limit_sim_m23_c06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate_trace(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        self.assertTrue(bucket.request(0.0).allowed)
        # Ten 0.1 s steps sum to 0.9999999999999999 in binary floats; the
        # accumulated refill must still be treated as one full token.
        timestamp = 0.0
        for _ in range(9):
            timestamp += 0.1
            self.assertFalse(bucket.request(timestamp).allowed)
        timestamp += 0.1
        self.assertTrue(bucket.request(timestamp).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2)
        bucket.request(0.0, cost=3)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_partial_refill_remaining(self) -> None:
        bucket = TokenBucket(capacity=4, refill_rate_per_s=2)
        bucket.request(0.0, cost=4)
        decision = bucket.request(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_retry_after_is_sufficient_and_exact(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.1, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertFalse(bucket.request(0.1 + denied.retry_after_s - 0.01, cost=2).allowed)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_requests_have_zero_retry_after(self) -> None:
        decision = TokenBucket(capacity=1, refill_rate_per_s=1).request(0.0)
        self.assertEqual(decision.retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate_trace(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.stats.rejected, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        simulate_trace(limiter, [(5.0, 10)])
        # At t=15 half of the previous window overlaps: estimate is 5.
        decision = limiter.request(15.0, cost=5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        limiter.request(5.0, cost=10)
        denied = limiter.request(12.0, cost=4)
        # Need 10 * (1 - f) + 4 <= 10, i.e. f >= 0.4 -> t = 14.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s, cost=4).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        limiter.request(2.0, cost=4)
        denied = limiter.request(3.0, cost=2)
        # Next window starts at 10; need 4 * (1 - f) + 2 <= 4 -> f = 0.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 12.0)
        self.assertFalse(limiter.request(14.0, cost=2).allowed)
        self.assertTrue(limiter.request(3.0 + denied.retry_after_s, cost=2).allowed)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate_trace(limiter, [0.0, 0.0])
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 3.0]
        result = simulate_trace(TokenBucket(capacity=2, refill_rate_per_s=1), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, False, True],
        )
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.rejected, 4)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(capacity=1, refill_rate_per_s=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.7, (1.3, 2), 2.0]
        first = simulate_trace(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate_trace(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    BAD_NUMBERS = (0, -1, -0.5, math.nan, math.inf, True, "1", None)

    def test_rejects_invalid_token_bucket_parameters(self) -> None:
        for value in self.BAD_NUMBERS:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=value, refill_rate_per_s=1)
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=1, refill_rate_per_s=value)

    def test_rejects_invalid_sliding_window_parameters(self) -> None:
        for value in self.BAD_NUMBERS:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=value, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=value)

    def test_rejects_invalid_costs(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            for cost in (*self.BAD_NUMBERS, 3):
                with self.subTest(limiter=type(limiter).__name__, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.request(0.0, cost=cost)

    def test_rejects_invalid_timestamps(self) -> None:
        for timestamp in (math.nan, math.inf, -math.inf, True, "0", None):
            with self.subTest(timestamp=timestamp):
                with self.assertRaises(ValueError):
                    TokenBucket(1, 1).request(timestamp)

    def test_rejects_non_monotonic_requests(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            limiter.request(5.0)
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.request(4.999)

    def test_non_monotonic_trace_fails_before_any_decision(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 2.0, 1.0])
        # The limiter was untouched, so its full burst is still available.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_rejects_malformed_trace_entries(self) -> None:
        for entry in ((1.0,), (1.0, 1.0, 1.0), (1.0, 0), (1.0, 5)):
            with self.subTest(entry=entry):
                with self.assertRaises(ValueError):
                    simulate_trace(TokenBucket(capacity=2, refill_rate_per_s=1), [entry])


if __name__ == "__main__":
    unittest.main()
