import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_012 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        result = simulate(bucket, [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_remaining_tokens_reported(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(3)]
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        # 0.05 s at 10 tokens/s refills 0.5 tokens: not enough.
        d = bucket.try_acquire(0.05)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.5)
        # Another 0.05 s brings the bucket to exactly one token.
        d = bucket.try_acquire(0.10)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        simulate(bucket, [0.0, 0.0])
        d = bucket.try_acquire(1000.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        d = bucket.try_acquire(0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.5)
        # Waiting the advertised retry-after admits the request.
        self.assertTrue(bucket.try_acquire(0.5).allowed)

    def test_retry_after_accounts_for_partial_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        simulate(bucket, [0.0, 0.0])
        d = bucket.try_acquire(0.25)  # refills 1 token
        self.assertTrue(d.allowed)
        d = bucket.try_acquire(0.25)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.25)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        d = bucket.try_acquire(0.0)
        self.assertIsInstance(d, Decision)
        self.assertEqual(d.retry_after_s, 0.0)

    def test_custom_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        d = bucket.try_acquire(0.0, cost=4.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 6.0)
        d = bucket.try_acquire(0.0, cost=7.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)
        for cap in (0, -2.0, math.nan, math.inf, None):
            with self.subTest(capacity=cap), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=cap)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        bucket.try_acquire(10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)
        # Failed call did not advance state: the bucket still works at 10.0.
        self.assertTrue(bucket.try_acquire(10.0).allowed)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        for ts in (math.nan, math.inf, -math.inf, None, "0", True):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.try_acquire(ts)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_denied(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        result = simulate(window, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual(result.stats.denied, 1)

    def test_remaining_slots(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        decisions = [window.try_acquire(0.0), window.try_acquire(0.1), window.try_acquire(0.2)]
        self.assertEqual([d.remaining for d in decisions], [1.0, 0.0, 0.0])

    def test_window_slides(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(window.try_acquire(0.0).allowed)
        self.assertTrue(window.try_acquire(0.5).allowed)
        self.assertFalse(window.try_acquire(0.9).allowed)
        # At t=1.0 the request at 0.0 is outside (t - window, t].
        self.assertTrue(window.try_acquire(1.0).allowed)
        self.assertFalse(window.try_acquire(1.2).allowed)
        self.assertTrue(window.try_acquire(1.5).allowed)

    def test_retry_after_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        self.assertTrue(window.try_acquire(10.0).allowed)
        d = window.try_acquire(10.5)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 1.5)
        self.assertEqual(d.remaining, 0.0)
        self.assertTrue(window.try_acquire(12.0).allowed)

    def test_denied_requests_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(window.try_acquire(0.0).allowed)
        self.assertFalse(window.try_acquire(0.5).allowed)
        self.assertFalse(window.try_acquire(0.9).allowed)
        d = window.try_acquire(1.0)
        self.assertTrue(d.allowed)

    def test_invalid_parameters(self) -> None:
        for limit in (0, -1, 1.5, True, None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window_s in (0, -1.0, math.nan, math.inf, False):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(5.0)
        with self.assertRaises(ValueError):
            window.try_acquire(4.0)
        self.assertTrue(window.try_acquire(5.0).allowed)

    def test_non_finite_timestamp_rejected(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            window.try_acquire(math.nan)
        with self.assertRaises(ValueError):
            window.try_acquire(math.inf)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2.0), trace)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 5)
        self.assertAlmostEqual(result.stats.rejection_rate, 5 / 8)
        self.assertEqual(len(result.decisions), len(trace))

    def test_simulate_rejects_non_monotonic_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1.0), [0.0, 2.0, 1.0])

    def test_simulate_rejects_non_finite_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1.0), [0.0, math.nan])

    def test_decisions_are_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.2, 0.3, 2.0, 2.0, 2.5]
        a = simulate(SlidingWindowCounter(2, 1.0), trace)
        b = simulate(SlidingWindowCounter(2, 1.0), trace)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
