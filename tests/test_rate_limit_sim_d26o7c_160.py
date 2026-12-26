import math
import unittest

from repo_ready.rate_limit_sim_d26o7c_160 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=10)
        trace = [i * 0.1 for i in range(50)]
        result = simulate(bucket, trace)
        self.assertEqual(result.denied, 0)

    def test_partial_refill_and_capacity_cap(self) -> None:
        bucket = TokenBucket(capacity=10, refill_rate=3)
        simulate(bucket, [(0.0, 10.0)])
        decision = bucket.request(0.5, cost=2.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.5 / 3)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 9.0)

    def test_retry_after_is_exact_and_honoured(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=4)
        bucket.request(1.0)
        bucket.request(1.0)
        denied = bucket.request(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(1.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        decision = TokenBucket(capacity=1, refill_rate=1).request(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.2, 0.3, (0.3, 2.0), 1.7, 1.7, 5.0]
        first = simulate(TokenBucket(capacity=3, refill_rate=1.5), trace)
        second = simulate(TokenBucket(capacity=3, refill_rate=1.5), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=60), [float(t) for t in range(11)])
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.denied, 1)
        self.assertEqual(result.decisions[0].remaining, 9.0)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        for t in range(10):
            limiter.request(float(t))
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 56.0)
        self.assertFalse(limiter.request(65.0).allowed)
        allowed = limiter.request(10.0 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_retry_after_within_window_from_previous_weight(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=1)
        simulate(limiter, [0.0] * 4)
        denied = limiter.request(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(limiter.request(1.25).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        simulate(limiter, [(5.0, 10.0)])
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        decision = limiter.request(2.0, cost=2.0)
        self.assertTrue(decision.allowed)

    def test_full_cost_request_retry_after(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=2)
        limiter.request(0.0)
        denied = limiter.request(0.5, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 3.5)
        self.assertTrue(limiter.request(4.0, cost=3.0).allowed)


class TestValidation(unittest.TestCase):
    BAD_VALUES = (0, -1, -0.5, math.nan, math.inf, True, "1", None)

    def test_rejects_invalid_token_bucket_parameters(self) -> None:
        for bad in self.BAD_VALUES:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=bad, refill_rate=1)
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=1, refill_rate=bad)

    def test_rejects_invalid_sliding_window_parameters(self) -> None:
        for bad in self.BAD_VALUES:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_rejects_non_monotonic_trace(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [1.0, 2.0, 1.5])

    def test_rejects_invalid_timestamps_and_costs(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.request(math.nan)
                with self.assertRaises(ValueError):
                    limiter.request(math.inf)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=0)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=3.0)

    def test_rejects_malformed_trace_entries(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(2, 1), [(0.0, 1.0, 2.0)])
        with self.assertRaises(ValueError):
            simulate(TokenBucket(2, 1), ["0.0"])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)


if __name__ == "__main__":
    unittest.main()
