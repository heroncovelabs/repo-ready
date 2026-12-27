import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_175 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_float_steps(self) -> None:
        # Accumulated 0.1 steps drift (e.g. 0.30000000000000004 - 0.2 < 0.1),
        # yet each step must still refill exactly one token.
        timestamps = [0.0]
        for _ in range(20):
            timestamps.append(timestamps[-1] + 0.1)
        result = simulate(TokenBucket(rate_per_s=10.0, capacity=1.0), timestamps)
        self.assertEqual(result.rejected, 0)

    def test_partial_refill_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0, initial_tokens=0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        decision = bucket.request(0.125)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0.5)
        self.assertEqual(decision.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.25).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.request(0.0, cost=3.0)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_matches_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4.0)
        bucket.request(0.0, cost=3.0)
        denied = bucket.request(0.0, cost=2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertFalse(bucket.request(0.49, cost=2.0).allowed)
        self.assertTrue(bucket.request(0.5, cost=2.0).allowed)

    def test_allowed_requests_have_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1.0).request(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=1.0), [0.0, 0.1, 0.2, 0.3])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            limiter.request(0.0)
        denied = limiter.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.6)
        self.assertFalse(limiter.request(1.09).allowed)
        self.assertTrue(limiter.request(0.5 + denied.retry_after_s).allowed)

    def test_retry_after_within_window_as_previous_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            limiter.request(0.0)
        denied = limiter.request(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.1)
        self.assertTrue(limiter.request(1.0 + denied.retry_after_s).allowed)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(2.5).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_accepts_cost_pairs(self) -> None:
        result = simulate(TokenBucket(1.0, 3.0), [(0.0, 2.0), (0.0, 2.0), (2.0, 2.0)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_rejected_without_mutation(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_malformed_trace_entries_rejected(self) -> None:
        for trace in ([(0.0,)], [(0.0, 0.0)], [math.nan], ["1.0"], [True]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1.0), trace)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": math.inf, "capacity": 1},
            {"rate_per_s": 1, "capacity": math.nan},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_sliding_window_parameters(self) -> None:
        for limit, window in ((0, 1.0), (-1, 1.0), (1, 0.0), (1, -2.0), (1, math.inf)):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_request_costs(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3, math.nan):
                with self.subTest(limiter=type(limiter).__name__, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.request(0.0, cost=cost)

    def test_backwards_timestamp_fails_closed(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            limiter.request(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.request(4.0)
            self.assertFalse(limiter.request(5.0).allowed)


if __name__ == "__main__":
    unittest.main()
