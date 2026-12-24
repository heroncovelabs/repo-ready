import math
import unittest

from repo_ready.rate_limit_sim_m23_c06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True] * 5 + [False] * 2,
        )
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total_requests, 7)
        self.assertEqual(result.allowed_count, 5)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1, initial_tokens=0)
        decisions = [bucket.request(round(0.01 * i, 2)) for i in range(11)]
        # 0.1 s at 10 tokens/s refills exactly one token despite float drift.
        self.assertEqual([d.allowed for d in decisions], [False] * 10 + [True])
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=1)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": math.nan, "capacity": 1},
            {"rate_per_s": 1, "capacity": math.inf},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_requests(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [0, 1, 2, 3, 4])
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, True, False, False]
        )
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2, 1, 0])
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0, 1, 2, 3):
            limiter.request(t)
        # At t=12.5, 75% of the previous window still overlaps: 4 * 0.75 = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_gap_of_two_windows_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(0.0)
        limiter.request(0.5)
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0, 1, 2, 3):
            limiter.request(t)
        limiter.request(12.5)
        denied = limiter.request(13.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) + 1 + 1 <= 4  ->  e >= 5, i.e. t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.request(13.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(1.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; 2 * (1 - e/10) + 1 <= 2  ->  e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1},
            {"limit": 1, "window_s": 0},
            {"limit": -5, "window_s": 1},
            {"limit": 1, "window_s": math.inf},
            {"limit": "3", "window_s": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

    def test_non_monotonic_request_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(3.0)
        with self.assertRaises(ValueError):
            limiter.request(2.999)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_without_mutating_state(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertIsNone(bucket.last_timestamp)
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1), [0.0, math.inf])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.total_requests, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.4, 1.1, 1.1, 3.0]
        first = simulate(TokenBucket(rate_per_s=2, capacity=3), trace)
        second = simulate(TokenBucket(rate_per_s=2, capacity=3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
