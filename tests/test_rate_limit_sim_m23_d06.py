import unittest

from repo_ready.rate_limit_sim_m23_d06 import SlidingWindowCounter, TokenBucket, simulate


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed_count, 5)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_float_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1, initial_tokens=0)
        bucket.check(0.2)
        # 0.3 - 0.2 is 0.09999999999999998 in binary floating point.
        decision = bucket.check(0.3)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_partial_refill_and_capacity_cap(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=0)
        self.assertFalse(bucket.check(0.0).allowed)
        self.assertAlmostEqual(bucket.check(0.25).remaining, 0.5)
        self.assertEqual(bucket.check(100.0).remaining, 3.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.check(0.0)
        bucket.check(0.0)
        denied = bucket.check(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.check(denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3, initial_tokens=1)
        denied = bucket.check(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)
        bucket = TokenBucket(1, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.check(0.0, cost=cost)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(1, 2)
        bucket.check(5.0)
        with self.assertRaises(ValueError):
            bucket.check(4.0)
        with self.assertRaises(ValueError):
            bucket.check(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(5.0)
        # At t=15 half the previous window overlaps: estimate is 4 * 0.5 = 2.
        decision = limiter.check(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(5.0)
        denied = limiter.check(6.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; previous=4 decays to 3 at t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 6.5)
        self.assertTrue(limiter.check(6.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(9.0)
        denied = limiter.check(11.0)
        self.assertFalse(denied.allowed)
        # previous=4 must decay to 3, reached at elapsed 2.5 (t=12.5).
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertFalse(limiter.check(12.4).allowed)
        self.assertTrue(limiter.check(12.5).allowed)

    def test_window_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.check(0.0)
        limiter.check(0.0)
        self.assertEqual(limiter.check(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1.0), (1, float("nan")), ("5", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).check(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_decision(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The limiter was untouched, so a fresh full bucket allows t=0.
        self.assertTrue(bucket.check(0.0).allowed)

    def test_non_numeric_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0, "1"])  # type: ignore[list-item]

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual(result.total_requests, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_aggregate_stats_for_bursty_trace(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, True, True, False, False],
        )
        self.assertEqual(result.total_requests, 7)
        self.assertEqual(result.rejected_count, 3)
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)


if __name__ == "__main__":
    unittest.main()
