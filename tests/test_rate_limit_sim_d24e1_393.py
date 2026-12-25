import math
import unittest

from repo_ready.rate_limit_sim_d24e1_393 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        decisions = [bucket.request(i * 0.1) for i in range(100)]
        # 0.1 tokens/s accumulates exactly one token after 10 s despite rounding.
        self.assertFalse(any(d.allowed for d in decisions))
        self.assertTrue(bucket.request(10.0).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0, cost=3)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.25, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 1.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.request(0.25 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_equal_timestamps_are_allowed(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(1.0)
        self.assertTrue(bucket.request(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.request(ts).allowed)
        # At t=15 half of the previous window overlaps: estimate 4 * 0.5 = 2.
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            limiter.request(ts)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertTrue(limiter.request(15.0).allowed)
        denied = limiter.request(15.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - e/10) + 2 + 1 <= 4 -> e = 7.5 -> t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.request(17.4).allowed)
        self.assertTrue(limiter.request(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=5.0)
        limiter.request(1.0)
        limiter.request(2.0)
        denied = limiter.request(3.0)
        # Next window starts at 5; 2 * (1 - e/5) + 1 <= 2 -> e = 2.5 -> t = 7.5.
        self.assertAlmostEqual(denied.retry_after_s, 4.5)
        self.assertFalse(limiter.request(7.4).allowed)
        self.assertTrue(limiter.request(7.5).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestSimulate(unittest.TestCase):
    def test_weighted_costs_and_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(1.0, 4), [(0.0, 3), (0.0, 2), (2.0, 2)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(result.rejected, 1)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertEqual(bucket.tokens, 2.0)

    def test_trace_earlier_than_limiter_history_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])

    def test_malformed_trace_entries_rejected(self) -> None:
        for trace in ([(0.0, 1.0, 2.0)], ["0"], [(0.0, 0)], [math.nan], [(0.0, 9)]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 2), trace)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": math.inf, "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": 1, "capacity": math.nan},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_sliding_window_rejects_bad_parameters(self) -> None:
        for limit, window_s in ((0, 1.0), (-2, 1.0), (1, 0.0), (1, -1.0), ("5", 1.0)):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window_s)

    def test_request_rejects_bad_inputs(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.request(1.0)
        for now, cost in ((0.5, 1), (2.0, 0), (2.0, -1), (2.0, 3), (math.inf, 1)):
            with self.subTest(now=now, cost=cost), self.assertRaises(ValueError):
                limiter.request(now, cost)
        self.assertEqual(limiter.last_timestamp, 1.0)


if __name__ == "__main__":
    unittest.main()
