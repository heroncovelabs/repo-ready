import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_160 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.allowed_count, 5)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for second in range(1, 10):
            self.assertFalse(bucket.request(float(second)).allowed)
        # Ten accumulated 0.1 refills sum to 0.9999999999999999 in floats.
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.request(0.2 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(
            TokenBucket(rate_per_s=1.0, capacity=1).request(3.0),
            Decision(timestamp=3.0, allowed=True, retry_after_s=0.0, remaining=0.0),
        )


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10.0), [5.0] * 12)
        self.assertEqual(result.allowed_count, 10)
        self.assertEqual(result.rejected_count, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(5.0)
        denied = limiter.request(5.0)
        self.assertFalse(denied.allowed)
        # Next window opens at 10s; previous share decays to 9 at 11s.
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertFalse(limiter.request(10.5).allowed)
        self.assertTrue(limiter.request(11.0).allowed)

    def test_retry_after_while_previous_window_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(5.0)
        self.assertTrue(limiter.request(11.0).allowed)
        self.assertTrue(limiter.request(12.0).allowed)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertAlmostEqual(denied.remaining, 0.0)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 3.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, False, False, True, True]
        )
        self.assertEqual(result.total_requests, 6)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 1 / 3)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 2.5, 2.5, 2.5]
        first = simulate(SlidingWindowCounter(limit=3, window_s=2.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=2.0), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_parameters(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1.0, 1),
            (math.nan, 1),
            (math.inf, 1),
            ("1", 1),
            (True, 1),
            (1.0, 0),
            (1.0, -3),
            (1.0, 1.5),
            (1.0, False),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_sliding_window_rejects_bad_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (2.0, 1.0), (1, 0.0), (1, -5.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_non_monotonic_trace_rejected_without_state_change(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happens before replay, so the bucket is still full.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in [math.nan, math.inf, "1.0", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_request_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)


if __name__ == "__main__":
    unittest.main()
