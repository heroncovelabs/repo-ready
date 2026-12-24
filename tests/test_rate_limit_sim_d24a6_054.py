import math
import unittest

from repo_ready.rate_limit_sim_d24a6_054 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        partial = bucket.request(0.05)
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.remaining, 0.5)
        refilled = bucket.request(0.1)
        self.assertTrue(refilled.allowed)
        self.assertAlmostEqual(refilled.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2)

    def test_retry_after_and_retry_succeeds(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_requests_have_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1.0, 1),
            (math.nan, 1),
            (math.inf, 1),
            (True, 1),
            ("1", 1),
            (1.0, 0),
            (1.0, -5),
            (1.0, 0.5),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 3 + [False] * 2
        )
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0, 0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(0.0)
        # 25% into the next window the previous count weighs 0.75 * 4 = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(1.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; the estimate 2 * (1 - e/10) reaches 1 at e=5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_retry_after_when_previous_window_dominates(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        limiter.request(12.5)
        denied = limiter.request(13.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) <= 2, i.e. e >= 5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.request(13.0 + denied.retry_after_s).allowed)

    def test_long_idle_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        self.assertTrue(limiter.request(2.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [
            (0, 1.0),
            (-1, 1.0),
            (1.5, 1.0),
            (True, 1.0),
            (1, 0),
            (1, -1.0),
            (1, math.nan),
        ]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was applied, so the full bucket still absorbs a burst of two.
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertTrue(bucket.request(0.0).allowed)

    def test_invalid_timestamps_rejected(self) -> None:
        for trace in ([math.nan], [math.inf], ["1.0"], [None]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1), trace)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((result.total, result.rejected), (0, 0))
        self.assertEqual(result.rejection_rate, 0.0)

    def test_deterministic_bursty_trace(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 3.0, 3.0, 3.0]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)
        self.assertEqual(
            [d.allowed for d in first.decisions],
            [True, True, True, True, True, False, True, True, True],
        )


if __name__ == "__main__":
    unittest.main()
