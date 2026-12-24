import math
import unittest

from repo_ready.rate_limit_sim_d24a6_042 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        result = simulate(TokenBucket(capacity=3, refill_rate_per_s=0.5), [0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.denied), (5, 3, 2))
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        retried = bucket.request(0.1 + denied.retry_after_s)
        self.assertTrue(retried.allowed)
        self.assertEqual(retried.retry_after_s, 0.0)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        steps = [i / 1000 for i in range(1, 1001)]
        decisions = [bucket.request(ts) for ts in steps]
        self.assertTrue(all(not d.allowed for d in decisions[:-1]))
        self.assertTrue(decisions[-1].allowed)
        self.assertAlmostEqual(decisions[499].remaining, 0.5)
        self.assertAlmostEqual(decisions[499].retry_after_s, 0.5)

    def test_refill_caps_at_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1.0), [0.0, 100.0, 100.0, 100.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_retry_in_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        result = simulate(limiter, [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        denied = result.decisions[-1]
        # Next window starts at 10; previous weight must fall to 3/4 -> t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_retry_within_window_as_previous_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0, 1.0, 2.0, 3.0, 12.5])
        denied = limiter.request(13.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.request(13.0 + denied.retry_after_s).allowed)

    def test_previous_window_forgotten_after_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(limiter, [0.0, 0.5, 2.0, 2.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, True, False])
        self.assertAlmostEqual(result.decisions[-1].retry_after_s, 1.5)

    def test_empty_trace_has_zero_stats(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.denied, result.rejection_rate), (0, 0, 0.0))


class TestValidation(unittest.TestCase):
    def test_invalid_parameters_raise(self) -> None:
        for bad in (0, -1, math.inf, math.nan, True, "5", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=bad, refill_rate_per_s=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=1.0, refill_rate_per_s=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_cost_raises(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1.0)
        for bad in (0, -1.0, 3.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=bad)
        self.assertIsNone(bucket.last_timestamp)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was consumed: the whole trace is validated first.
        self.assertIsNone(bucket.last_timestamp)
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_before_limiter_history_raises(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])
        with self.assertRaises(ValueError):
            limiter.request(4.9)

    def test_non_finite_or_non_numeric_timestamps_raise(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(capacity=1, refill_rate_per_s=1.0), [bad])


if __name__ == "__main__":
    unittest.main()
