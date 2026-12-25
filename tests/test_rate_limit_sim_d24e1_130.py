import math
import unittest

from repo_ready.rate_limit_sim_d24e1_130 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.offer(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(decisions[3].retry_after_s, 1.0)

    def test_denied_request_keeps_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        self.assertFalse(bucket.offer(0.0).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.0)


class TestTokenBucketRefill(unittest.TestCase):
    def test_partial_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        denied = bucket.offer(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(bucket.tokens, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        allowed = bucket.offer(0.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        decision = bucket.offer(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_waits_exactly_enough(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        denied = bucket.offer(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.offer(0.1 + denied.retry_after_s).allowed)

    def test_fractional_rate_refill(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        denied = bucket.offer(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(bucket.offer(2.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window_and_retry_after(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(window.offer(0.0).allowed)
        self.assertTrue(window.offer(1.0).allowed)
        denied = window.offer(2.0)
        self.assertEqual(denied, Decision(2.0, False, 8.0, 0.0))

    def test_denied_requests_do_not_count(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.offer(0.0)
        window.offer(1.0)
        self.assertFalse(window.offer(2.0).allowed)
        # At t=10 only the request at t=0 has left the window.
        self.assertTrue(window.offer(10.0).allowed)
        denied = window.offer(10.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_window_boundary_is_half_open(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.offer(0.0).allowed)
        self.assertFalse(window.offer(4.999).allowed)
        self.assertTrue(window.offer(5.0).allowed)

    def test_remaining_after_allowed(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        self.assertEqual(window.offer(0.0).remaining, 2.0)
        self.assertEqual(window.offer(0.1).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=2.0), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.total, 4)
        self.assertEqual(result.allowed, 2)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(result.stats, {"allowed": 2.0, "rejected": 2.0})
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False])

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())

    def test_accepts_generator_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=5, window_s=1.0), (i * 0.1 for i in range(3)))
        self.assertEqual(result.allowed, 3)
        self.assertFalse(math.isnan(result.rejection_rate))


class TestInvalidParameters(unittest.TestCase):
    def test_invalid_token_bucket_rate_and_capacity(self) -> None:
        bad = (0, -1.0, math.nan, math.inf, True, "1")
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                TokenBucket(rate=value, capacity=1.0)
            with self.subTest(value=value), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=value)

    def test_invalid_window_parameters(self) -> None:
        for limit in (0, -2, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window in (0.0, -1.0, math.nan):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_invalid_start_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start=-1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=1.0, start=math.nan)

    def test_non_monotonic_trace_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.offer(2.0)
        with self.assertRaises(ValueError):
            bucket.offer(1.0)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate(window, [0.5, 0.2])

    def test_invalid_timestamps_raise(self) -> None:
        for bad in (-0.1, math.nan, math.inf, None, "1.0", False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=1.0).offer(bad)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=1.0).offer(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
