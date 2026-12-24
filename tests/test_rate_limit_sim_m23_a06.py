import math
import unittest

from repo_ready.rate_limit_sim_m23_a06 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        results = [bucket.request(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in results], [True] * 5 + [False] * 2)
        self.assertEqual(results[4].remaining, 0.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=10.0, initial_tokens=0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        # 0.25 s at 2 tokens/s yields exactly 0.5 tokens: not enough.
        self.assertFalse(bucket.request(0.25).allowed)
        d = bucket.request(0.5)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=3.0)
        bucket.request(0.0, cost=3.0)
        d = bucket.request(1000.0, cost=3.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(bucket.tokens, 0.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        d = bucket.request(0.0, cost=1.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.25)
        self.assertEqual(d.remaining, 0.0)
        # Waiting exactly retry_after_s admits the request.
        self.assertTrue(bucket.request(0.25, cost=1.0).allowed)

    def test_retry_after_zero_when_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        d = bucket.request(0.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.retry_after_s, 0.0)

    def test_partial_tokens_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4.0, initial_tokens=0.5)
        d = bucket.request(0.0, cost=2.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.75)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_invalid_parameters(self) -> None:
        bad = [
            dict(rate=0.0, capacity=1.0),
            dict(rate=-1.0, capacity=1.0),
            dict(rate=math.nan, capacity=1.0),
            dict(rate=math.inf, capacity=1.0),
            dict(rate=True, capacity=1.0),
            dict(rate="1", capacity=1.0),
            dict(rate=1.0, capacity=0.0),
            dict(rate=1.0, capacity=-2.0),
            dict(rate=1.0, capacity=1.0, initial_tokens=-0.1),
            dict(rate=1.0, capacity=1.0, initial_tokens=2.0),
            dict(rate=1.0, capacity=1.0, start=math.nan),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TokenBucket(**kwargs)

    def test_invalid_request_arguments(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(math.inf)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=-1.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        results = [window.request(t) for t in (0.0, 1.0, 2.0, 3.0)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.remaining for d in results[:3]], [2.0, 1.0, 0.0])

    def test_window_slides(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertTrue(window.request(5.0).allowed)
        self.assertFalse(window.request(9.9).allowed)
        # At t=10 the entry from t=0 has aged out (now - t >= window).
        self.assertTrue(window.request(10.0).allowed)
        self.assertFalse(window.request(10.0).allowed)

    def test_retry_after_computation(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(4.0)
        d = window.request(6.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 4.0)
        self.assertEqual(d.remaining, 0.0)
        self.assertTrue(window.request(10.0).allowed)

    def test_denied_requests_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(1.0).allowed)
        self.assertFalse(window.request(2.0).allowed)
        self.assertTrue(window.request(5.0).allowed)

    def test_retry_after_zero_when_allowed(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertEqual(window.request(0.0).retry_after_s, 0.0)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(3.0)
        with self.assertRaises(ValueError):
            window.request(2.9)

    def test_invalid_parameters(self) -> None:
        bad = [
            dict(limit=0, window_s=1.0),
            dict(limit=-1, window_s=1.0),
            dict(limit=1.5, window_s=1.0),
            dict(limit=True, window_s=1.0),
            dict(limit=1, window_s=0.0),
            dict(limit=1, window_s=-1.0),
            dict(limit=1, window_s=math.nan),
            dict(limit=1, window_s=1.0, start=math.inf),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(**kwargs)

    def test_invalid_request_timestamp(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.request(math.nan)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 2.0, 2.0]
        result = simulate(bucket, trace)
        self.assertEqual(len(result.decisions), len(trace))
        self.assertTrue(all(isinstance(d, Decision) for d in result.decisions))
        stats = result.stats
        self.assertEqual(stats.total, 7)
        self.assertEqual(stats.allowed, 5)
        self.assertEqual(stats.rejected, 2)
        self.assertAlmostEqual(stats.rejection_rate, 2 / 7)
        self.assertAlmostEqual(stats.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=2.0)
        result = simulate(window, [0.0, 0.1, 0.2, 2.1])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertAlmostEqual(result.stats.max_retry_after_s, 1.8)

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, 2.0, 1.0])

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, math.nan])

    def test_invalid_limiter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])


if __name__ == "__main__":
    unittest.main()
