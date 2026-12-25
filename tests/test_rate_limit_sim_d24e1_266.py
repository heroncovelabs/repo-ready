import math
import unittest

from repo_ready.rate_limit_sim_d24e1_266 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[2].remaining, 0.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.25).allowed)  # 0.5 tokens refilled
        decision = bucket.request(0.5)  # 1.0 token refilled in total
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        # Waiting the advertised time is enough for the next request.
        self.assertTrue(bucket.request(denied.timestamp + denied.retry_after_s).allowed)

    def test_retry_after_partial_refill(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2.0, initial_tokens=0.5)
        decision = bucket.request(0.0, cost=2.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.75)

    def test_allowed_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.0)

    def test_custom_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decision = bucket.request(0.0, cost=3.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_initial_tokens_zero(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0, initial_tokens=0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_tokens_property(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(0.0)
        self.assertAlmostEqual(bucket.tokens, 1.0)

    def test_invalid_rate(self) -> None:
        for rate in (0, -1.0, math.nan, math.inf, True, "1", None):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_invalid_capacity(self) -> None:
        for capacity in (0, -2.0, math.nan, math.inf, False, "2"):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_invalid_initial_tokens(self) -> None:
        for initial in (-0.1, 3.0, math.nan, True):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=2.0, initial_tokens=initial)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for cost in (0, -1.0, math.nan, True):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=2.5)

    def test_invalid_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for ts in (math.nan, math.inf, "0", None, True):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.request(ts)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        decisions = [window.request(0.0) for _ in range(3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, False])
        self.assertEqual(decisions[0].remaining, 1.0)
        self.assertEqual(decisions[1].remaining, 0.0)

    def test_window_slides(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertTrue(window.request(0.5).allowed)
        self.assertFalse(window.request(0.9).allowed)
        # At t=1.0 the request at 0.0 has left the half-open window (0.0, 1.0].
        self.assertTrue(window.request(1.0).allowed)

    def test_retry_after_computation(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(4.0)
        denied = window.request(5.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 5.0)
        self.assertEqual(denied.remaining, 0.0)
        self.assertTrue(window.request(5.0 + denied.retry_after_s).allowed)

    def test_retry_after_with_multiple_accepted(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        for t in (0.0, 1.0, 2.0):
            window.request(t)  # third is denied, only two stored
        denied = window.request(3.0)
        self.assertAlmostEqual(denied.retry_after_s, 7.0)

    def test_invalid_limit(self) -> None:
        for limit in (0, -1, 1.5, True, "3", None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_invalid_window(self) -> None:
        for window_s in (0, -1.0, math.nan, math.inf, True):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_invalid_timestamp(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        for ts in (math.nan, -math.inf, "0", None):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                window.request(ts)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(2.0)
        with self.assertRaises(ValueError):
            window.request(1.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True],
        )
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.4)
        self.assertEqual(len(result.decisions), 5)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        result = simulate(window, [0.0, 0.5, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 0.5)
        self.assertEqual(result.stats.denied, 1)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_invalid_trace_leaves_limiter_untouched(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_invalid_trace_values(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        for trace in ([math.nan], [0.0, math.inf], ["a"], [None]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(window, trace)

    def test_unknown_limiter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])

    def test_deterministic_repeat(self) -> None:
        trace = [0.0, 0.1, 0.2, 0.3, 5.0]
        first = simulate(TokenBucket(rate=1.0, capacity=2.0), trace)
        second = simulate(TokenBucket(rate=1.0, capacity=2.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
