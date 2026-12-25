import unittest

from repo_ready.rate_limit_sim_d24e1_306 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.request(float(step)).allowed)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        decision = TokenBucket(rate_per_s=1.0, capacity=1).request(3.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1.0, 1),
            (float("nan"), 1),
            (float("inf"), 1),
            (True, 1),
            ("1", 1),
            (1.0, 0),
            (1.0, -5),
            (1.0, 0.5),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorption_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, True, False, False]
        )
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0, 0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still weighs 0.75 * 4 = 3 requests.
        first = limiter.request(12.5)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        limiter.request(12.5)
        denied = limiter.request(12.5)
        # Needs 4 * w + 1 + 1 <= 4, i.e. weight <= 0.5, reached at t=15.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(4.0)
        limiter.request(4.0)
        denied = limiter.request(6.0)
        # Wait 4s for the next window, then 5s until 2 * w + 1 <= 2.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(6.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [
            (0, 1.0),
            (-1, 1.0),
            (1.5, 1.0),
            (True, 1.0),
            (1, 0),
            (1, -2.0),
            (1, float("nan")),
        ]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_aggregates(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 2.0, 2.0, 2.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, True, False],
        )
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertEqual([d.timestamp for d in result.decisions], trace)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.7, 1.3, 1.3, 2.9]
        first = simulate(SlidingWindowCounter(limit=2, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=2, window_s=1.0), trace)
        self.assertEqual(first, second)

    def test_invalid_traces_fail_closed(self) -> None:
        for trace in [
            [1.0, 0.5],
            [0.0, float("nan")],
            [0.0, float("inf")],
            [0.0, "1.0"],
            [True],
        ]:
            with self.subTest(trace=trace):
                bucket = TokenBucket(rate_per_s=1.0, capacity=1)
                with self.assertRaises(ValueError):
                    simulate(bucket, trace)
                # No request was applied, so an earlier timestamp is accepted.
                self.assertTrue(bucket.request(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
