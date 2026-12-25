import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d25o3_024 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions = [bucket.offer(0.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_denied_request_reports_exact_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        denied = bucket.offer(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertEqual(denied.remaining, 0.0)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        decision = bucket.offer(10.0)
        self.assertEqual(decision, Decision(10.0, True, 0.0, 1.0))

    def test_initial_tokens_limit_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0, initial_tokens=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        self.assertFalse(bucket.offer(0.0).allowed)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_is_continuous(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        # 0.25 s at 4 tokens/s refills exactly one token.
        self.assertTrue(bucket.offer(0.25).allowed)

    def test_partial_refill_is_denied_with_exact_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        bucket.offer(0.0)
        denied = bucket.offer(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.offer(0.0)
        decision = bucket.offer(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_fractional_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        decision = bucket.offer(0.0, cost=0.25)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.75)
        denied = bucket.offer(0.0, cost=1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)

    def test_tokens_property_tracks_last_state(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4.0)
        bucket.offer(0.0, cost=3.0)
        self.assertEqual(bucket.tokens, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_admits_limit_then_denies_within_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(window.offer(0.0).allowed)
        self.assertTrue(window.offer(5.0).allowed)
        denied = window.offer(9.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)
        self.assertEqual(denied.retry_after_s, 1.0)

    def test_window_boundary_is_half_open(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=10.0)
        self.assertTrue(window.offer(0.0).allowed)
        # The event at 0.0 is outside (t - 10, t] when t == 10.0.
        self.assertTrue(window.offer(10.0).allowed)

    def test_denied_requests_are_not_counted(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=10.0)
        window.offer(0.0)
        window.offer(5.0)  # denied
        self.assertTrue(window.offer(10.0).allowed)

    def test_remaining_reflects_window_occupancy(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=4.0)
        self.assertEqual(window.offer(0.0).remaining, 2.0)
        self.assertEqual(window.offer(1.0).remaining, 1.0)
        self.assertEqual(window.offer(2.0).remaining, 0.0)
        # At t=4.0 the event at 0.0 expires, freeing one slot.
        self.assertEqual(window.offer(4.0), Decision(4.0, True, 0.0, 0.0))


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True, False])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate_trace(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_accepts_generator_and_sliding_window(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        result = simulate_trace(window, (t for t in [0.0, 1.0, 2.0]))
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertEqual(result.stats.rejected, 1)
        self.assertEqual(result.stats.max_retry_after_s, 1.0)

    def test_result_is_frozen(self) -> None:
        result = simulate_trace(SlidingWindowCounter(1, 1.0), [0.0])
        with self.assertRaises(FrozenInstanceError):
            result.stats.total = 9  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        bad = [
            (0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0), (float("inf"), 1.0), ("1", 1.0),
            (1.0, 0.0), (1.0, -2.0), (1.0, float("inf")), (1.0, True),
        ]
        for rate, capacity in bad:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_initial_tokens(self) -> None:
        for initial in (-0.5, 2.5, float("nan")):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=initial)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for cost in (0.0, -1.0, 3.0):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.offer(0.0, cost=cost)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window in (0.0, -1.0, float("nan")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.offer(5.0)
        with self.assertRaises(ValueError):
            bucket.offer(4.0)
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.offer(5.0)
        with self.assertRaises(ValueError):
            window.offer(4.0)

    def test_non_finite_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        for bad in (float("nan"), float("inf"), "0.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.offer(bad)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                window.offer(bad)  # type: ignore[arg-type]

    def test_simulate_rejects_bad_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(SlidingWindowCounter(1, 1.0), [0.0, 2.0, 1.0])
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(1.0, 1.0), [0.0, float("nan")])


if __name__ == "__main__":
    unittest.main()
