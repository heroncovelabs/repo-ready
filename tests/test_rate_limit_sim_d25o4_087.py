import math
import unittest

from repo_ready.rate_limit_sim_d25o4_087 import (
    SlidingWindowCounter,
    TokenBucket,
    bursty_trace,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_for_denied_request(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10.0, initial_tokens=1.0)
        denied = bucket.request(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertEqual(denied.remaining, 1.0)

    def test_waiting_exactly_retry_after_is_enough(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0, initial_tokens=0.0)
        now = 0.0
        for _ in range(20):
            decision = bucket.request(now)
            self.assertFalse(decision.allowed)
            now += decision.retry_after_s
            self.assertTrue(bucket.request(now).allowed)
            now += 0.07

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=10.0, initial_tokens=0.01)
        bucket.request(0.0, cost=0.01)
        for i in range(1, 301):
            decision = bucket.request(i / 300, cost=0.01)
            self.assertTrue(decision.allowed)
        # 1 second at 3 tokens/s refills 3.0 tokens; 300 * 0.01 = 3.0 were spent.
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 1.0)

    def test_sustained_rate_after_burst(self) -> None:
        trace = bursty_trace(burst_size=4, burst_count=3, burst_interval_s=1.0)
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=4.0), trace)
        allowed = [d.allowed for d in result.decisions]
        self.assertEqual(allowed, [True] * 4 + [True, True, False, False] * 2)
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0.0, "capacity": 1.0},
            {"rate_per_s": -1.0, "capacity": 1.0},
            {"rate_per_s": 1.0, "capacity": 0.0},
            {"rate_per_s": math.nan, "capacity": 1.0},
            {"rate_per_s": 1.0, "capacity": math.inf},
            {"rate_per_s": True, "capacity": 1.0},
            {"rate_per_s": "1", "capacity": 1.0},
            {"rate_per_s": 1.0, "capacity": 1.0, "initial_tokens": 2.0},
            {"rate_per_s": 1.0, "capacity": 1.0, "initial_tokens": -0.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_requests(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(6.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.request(6.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.request(math.inf)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10.0), [5.0] * 12)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_crosses_into_next_window(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            counter.request(5.0)
        denied = counter.request(5.0)
        self.assertFalse(denied.allowed)
        # Window 0 ends at 10s; the old count must then decay by 10%.
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertFalse(counter.request(10.9).allowed)
        self.assertTrue(counter.request(11.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            counter.request(5.0)
        self.assertTrue(counter.request(11.0).allowed)
        denied = counter.request(11.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(counter.request(11.0 + denied.retry_after_s).allowed)

    def test_previous_window_weight_decays(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            counter.request(0.0)
        decision = counter.request(1.5)
        self.assertTrue(decision.allowed)
        # estimate = 4 * 0.5 + 0 = 2, so 4 - 2 - 1 = 1 slot remains.
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_idle_gap_resets_counts(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.request(0.0)
        counter.request(0.0)
        self.assertEqual(counter.request(5.0).remaining, 1.0)

    def test_bursty_trace_stats(self) -> None:
        trace = bursty_trace(burst_size=6, burst_count=3, burst_interval_s=10.0, intra_gap_s=0.5)
        result = simulate(SlidingWindowCounter(limit=5, window_s=10.0), trace)
        self.assertEqual(result.total, 18)
        self.assertEqual(result.rejected, sum(not d.allowed for d in result.decisions))
        self.assertGreater(result.rejected, 0)
        self.assertTrue(all(d.retry_after_s == 0.0 for d in result.decisions if d.allowed))
        self.assertTrue(all(d.retry_after_s > 0.0 for d in result.decisions if not d.allowed))

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1.0},
            {"limit": -3, "window_s": 1.0},
            {"limit": 1, "window_s": 0.0},
            {"limit": 1, "window_s": math.nan},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

    def test_non_monotonic_request_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.request(2.0)
        with self.assertRaises(ValueError):
            counter.request(1.0)


class TestSimulate(unittest.TestCase):
    def test_deterministic(self) -> None:
        trace = bursty_trace(burst_size=5, burst_count=4, burst_interval_s=1.5, intra_gap_s=0.1)
        first = simulate(TokenBucket(rate_per_s=1.5, capacity=3.0), trace)
        second = simulate(TokenBucket(rate_per_s=1.5, capacity=3.0), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happened before any request, so the token is still there.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_before_limiter_history_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [4.0, 6.0])

    def test_non_finite_trace_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_invalid_bursty_trace(self) -> None:
        with self.assertRaises(ValueError):
            bursty_trace(burst_size=0, burst_count=1, burst_interval_s=1.0)
        with self.assertRaises(ValueError):
            bursty_trace(burst_size=1, burst_count=1, burst_interval_s=-1.0)
        with self.assertRaises(ValueError):
            bursty_trace(burst_size=3, burst_count=2, burst_interval_s=1.0, intra_gap_s=0.6)


if __name__ == "__main__":
    unittest.main()
