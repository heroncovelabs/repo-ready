import unittest

from repo_ready.rate_limit_sim_d24e1_106 import (
    Decision,
    SimulationStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        results = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.remaining for d in results], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(results[3].retry_after_s, 0.5)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        for _ in range(3):
            bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0.5)
        self.assertEqual(decision.retry_after_s, 0.25)
        decision = bucket.try_acquire(0.5)
        self.assertEqual(decision, Decision(0.5, True, 0.0, 0.0))

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        self.assertEqual(bucket.tokens, 0.0)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_custom_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decision = bucket.try_acquire(0.0, cost=3.0)
        self.assertEqual(decision, Decision(0.0, True, 0.0, 2.0))
        decision = bucket.try_acquire(0.0, cost=3.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_s, 1.0)

    def test_invalid_cost_raises(self) -> None:
        for bad in (0, -1.0, float("nan"), True):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=2.0).try_acquire(0.0, cost=bad)

    def test_cost_above_capacity_raises(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0).try_acquire(0.0, cost=3.0)

    def test_invalid_parameters_raise(self) -> None:
        bad_values = [0, -1.0, float("nan"), float("inf"), True, "2", None]
        for bad in bad_values:
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate=bad, capacity=1.0)
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=bad)

    def test_decreasing_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_negative_or_non_finite_timestamp_raises(self) -> None:
        for bad in (-0.1, float("nan"), float("inf")):
            with self.subTest(ts=bad), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=1.0).try_acquire(bad)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window_and_retry_after(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(window.try_acquire(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(window.try_acquire(1.0), Decision(1.0, True, 0.0, 0.0))
        denied = window.try_acquire(5.0)
        self.assertEqual(denied, Decision(5.0, False, 5.0, 0.0))

    def test_slot_frees_when_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.try_acquire(0.0)
        window.try_acquire(1.0)
        window.try_acquire(5.0)
        self.assertEqual(window.try_acquire(10.0), Decision(10.0, True, 0.0, 0.0))
        self.assertFalse(window.try_acquire(10.5).allowed)

    def test_invalid_parameters_raise(self) -> None:
        for bad in (0, -1, 1.5, True, "3", None):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)
        for bad in (0, -2.0, float("nan"), float("inf"), False):
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_decreasing_or_invalid_timestamp_raises(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.try_acquire(2.0)
        with self.assertRaises(ValueError):
            window.try_acquire(1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=1.0).try_acquire(-1.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        decisions, stats = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in decisions], [True, True, False, True, False])
        self.assertEqual(
            stats,
            SimulationStats(
                total=5,
                allowed=3,
                denied=2,
                rejection_rate=0.4,
                max_retry_after_s=1.0,
            ),
        )

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        decisions, stats = simulate(window, [0.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in decisions], [True, False, True])
        self.assertEqual(stats.denied, 1)
        self.assertEqual(stats.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        decisions, stats = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(decisions, [])
        self.assertEqual(stats, SimulationStats(0, 0, 0, 0.0, 0.0))

    def test_non_monotonic_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, 2.0, 1.0])

    def test_unsupported_limiter_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
