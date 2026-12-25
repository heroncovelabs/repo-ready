import unittest

from repo_ready.rate_limit_sim_d25o3_148 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_burst_up_to_capacity_then_denies(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.offer(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_denied_request_reports_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        for _ in range(3):
            bucket.offer(0.0)
        denied = bucket.offer(0.0)
        self.assertEqual(denied, Decision(0.0, False, 1.0, 0.0))

    def test_initial_tokens_limit_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0, initial_tokens=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        self.assertFalse(bucket.offer(0.0).allowed)

    def test_multi_token_cost(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4.0)
        first = bucket.offer(0.0, cost=3.0)
        self.assertEqual(first, Decision(0.0, True, 0.0, 1.0))
        second = bucket.offer(0.0, cost=2.0)
        self.assertEqual(second.allowed, False)
        self.assertAlmostEqual(second.retry_after_s, 0.5)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_precision_one_third_second(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=10.0, initial_tokens=0.0)
        denied = bucket.offer(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0 / 3.0)
        admitted = bucket.offer(1.0 / 3.0)
        self.assertTrue(admitted.allowed)
        self.assertAlmostEqual(admitted.remaining, 0.0)

    def test_partial_refill_then_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0, initial_tokens=0.0)
        bucket.offer(0.0)
        self.assertFalse(bucket.offer(0.5).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.5)
        result = bucket.offer(0.5)
        self.assertAlmostEqual(result.retry_after_s, 0.5)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.offer(0.0)
        bucket.offer(1000.0)
        self.assertAlmostEqual(bucket.tokens, 1.0)
        self.assertEqual(bucket.offer(1000.0).remaining, 0.0)
        self.assertFalse(bucket.offer(1000.0).allowed)

    def test_exact_refill_boundary_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        self.assertFalse(bucket.offer(0.999).allowed)
        self.assertTrue(bucket.offer(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        first = window.offer(0.0)
        second = window.offer(1.0)
        third = window.offer(2.0)
        self.assertEqual(first, Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(second, Decision(1.0, True, 0.0, 0.0))
        self.assertEqual(third, Decision(2.0, False, 8.0, 0.0))

    def test_slot_frees_at_window_boundary(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.offer(0.0)
        window.offer(1.0)
        self.assertFalse(window.offer(9.9).allowed)
        result = window.offer(10.0)
        self.assertEqual(result, Decision(10.0, True, 0.0, 0.0))

    def test_retry_after_uses_oldest_admitted(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        window.offer(2.0)
        denied = window.offer(3.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 3.5)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, False, True, False]
        )
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.4)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate(window, (0.0, 1.0, 2.0, 10.0))
        self.assertEqual(result.stats.denied, 1)
        self.assertEqual(result.stats.allowed, 3)

    def test_non_monotonic_trace_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [1.0, 0.5])
        self.assertEqual(bucket.tokens, 5.0)

    def test_malformed_trace_values_rejected(self) -> None:
        for trace in ([float("nan")], [float("inf")], ["1.0"], [True]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), trace)

    def test_limiter_timestamps_must_not_go_backwards(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=1.0)
        window.offer(3.0)
        with self.assertRaises(ValueError):
            window.offer(2.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate_and_capacity(self) -> None:
        for kwargs in (
            {"rate": 0.0, "capacity": 1.0},
            {"rate": -1.0, "capacity": 1.0},
            {"rate": 1.0, "capacity": 0.0},
            {"rate": 1.0, "capacity": -2.0},
            {"rate": float("nan"), "capacity": 1.0},
            {"rate": 1.0, "capacity": float("inf")},
            {"rate": "1", "capacity": 1.0},
            {"rate": True, "capacity": 1.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_token_bucket_rejects_bad_initial_tokens(self) -> None:
        for initial in (-0.1, 5.1, float("nan")):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=5.0, initial_tokens=initial)

    def test_token_bucket_rejects_bad_cost_and_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.offer(0.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.offer(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.offer(float("nan"))

    def test_sliding_window_rejects_invalid_limit_and_window(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window_s in (0.0, -1.0, float("inf")):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)


if __name__ == "__main__":
    unittest.main()
