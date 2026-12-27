import unittest

from repo_ready.rate_limit_sim_d27o9a_024 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 1)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2.0, initial=0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        partial = bucket.request(0.25)
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.remaining, 0.5)
        self.assertAlmostEqual(partial.retry_after_s, 0.25)
        d = bucket.request(0.5)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        d = bucket.request(1000.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        d = bucket.request(0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.25)
        self.assertEqual(d.remaining, 0.0)
        self.assertEqual(d.timestamp, 0.0)

    def test_retry_after_is_exact_admission_time(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        d = bucket.request(1.0)
        self.assertEqual(d, Decision(1.0, True, 0.0, 4.0))

    def test_cost_greater_than_one(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        d = bucket.request(0.0, cost=3.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 2.0)
        denied = bucket.request(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_cost_above_capacity_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=2.5)

    def test_initial_tokens_respected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=4.0, initial=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        cases = [
            dict(rate=0.0, capacity=1.0),
            dict(rate=-1.0, capacity=1.0),
            dict(rate=1.0, capacity=0.0),
            dict(rate=1.0, capacity=-2.0),
            dict(rate=float("nan"), capacity=1.0),
            dict(rate=float("inf"), capacity=1.0),
            dict(rate="fast", capacity=1.0),
            dict(rate=True, capacity=1.0),
            dict(rate=1.0, capacity=1.0, initial=2.0),
            dict(rate=1.0, capacity=1.0, initial=-0.5),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_request_inputs_raise(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            bucket.request(-1.0)
        with self.assertRaises(ValueError):
            bucket.request(float("nan"))
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0.0)

    def test_non_monotonic_timestamps_raise(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_admits_up_to_limit_in_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate(counter, [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [1.0, 0.0, 0.0, 0.0])

    def test_window_slides_and_frees_quota(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(5.0)
        self.assertFalse(counter.request(9.0).allowed)
        # At t=10 the request at 0.0 leaves the window (window is (t-10, t]).
        self.assertTrue(counter.request(10.0).allowed)

    def test_retry_after_is_time_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(1.0)
        counter.request(4.0)
        denied = counter.request(6.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 5.0)
        self.assertTrue(counter.request(6.0 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        self.assertEqual(counter.request(0.0), Decision(0.0, True, 0.0, 2.0))

    def test_rejected_requests_are_not_recorded(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=10.0)
        counter.request(0.0)
        self.assertFalse(counter.request(1.0).allowed)
        self.assertFalse(counter.request(2.0).allowed)
        self.assertTrue(counter.request(10.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        cases = [
            dict(limit=0, window_s=1.0),
            dict(limit=-1, window_s=1.0),
            dict(limit=1.5, window_s=1.0),
            dict(limit=True, window_s=1.0),
            dict(limit=1, window_s=0.0),
            dict(limit=1, window_s=float("nan")),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

    def test_invalid_timestamps_raise(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.request(-0.5)
        counter.request(3.0)
        with self.assertRaises(ValueError):
            counter.request(2.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats_for_bursty_trace(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_no_rejections_has_zero_max_retry(self) -> None:
        result = simulate(SlidingWindowCounter(limit=5, window_s=1.0), [0.0, 0.5])
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_same_trace_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.2, 0.3, 2.0, 2.0]
        first = simulate(TokenBucket(rate=2.0, capacity=2.0), trace)
        second = simulate(TokenBucket(rate=2.0, capacity=2.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=5, window_s=1.0), [0.0, 2.0, 1.0])

    def test_non_finite_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, float("inf")])


if __name__ == "__main__":
    unittest.main()
