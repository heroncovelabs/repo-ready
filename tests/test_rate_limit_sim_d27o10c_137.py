import unittest

from repo_ready.rate_limit_sim_d27o10c_137 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        results = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.remaining for d in results[:3]], [2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0, initial_tokens=0.0)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.25).allowed)  # 0.5 tokens only
        decision = bucket.try_acquire(0.5)  # exactly 1 token refilled
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.1)  # 0.4 tokens, need 0.6 more at 4/s
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.try_acquire(0.25).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        self.assertTrue(bucket.try_acquire(0.0, cost=4.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0, cost=7.0).allowed)
        denied = bucket.try_acquire(0.0, cost=7.0)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_cost_above_capacity_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)

    def test_initial_tokens_partial(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4.0, initial_tokens=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        bad_cases = [
            dict(rate_per_s=0.0, capacity=1.0),
            dict(rate_per_s=-1.0, capacity=1.0),
            dict(rate_per_s=float("nan"), capacity=1.0),
            dict(rate_per_s=float("inf"), capacity=1.0),
            dict(rate_per_s=True, capacity=1.0),
            dict(rate_per_s="1", capacity=1.0),
            dict(rate_per_s=1.0, capacity=0.0),
            dict(rate_per_s=1.0, capacity=-2.0),
            dict(rate_per_s=1.0, capacity=2.0, initial_tokens=-0.5),
            dict(rate_per_s=1.0, capacity=2.0, initial_tokens=3.0),
            dict(rate_per_s=1.0, capacity=2.0, initial_tokens="1"),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_timestamps_and_costs_raise(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for now in (-1.0, float("nan"), float("inf"), "0", None):
            with self.subTest(now=now), self.assertRaises(ValueError):
                bucket.try_acquire(now)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0.0)

    def test_backwards_time_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        second = counter.try_acquire(1.0)
        self.assertTrue(second.allowed)
        self.assertEqual(second.remaining, 0.0)
        denied = counter.try_acquire(2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_retry_after_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(4.0)
        denied = counter.try_acquire(6.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 4.0)
        self.assertTrue(counter.try_acquire(10.0).allowed)

    def test_window_slides(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertFalse(counter.try_acquire(4.999).allowed)
        self.assertTrue(counter.try_acquire(5.0).allowed)

    def test_denied_requests_do_not_consume_slots(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=2.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertFalse(counter.try_acquire(1.0).allowed)
        self.assertTrue(counter.try_acquire(2.0).allowed)

    def test_remaining_counts_down(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        remaining = [counter.try_acquire(float(t)).remaining for t in range(3)]
        self.assertEqual(remaining, [2.0, 1.0, 0.0])

    def test_cost_must_be_one(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(0.0, cost=2.0)

    def test_invalid_parameters_raise(self) -> None:
        bad_cases = [
            dict(limit=0, window_s=1.0),
            dict(limit=-1, window_s=1.0),
            dict(limit=1.5, window_s=1.0),
            dict(limit=True, window_s=1.0),
            dict(limit=1, window_s=0.0),
            dict(limit=1, window_s=float("nan")),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

    def test_invalid_timestamps_and_backwards_time_raise(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(-0.5)
        counter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(2.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_token_bucket(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        trace = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1.0, 1.0), (1.5, 1.0)]
        result = simulate(bucket, trace)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True, False])
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_sliding_window_trace(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        trace = [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (10.5, 1.0)]
        result = simulate(counter, trace)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 1)
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 8.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.allowed, 0)
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_all_allowed_rate_zero(self) -> None:
        result = simulate(TokenBucket(1.0, 10.0), [(0.0, 1.0), (1.0, 1.0)])
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_all_rejected_trace_rate_one(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0, initial_tokens=0.0)
        result = simulate(bucket, [(0.0, 1.0), (0.5, 1.0)])
        self.assertEqual(result.allowed, 0)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.rejection_rate, 1.0)
        self.assertAlmostEqual(result.decisions[0].retry_after_s, 1.0)
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 0.5)

    def test_request_right_after_refusal_is_allowed_when_refilled(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=4.0)
        counter.try_acquire(0.0)
        self.assertFalse(counter.try_acquire(3.0).allowed)
        decision = counter.try_acquire(4.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_non_monotonic_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 2.0), [(1.0, 1.0), (0.5, 1.0)])

    def test_malformed_entries_raise(self) -> None:
        for trace in ([(1.0,)], [1.0], [(-1.0, 1.0)], [("a", 1.0)]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 2.0), trace)


if __name__ == "__main__":
    unittest.main()
