import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d25o4_148 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity_then_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_denied_request_consumes_nothing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.tokens, 0.0)

    def test_multi_token_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        first = bucket.try_acquire(0.0, cost=3.0)
        second = bucket.try_acquire(0.0, cost=3.0)
        self.assertTrue(first.allowed)
        self.assertEqual(first.remaining, 2.0)
        self.assertFalse(second.allowed)
        self.assertEqual(second.retry_after_s, 1.0)

    def test_cost_above_capacity_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=2.5)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        half = bucket.try_acquire(0.25)
        self.assertFalse(half.allowed)
        self.assertEqual(half.remaining, 0.5)
        self.assertEqual(half.retry_after_s, 0.25)
        self.assertTrue(bucket.try_acquire(0.5).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 1.0)
        self.assertTrue(bucket.try_acquire(2.0).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_is_time_until_enough_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.25)
        self.assertEqual(denied.remaining, 0.0)

    def test_allowed_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_decision_is_frozen(self) -> None:
        decision = TokenBucket(1.0, 1.0).try_acquire(0.0)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        first = counter.try_acquire(0.0)
        second = counter.try_acquire(1.0)
        third = counter.try_acquire(2.0)
        self.assertEqual((first.allowed, first.remaining), (True, 1.0))
        self.assertEqual((second.allowed, second.remaining), (True, 0.0))
        self.assertFalse(third.allowed)
        self.assertEqual(third.remaining, 0.0)

    def test_retry_after_until_oldest_leaves_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(1.0)
        denied = counter.try_acquire(2.0)
        self.assertEqual(denied.retry_after_s, 8.0)

    def test_window_slides_and_frees_slot(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(1.0)
        self.assertTrue(counter.try_acquire(10.0).allowed)
        self.assertFalse(counter.try_acquire(10.5).allowed)
        self.assertTrue(counter.try_acquire(11.0).allowed)

    def test_denied_not_recorded(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        counter.try_acquire(0.0)
        self.assertFalse(counter.try_acquire(1.0).allowed)
        self.assertTrue(counter.try_acquire(5.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_token_bucket_trace_stats(self) -> None:
        result = simulate_token_bucket(1.0, 2.0, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.rejection_rate, 0.4)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, True, False],
        )
        self.assertEqual(result.decisions[2], Decision(0.0, False, 1.0, 0.0))

    def test_sliding_window_trace_stats(self) -> None:
        result = simulate_sliding_window(2, 10.0, [0.0, 1.0, 2.0, 10.0])
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 1)
        self.assertEqual(result.rejection_rate, 0.25)
        self.assertEqual(result.decisions[2].retry_after_s, 8.0)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket(1.0, 1.0, [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(simulate_sliding_window(1, 1.0, []).decisions, ())

    def test_accepts_generator(self) -> None:
        result = simulate_sliding_window(1, 1.0, (float(t) for t in range(3)))
        self.assertEqual(result.total, 3)
        self.assertEqual(result.allowed, 3)

    def test_non_iterable_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket(1.0, 1.0, 5.0)  # type: ignore[arg-type]

    def test_non_monotonic_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket(1.0, 1.0, [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate_sliding_window(1, 1.0, [2.0, 1.0])


class TestInvalidParameters(unittest.TestCase):
    def test_invalid_token_bucket_rate_and_capacity(self) -> None:
        bad_values = [0, -1.0, float("nan"), float("inf"), True, "1", None]
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)  # type: ignore[arg-type]

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        for bad in (0.0, -1.0, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, cost=bad)

    def test_invalid_window_parameters(self) -> None:
        for bad in (0, -1, 1.5, True, "2"):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)  # type: ignore[arg-type]
        for bad in (0.0, -2.0, float("inf")):
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_timestamps(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        for bad in (float("nan"), float("inf"), "0", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.try_acquire(bad)  # type: ignore[arg-type]
        counter = SlidingWindowCounter(1, 1.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(float("nan"))

    def test_limiters_reject_backwards_timestamps(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        counter = SlidingWindowCounter(1, 1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(4.0)

    def test_invalid_trace_element_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket(1.0, 1.0, [0.0, float("inf")])
        with self.assertRaises(ValueError):
            simulate_sliding_window(1, 1.0, [0.0, "1.0"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
