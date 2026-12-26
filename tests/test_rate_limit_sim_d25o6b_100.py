import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d25o6b_100 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.offer(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_denied_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        for _ in range(3):
            bucket.offer(0.0)
        denied = bucket.offer(0.0)
        self.assertEqual(denied, Decision(0.0, False, 1.0, 0.0))

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2.0)
        results = [bucket.offer(t) for t in (0.0, 0.0, 0.0, 0.25, 0.5)]
        self.assertEqual(
            results,
            [
                Decision(0.0, True, 0.0, 1.0),
                Decision(0.0, True, 0.0, 0.0),
                Decision(0.0, False, 0.5, 0.0),
                Decision(0.25, False, 0.25, 0.5),
                Decision(0.5, True, 0.0, 0.0),
            ],
        )

    def test_retry_after_with_partial_tokens(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.offer(0.0)
        denied = bucket.offer(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.offer(0.3).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.offer(0.0)
        decision = bucket.offer(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)
        self.assertEqual(bucket.tokens, 1.0)

    def test_cost_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        first = bucket.offer(0.0, cost=3.0)
        second = bucket.offer(0.0, cost=3.0)
        self.assertEqual(first, Decision(0.0, True, 0.0, 2.0))
        self.assertEqual(second, Decision(0.0, False, 1.0, 2.0))

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in (
            (0, 1.0),
            (-1.0, 1.0),
            (float("nan"), 1.0),
            (float("inf"), 1.0),
            ("1", 1.0),
            (True, 1.0),
            (1.0, 0),
            (1.0, -2.0),
            (1.0, float("inf")),
        ):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=capacity)

    def test_invalid_cost_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for cost in (0, -1.0, 3.0, float("nan")):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.offer(0.0, cost=cost)

    def test_invalid_timestamps_raise(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for stamp in (float("nan"), float("inf"), "0.0", None):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                bucket.offer(stamp)  # type: ignore[arg-type]

    def test_decreasing_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.offer(5.0)
        with self.assertRaises(ValueError):
            bucket.offer(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(counter.offer(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(counter.offer(1.0), Decision(1.0, True, 0.0, 0.0))
        self.assertEqual(counter.offer(5.0), Decision(5.0, False, 5.0, 0.0))

    def test_window_slides_and_boundary_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.offer(0.0)
        counter.offer(1.0)
        counter.offer(5.0)  # denied, not recorded
        self.assertTrue(counter.offer(10.0).allowed)  # 0.0 leaves at exactly 10 s
        denied = counter.offer(10.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_denied_requests_not_recorded(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=10.0)
        counter.offer(0.0)
        for stamp in (1.0, 2.0, 3.0):
            self.assertFalse(counter.offer(stamp).allowed)
        self.assertTrue(counter.offer(10.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window in (
            (0, 1.0),
            (-1, 1.0),
            (1.5, 1.0),
            (True, 1.0),
            ("2", 1.0),
            (2, 0.0),
            (2, -1.0),
            (2, float("nan")),
        ):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)  # type: ignore[arg-type]

    def test_invalid_and_decreasing_timestamps_raise(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        with self.assertRaises(ValueError):
            counter.offer(float("inf"))
        counter.offer(3.0)
        with self.assertRaises(ValueError):
            counter.offer(2.0)


class TestSimulateTokenBucket(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        result = simulate_token_bucket(
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0], rate=1.0, capacity=2.0
        )
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False],
        )
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed_count, 3)
        self.assertEqual(result.rejected_count, 3)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertEqual(result.decisions[2].retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual(result.total, 0)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)

    def test_result_is_frozen(self) -> None:
        result = simulate_token_bucket([0.0], rate=1.0, capacity=1.0)
        with self.assertRaises(FrozenInstanceError):
            result.total = 9  # type: ignore[misc]

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=0.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([1.0, 0.5], rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, float("nan")], rate=1.0, capacity=1.0)


class TestSimulateSlidingWindow(unittest.TestCase):
    def test_trace_stats(self) -> None:
        result = simulate_sliding_window(
            [0.0, 1.0, 5.0, 10.0, 10.5], limit=2, window_s=10.0
        )
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, True, False],
        )
        self.assertEqual(result.allowed_count, 3)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.decisions[4].retry_after_s, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([2.0, 1.0], limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([None], limit=1, window_s=1.0)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
