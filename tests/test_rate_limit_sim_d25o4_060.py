import unittest

from repo_ready.rate_limit_sim_d25o4_060 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        decisions = [bucket.offer(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_denied_request_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        denied = bucket.offer(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.5, 0.0))

    def test_retry_after_partial_cost(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=10.0, initial=1.0)
        decision = bucket.offer(0.0, cost=3.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.5)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0, initial=0.0)
        self.assertFalse(bucket.offer(0.0).allowed)
        self.assertFalse(bucket.offer(0.25).allowed)
        decision = bucket.offer(0.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.offer(0.0)
        bucket.offer(0.0)
        decision = bucket.offer(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_fractional_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        decision = bucket.offer(0.0, cost=0.25)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.75)

    def test_cost_above_capacity_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.offer(0.0, cost=2.5)

    def test_initial_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0, initial=0.0)
        self.assertFalse(bucket.offer(0.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        cases = [
            {"rate": 0.0, "capacity": 1.0},
            {"rate": -1.0, "capacity": 1.0},
            {"rate": 1.0, "capacity": 0.0},
            {"rate": 1.0, "capacity": -2.0},
            {"rate": float("nan"), "capacity": 1.0},
            {"rate": float("inf"), "capacity": 1.0},
            {"rate": True, "capacity": 1.0},
            {"rate": "2", "capacity": 1.0},
            {"rate": 1.0, "capacity": 1.0, "initial": -0.5},
            {"rate": 1.0, "capacity": 1.0, "initial": 2.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_offer_inputs_raise(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            bucket.offer(-1.0)
        with self.assertRaises(ValueError):
            bucket.offer(float("nan"))
        with self.assertRaises(ValueError):
            bucket.offer(0.0, cost=0.0)

    def test_non_monotonic_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.offer(5.0)
        with self.assertRaises(ValueError):
            bucket.offer(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        decisions = [window.offer(t) for t in (0.0, 1.0, 2.0)]
        self.assertEqual([d.allowed for d in decisions], [True, True, False])
        self.assertEqual([d.remaining for d in decisions], [1.0, 0.0, 0.0])

    def test_retry_after_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.offer(0.0)
        window.offer(4.0)
        denied = window.offer(7.0)
        self.assertEqual(denied, Decision(7.0, False, 3.0, 0.0))

    def test_window_slides_and_frees_slot(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.offer(0.0)
        window.offer(4.0)
        self.assertFalse(window.offer(9.0).allowed)
        decision = window.offer(10.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_denied_requests_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        window.offer(0.0)
        self.assertFalse(window.offer(1.0).allowed)
        self.assertFalse(window.offer(2.0).allowed)
        self.assertTrue(window.offer(5.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window_s in ((0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, -1.0), (1, float("inf"))):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)

    def test_invalid_offer_inputs_raise(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.offer(-0.1)
        window.offer(3.0)
        with self.assertRaises(ValueError):
            window.offer(2.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, True])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=2.0)
        result = simulate(window, [0.0, 0.5, 1.0, 2.0, 2.5])
        # t=1.0 sees both earlier allows in (-1.0, 1.0]; t=2.0 drops the 0.0 event;
        # t=2.5 sees only the allowed 2.0 event in (0.5, 2.5], leaving one slot.
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True, True])
        self.assertEqual(result.denied, 1)
        self.assertAlmostEqual(result.rejection_rate, 0.2)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_malformed_trace_rejected_before_offering(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, -1.0])
        # The limiter was untouched, so the full bucket still serves a valid trace.
        self.assertTrue(simulate(bucket, [0.0]).decisions[0].allowed)


if __name__ == "__main__":
    unittest.main()
