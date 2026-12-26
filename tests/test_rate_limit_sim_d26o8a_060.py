import unittest

from repo_ready.rate_limit_sim_d26o8a_060 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        decisions = [bucket.decide(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_starts_full(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        self.assertEqual(bucket.tokens, 5.0)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertEqual(
            bucket.decide(0.0), Decision(0.0, True, 0.0, 0.0)
        )


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        for _ in range(3):
            bucket.decide(0.0)
        # 0.5 s at 2 tokens/s yields exactly one token.
        decision = bucket.decide(0.5)
        self.assertEqual(decision, Decision(0.5, True, 0.0, 0.0))

    def test_partial_refill_is_denied(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        for _ in range(3):
            bucket.decide(0.0)
        decision = bucket.decide(0.25)  # only half a token accumulated
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.decide(0.0)
        # A long idle period cannot exceed the capacity.
        decision = bucket.decide(1000.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)
        self.assertEqual(bucket.decide(1000.0).remaining, 0.0)
        self.assertFalse(bucket.decide(1000.0).allowed)

    def test_sustained_rate_is_limited(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        allowed = sum(
            bucket.decide(t * 0.5).allowed for t in range(20)
        )
        # Requests every 0.5 s against 1 token/s: one burst token plus one
        # refill every 2 requests over 10 seconds.
        self.assertEqual(allowed, 10)

    def test_start_offset_sets_initial_clock(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, start=100.0)
        self.assertTrue(bucket.decide(100.0).allowed)
        self.assertFalse(bucket.decide(100.5).allowed)
        self.assertTrue(bucket.decide(101.0).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_for_empty_bucket(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        bucket.decide(0.0)
        decision = bucket.decide(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.5)
        self.assertEqual(decision.remaining, 0.0)

    def test_retry_after_accounts_for_partial_tokens(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        bucket.decide(0.0)
        decision = bucket.decide(0.125)  # 0.25 tokens present
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.375)

    def test_retry_after_is_honoured(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.decide(0.0)
        denied = bucket.decide(0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.decide(0.1 + denied.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_then_denies(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(counter.decide(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(counter.decide(1.0), Decision(1.0, True, 0.0, 0.0))
        self.assertFalse(counter.decide(5.0).allowed)

    def test_denied_retry_after_is_time_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.decide(0.0)
        counter.decide(1.0)
        decision = counter.decide(5.0)
        self.assertEqual(decision, Decision(5.0, False, 5.0, 0.0))

    def test_window_slides_and_frees_slots(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.decide(0.0)
        counter.decide(1.0)
        # At t=10 the event at 0.0 has left the (0, 10] window.
        self.assertEqual(counter.decide(10.0), Decision(10.0, True, 0.0, 0.0))
        self.assertFalse(counter.decide(10.5).allowed)

    def test_boundary_event_exactly_window_old_is_evicted(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=2.0)
        self.assertTrue(counter.decide(0.0).allowed)
        self.assertFalse(counter.decide(1.999).allowed)
        self.assertTrue(counter.decide(2.0).allowed)

    def test_denied_requests_are_not_counted(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=10.0)
        counter.decide(0.0)
        for t in (1.0, 2.0, 3.0):
            self.assertFalse(counter.decide(t).allowed)
        # Only the t=0 request is in the window, so it expires at t=10.
        self.assertTrue(counter.decide(10.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.5, 3.0])
        self.assertIsInstance(result, SimulationResult)
        # t=0 spends both burst tokens; the third request is denied, and so is
        # t=0.5 (only 0.5 tokens refilled). t=3.0 has refilled to capacity.
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_sliding_window_trace(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate(counter, [0.0, 1.0, 5.0, 10.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True])
        self.assertAlmostEqual(result.max_retry_after_s, 5.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_no_rejections_has_zero_max_retry(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5.0), [0.0, 1.0])
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_equal_timestamps_are_allowed(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=1.0),
                          [2.0, 2.0, 2.0])
        self.assertEqual(result.allowed, 3)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        bad_values = [0, -1.0, float("nan"), float("inf"), "2", True, None]
        for bad in bad_values:
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate=bad, capacity=1.0)
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=bad)

    def test_invalid_bucket_start(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start=float("nan"))

    def test_invalid_sliding_window_parameters(self) -> None:
        for bad in (0, -3, 1.5, True, "5"):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)
        for bad in (0.0, -1.0, float("inf"), float("nan"), None):
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        bucket.decide(5.0)
        with self.assertRaises(ValueError):
            bucket.decide(4.9)
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.decide(5.0)
        with self.assertRaises(ValueError):
            counter.decide(4.9)

    def test_non_finite_or_malformed_timestamps_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1.0", None, True):
            with self.subTest(timestamp=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=1.0).decide(bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=1.0).decide(bad)

    def test_simulate_rejects_unsorted_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=5.0), [0.0, 2.0, 1.0])

    def test_rejected_timestamp_does_not_advance_clock(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=10.0)
        counter.decide(5.0)
        with self.assertRaises(ValueError):
            counter.decide(float("nan"))
        with self.assertRaises(ValueError):
            counter.decide(4.0)
        self.assertFalse(counter.decide(6.0).allowed)


if __name__ == "__main__":
    unittest.main()
