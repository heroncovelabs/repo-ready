import unittest

from repo_ready.rate_limit_sim_d25o3_112 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_denied_request_consumes_nothing(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.5).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_cost_takes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        first = bucket.request(0.0, cost=3.0)
        self.assertEqual(first, Decision(0.0, True, 0.0, 2.0))
        second = bucket.request(0.0, cost=3.0)
        self.assertFalse(second.allowed)
        self.assertEqual(second.remaining, 2.0)

    def test_initial_tokens_are_respected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=4.0, initial=0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertTrue(bucket.request(1.0).allowed)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_is_precise(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=10.0, initial=0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        # 0.25 s at 10 tokens/s gives exactly 2.5 tokens.
        decision = bucket.request(0.25, cost=2.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)
        self.assertTrue(bucket.request(1000.0).allowed)
        self.assertFalse(bucket.request(1000.0).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_for_empty_bucket(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.5, 0.0))

    def test_retry_after_accounts_for_partial_tokens(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=4.0)
        bucket.request(0.0, cost=4.0)
        # After 0.5 s there are 2 tokens; a cost of 3 needs 1 more token = 0.25 s.
        denied = bucket.request(0.5, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertAlmostEqual(denied.remaining, 2.0)
        self.assertTrue(bucket.request(0.75, cost=3.0).allowed)

    def test_retry_after_is_zero_when_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.0)


class TestTokenBucketValidation(unittest.TestCase):
    def test_invalid_rate_and_capacity(self) -> None:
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

    def test_invalid_initial(self) -> None:
        for initial in (-0.1, 2.0, float("nan")):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=1.5, initial=initial)

    def test_invalid_timestamp_and_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for ts in (float("nan"), float("inf"), "0"):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.request(ts)  # type: ignore[arg-type]
        for cost in (0.0, -1.0, 3.0):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_then_denies(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [window.request(float(t)) for t in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_window_slides(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertTrue(window.request(5.0).allowed)
        self.assertFalse(window.request(9.9).allowed)
        # The request at t=0 leaves the window exactly at t=10.
        self.assertTrue(window.request(10.0).allowed)
        self.assertFalse(window.request(10.0).allowed)

    def test_retry_after_is_time_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(1.0)
        window.request(4.0)
        denied = window.request(6.0)
        self.assertEqual(denied, Decision(6.0, False, 5.0, 0.0))
        self.assertTrue(window.request(11.0).allowed)

    def test_denied_requests_are_not_counted(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(1.0).allowed)
        self.assertTrue(window.request(2.0).allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1.0},
            {"limit": -1, "window_s": 1.0},
            {"limit": 1.5, "window_s": 1.0},
            {"limit": True, "window_s": 1.0},
            {"limit": 1, "window_s": 0.0},
            {"limit": 1, "window_s": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

    def test_invalid_timestamp_and_backwards(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.request(float("inf"))
        window.request(3.0)
        with self.assertRaises(ValueError):
            window.request(2.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_token_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, True, False, True, False])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 6)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=5.0)
        result = simulate(window, [0.0, 1.0, 2.0, 5.0, 6.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True, True])
        self.assertEqual(result.stats.denied, 1)
        self.assertEqual(result.stats.rejection_rate, 0.2)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_backwards_trace_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=5, window_s=1.0), [1.0, 0.5])

    def test_accepts_generator_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), (float(t) for t in range(3)))
        self.assertEqual(result.stats.allowed, 3)


if __name__ == "__main__":
    unittest.main()
