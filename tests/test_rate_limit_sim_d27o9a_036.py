import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_036 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        decisions = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_denied_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.5, 0.0))

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        for _ in range(3):
            bucket.request(0.0)
        self.assertFalse(bucket.request(0.5).allowed)  # 0.5 tokens refilled
        allowed = bucket.request(1.0)  # 0.5 + 0.5 = 1.0 token
        self.assertEqual(allowed, Decision(1.0, True, 0.0, 0.0))

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)
        self.assertEqual(bucket.request(100.0).remaining, 0.0)
        self.assertFalse(bucket.request(100.0).allowed)

    def test_initial_tokens_default_full(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        self.assertEqual(bucket.tokens, 5.0)

    def test_initial_tokens_partial(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5, initial_tokens=0.5)
        decision = bucket.request(0.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.5)

    def test_retry_after_matches_allowed_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.125)  # 0.5 tokens refilled
        self.assertEqual(denied, Decision(0.125, False, 0.125, 0.5))
        self.assertEqual(bucket.request(0.25), Decision(0.25, True, 0.0, 0.0))

    def test_simulate_bursty_trace(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, True, False],
        )
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.4)

    def test_invalid_parameters(self) -> None:
        bad_cases = [
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1.0, "capacity": 1},
            {"rate_per_s": math.inf, "capacity": 1},
            {"rate_per_s": math.nan, "capacity": 1},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": "1", "capacity": 1},
            {"rate_per_s": 1.0, "capacity": 0},
            {"rate_per_s": 1.0, "capacity": -2},
            {"rate_per_s": 1.0, "capacity": 1, "initial_tokens": -0.1},
            {"rate_per_s": 1.0, "capacity": 1, "initial_tokens": 1.5},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        for bad in (math.nan, math.inf, "0.0", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.request(bad)  # type: ignore[arg-type]

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        bucket.request(2.0)
        with self.assertRaises(ValueError):
            bucket.request(1.0)

    def test_simulate_rejects_bad_trace_without_side_effects(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertEqual(bucket.tokens, 2.0)

    def test_simulate_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_limit_then_denies(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(window.request(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(window.request(1.0), Decision(1.0, True, 0.0, 0.0))
        self.assertEqual(window.request(2.0), Decision(2.0, False, 8.0, 0.0))

    def test_window_slides_and_evicts(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(5.0)
        self.assertFalse(window.request(9.0).allowed)
        # Event at 0.0 leaves the window (0.0 <= 10.0 - 10.0).
        decision = window.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)
        # Event at 5.0 leaves at 15.0; retry from t=10 is 5.0 seconds away.
        denied = window.request(10.5)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 4.5)
        self.assertTrue(window.request(15.0).allowed)

    def test_denied_requests_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=4.0)
        window.request(0.0)
        for t in (1.0, 2.0, 3.0):
            self.assertFalse(window.request(t).allowed)
        self.assertTrue(window.request(4.0).allowed)

    def test_simulate_trace_stats(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(window, [0.0, 0.1, 0.2, 1.1, 1.2])
        # 0.0 and 0.1 fill the window; 0.2 is denied; at 1.1 both expire
        # (window is (t-1, t]), so 1.1 and 1.2 are both allowed.
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, True, True],
        )
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.rejected, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.2)

    def test_invalid_parameters(self) -> None:
        bad_cases = [
            (0, 1.0),
            (-1, 1.0),
            (1.5, 1.0),
            (True, 1.0),
            (2, 0.0),
            (2, -1.0),
            (2, math.inf),
            (2, math.nan),
        ]
        for limit, window_s in bad_cases:
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)  # type: ignore[arg-type]

    def test_non_monotonic_trace_rejected(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate(window, [0.5, 0.2])
        self.assertIsNone(window.last_timestamp)

    def test_invalid_timestamp(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            window.request(math.nan)


if __name__ == "__main__":
    unittest.main()
