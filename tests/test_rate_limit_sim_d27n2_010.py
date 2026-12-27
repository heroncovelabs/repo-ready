import math
import unittest

from repo_ready.rate_limit_sim_d27n2_010 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual((report.allowed, report.rejected, report.total), (5, 2, 7))
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_retry_after_is_token_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s).allowed)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        early = bucket.request(9.999)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.001, places=9)
        # 0.1 * 10 accumulates rounding error but must still yield a full token.
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=3)
        bucket.request(0.0)
        report = simulate(bucket, [100.0] * 4)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        bucket.request(0.0, cost=2)
        bucket.request(0.5)
        self.assertEqual(bucket.request(1.0), Decision(1.0, True, 0.0, 0.0))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_then_retry_in_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        report = simulate(limiter, [1.0] * 11)
        self.assertEqual(report.allowed, 10)
        denied = report.decisions[-1]
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)
        # Next window starts at 10; the old count must decay to 9 (10% in).
        self.assertAlmostEqual(denied.retry_after_s, 10.0)
        allowed = limiter.request(1.0 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        simulate(limiter, [5.0] * 10)
        decisions = simulate(limiter, [12.0] * 3).decisions
        self.assertEqual([d.allowed for d in decisions], [True, True, False])
        self.assertAlmostEqual(decisions[0].remaining, 1.0)
        self.assertAlmostEqual(decisions[2].retry_after_s, 1.0)
        self.assertTrue(limiter.request(13.0).allowed)

    def test_idle_gap_resets_both_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=1)
        simulate(limiter, [0.0] * 3)
        report = simulate(limiter, [5.5] * 3)
        self.assertEqual(report.rejected, 0)

    def test_replay_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.2, 0.9, 1.0, 1.05, 1.5, 2.7, 2.7]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)
        self.assertGreater(first.rejected, 0)
        self.assertGreater(first.max_retry_after_s, 0)


class TestValidation(unittest.TestCase):
    BAD_VALUES = (0, -1, math.nan, math.inf, True, "5", None)

    def test_rejects_non_positive_parameters(self) -> None:
        for bad in self.BAD_VALUES:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_rejects_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=0)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=3)

    def test_rejects_backwards_timestamps(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.999)
                with self.assertRaises(ValueError):
                    limiter.request(math.nan)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was consumed: the first request still sees a full bucket.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_simulate_rejects_non_finite_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1), [0.0, math.inf])


if __name__ == "__main__":
    unittest.main()
