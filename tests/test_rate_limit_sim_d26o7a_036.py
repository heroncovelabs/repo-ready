import math
import unittest

from repo_ready.rate_limit_sim_d26o7a_036 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_full_capacity_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.allow(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)

    def test_bucket_remaining_tokens_decrease_per_admission(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        remaining = [bucket.allow(0.0).remaining for _ in range(3)]
        self.assertEqual(remaining, [2.0, 1.0, 0.0])

    def test_window_admits_limit_burst_then_denies(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [window.allow(1.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False] * 2)
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_window_previous_count_weighted_into_estimate(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(window.allow(5.0).allowed)
        # Half of the previous window still overlaps at t=15: 10 * 0.5 = 5.
        # Estimate 5 + 1 <= 10 admits five more requests, then denies.
        decisions = [window.allow(15.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1, start_ts=0.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(0.0).allowed)
        for k in range(1, 11):
            decision = bucket.allow(k * 0.1)
        self.assertTrue(decision.allowed)

    def test_ten_refills_of_point_one_at_rate_point_three(self) -> None:
        # Ten 0.1 s steps at 0.3 tokens/s give 0.3 tokens, not 1: deny.
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        bucket.allow(0.0)
        for k in range(1, 11):
            last = bucket.allow(k * 0.1)
        self.assertFalse(last.allowed)
        # Ten more 0.1 s steps accumulate to 3 seconds -> ~0.9 tokens: deny.
        # Advancing to 10 seconds gives 3.0 tokens: admit.
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        for _ in range(3):
            bucket.allow(0.0)
        decision = bucket.allow(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_fractional_refill_accumulates(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1)
        bucket.allow(0.0)
        self.assertFalse(bucket.allow(1.0).allowed)  # 0.5 tokens
        self.assertTrue(bucket.allow(2.0).allowed)  # 1.0 tokens


class TestRetryAfter(unittest.TestCase):
    def _check_exact_retry(self, rate: float, capacity: float, start: float) -> None:
        bucket = TokenBucket(rate_per_s=rate, capacity=capacity, start_ts=start)
        for _ in range(int(capacity)):
            bucket.allow(start)
        denied = bucket.allow(start)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        retry_at = denied.timestamp + denied.retry_after_s
        self.assertTrue(bucket.allow(retry_at).allowed)

    def test_retry_admitted_at_rate_point_three(self) -> None:
        self._check_exact_retry(rate=0.3, capacity=1, start=0.0)

    def test_retry_admitted_at_rate_one_point_one(self) -> None:
        self._check_exact_retry(rate=1.1, capacity=1, start=0.0)

    def test_retry_admitted_at_large_timestamp(self) -> None:
        self._check_exact_retry(rate=0.3, capacity=2, start=1.0e9 + 0.1)
        self._check_exact_retry(rate=1.1, capacity=1, start=1.0e9 + 0.7)

    def test_denied_retry_is_never_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1000.0, capacity=1)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_retry_value_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertTrue(math.isclose(denied.retry_after_s, 0.25, rel_tol=1e-12))

    def test_allowed_decision_has_zero_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)

    def test_window_retry_admitted_exactly(self) -> None:
        for window_s, limit, start in [
            (10.0, 3, 0.0),
            (0.3, 2, 1.0e9 + 0.05),
            (1.1, 5, 7.0),
        ]:
            with self.subTest(window_s=window_s, limit=limit, start=start):
                window = SlidingWindowCounter(limit=limit, window_s=window_s)
                for k in range(limit):
                    window.allow(start + k * 0.01)
                denied = window.allow(start + limit * 0.01)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                retry_at = denied.timestamp + denied.retry_after_s
                self.assertTrue(window.allow(retry_at).allowed)

    def test_window_retry_for_previous_window_carryover(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            window.allow(9.0)
        denied = window.allow(10.0)
        self.assertFalse(denied.allowed)
        retry_at = denied.timestamp + denied.retry_after_s
        self.assertGreater(retry_at, 10.0)
        self.assertTrue(window.allow(retry_at).allowed)
        # Just before the admission instant the request must still be denied.
        window2 = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            window2.allow(9.0)
        self.assertFalse(window2.allow(retry_at - 1e-3).allowed)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 5.0]
        result = simulate_trace(bucket, trace)
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)
        self.assertEqual(len(result.decisions), 8)
        self.assertFalse(result.decisions[3].allowed)
        self.assertGreater(result.decisions[3].retry_after_s, 0.0)

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.allowed, result.denied), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)

    def test_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        # At t=1.2 the previous window still weighs 0.8 * 2 = 1.6: 1.6 + 1 > 2.
        result = simulate_trace(window, [0.0, 0.1, 0.2, 1.2, 1.5])
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, False, False, True]
        )
        self.assertEqual(result.denied, 2)

    def test_non_monotonic_trace_rejected_without_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.last_ts, 0.0)
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_trace_before_limiter_clock_rejected(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0, start_ts=5.0)
        with self.assertRaises(ValueError):
            simulate_trace(window, [4.0])

    def test_non_finite_trace_rejected(self) -> None:
        for bad in [math.nan, math.inf, -math.inf]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate_trace(TokenBucket(1.0, 1), [0.0, bad])

    def test_non_numeric_trace_rejected(self) -> None:
        for bad in ["1.0", None, True]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate_trace(TokenBucket(1.0, 1), [0.0, bad])

    def test_decision_timestamps_are_inputs(self) -> None:
        result = simulate_trace(TokenBucket(1.0, 2), [0.0, 0.25])
        self.assertEqual([d.timestamp for d in result.decisions], [0.0, 0.25])


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for bad in [0, -1.0, math.nan, math.inf, True, "1"]:
            with self.subTest(rate=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for bad in [0, -2, math.nan, math.inf, False, None]:
            with self.subTest(capacity=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)

    def test_bucket_rejects_non_finite_start(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=1, start_ts=math.nan)

    def test_window_rejects_bad_limit(self) -> None:
        for bad in [0, -1, 1.5, True, math.inf]:
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)

    def test_window_rejects_bad_window(self) -> None:
        for bad in [0.0, -1.0, math.nan, math.inf]:
            with self.subTest(window_s=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_decide_rejects_non_monotonic_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.allow(3.0)
        with self.assertRaises(ValueError):
            bucket.allow(2.0)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.allow(3.0)
        with self.assertRaises(ValueError):
            window.allow(2.0)

    def test_decide_rejects_non_finite_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            bucket.allow(math.nan)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.allow(math.inf)


if __name__ == "__main__":
    unittest.main()
