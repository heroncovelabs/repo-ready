import math
import unittest

from repo_ready.rate_limit_sim_m23_b06 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2)
        decision = bucket.request(0.0)
        self.assertEqual(decision, Decision(allowed=True, retry_after_s=0.0, remaining=1.0))

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.5).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_cost_greater_than_one_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10)
        self.assertTrue(bucket.request(0.0, cost=4.0).allowed)
        self.assertEqual(bucket.request(0.0, cost=4.0).remaining, 2.0)
        self.assertFalse(bucket.request(0.0, cost=4.0).allowed)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_is_linear_in_elapsed_time(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=10)
        for _ in range(10):
            bucket.request(0.0)
        decision = bucket.request(0.5)  # 0.5s * 4/s = 2 tokens
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_fractional_refill_accumulates_precisely(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        # 1/6 s refills half a token; the remaining half arrives by t = 1/3 s.
        half = bucket.request(1.0 / 6.0)
        self.assertFalse(half.allowed)
        self.assertAlmostEqual(half.remaining, 0.5)
        self.assertAlmostEqual(half.retry_after_s, 1.0 / 6.0)
        self.assertTrue(bucket.request(1.0 / 3.0).allowed)

    def test_refill_over_many_small_steps_matches_one_step(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=10)
        for _ in range(10):
            bucket.request(0.0)
        # Denied probes at small steps refill without consuming tokens.
        for i in range(1, 100):
            self.assertFalse(bucket.request(i * 0.01, cost=10.0).allowed)
        decision = bucket.request(1.0)  # 1s * 2/s = 2 tokens in total
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0, places=6)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_is_time_until_enough_tokens(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1)
        bucket.request(0.0)
        decision = bucket.request(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.5)

    def test_retry_after_accounts_for_partial_refill(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1)
        bucket.request(0.0)
        decision = bucket.request(0.25)  # half a token refilled
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)

    def test_retry_after_for_large_cost(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=6)
        bucket.request(0.0, cost=6.0)
        decision = bucket.request(0.0, cost=3.0)
        self.assertAlmostEqual(decision.retry_after_s, 0.75)

    def test_waiting_retry_after_then_retrying_succeeds(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertTrue(bucket.request(denied.retry_after_s).allowed)


class TestTokenBucketValidation(unittest.TestCase):
    def test_non_positive_rate_rejected(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_non_positive_capacity_rejected(self) -> None:
        for capacity in (0, -2.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_non_finite_parameters_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=value, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=value)

    def test_bool_and_non_numeric_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate="1", capacity=1)  # type: ignore[arg-type]

    def test_invalid_cost_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for cost in (0.0, -1.0, math.nan):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_cost_above_capacity_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=2.5)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.9)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for ts in (math.nan, math.inf, None, True):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.request(ts)  # type: ignore[arg-type]


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_within_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [window.request(float(t)) for t in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[0].remaining, 2.0)
        self.assertEqual(decisions[2].remaining, 0.0)

    def test_burst_absorbed_then_window_slides(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(0.5).allowed)
        # The event at t=0 leaves the window (t-1, t] once t > 1.0.
        self.assertTrue(window.request(1.0 + 1e-9).allowed)

    def test_event_on_window_boundary_is_evicted(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertTrue(window.request(2.0).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(0.5).allowed)
        self.assertFalse(window.request(0.9).allowed)
        self.assertTrue(window.request(1.0).allowed)

    def test_retry_after_is_time_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(1.0)
        window.request(4.0)
        denied = window.request(5.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 6.0)  # 1 + 10 - 5
        self.assertEqual(denied.remaining, 0.0)
        self.assertTrue(window.request(5.0 + denied.retry_after_s).allowed)

    def test_retry_after_zero_when_allowed(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=1.0)
        self.assertEqual(window.request(0.0).retry_after_s, 0.0)

    def test_invalid_limit_rejected(self) -> None:
        for limit in (0, -1, 1.5, True, None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]

    def test_invalid_window_rejected(self) -> None:
        for window_s in (0, -1.0, math.nan, math.inf):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(2.0)
        with self.assertRaises(ValueError):
            window.request(1.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.request(math.nan)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_with_token_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 5.0]
        report = simulate(bucket, trace)
        self.assertIsInstance(report, SimulationReport)
        self.assertEqual(report.total, 7)
        self.assertEqual(report.allowed, 5)
        self.assertEqual(report.denied, 2)
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)
        self.assertEqual(len(report.decisions), 7)
        self.assertTrue(all(isinstance(d, Decision) for d in report.decisions))

    def test_bursty_trace_with_sliding_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        report = simulate(window, [0.0, 0.1, 0.2, 1.05, 1.1])
        # t=1.1 window is (0.1, 1.1]: only the 1.05 event is still counted.
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True, True])
        self.assertEqual(report.allowed, 4)
        self.assertEqual(report.denied, 1)
        self.assertAlmostEqual(report.max_retry_after_s, 0.8)  # 0.0 + 1.0 - 0.2

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(report.total, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)
        self.assertEqual(report.decisions, ())

    def test_no_rejections_reports_zero_retry(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=10), [0.0, 1.0, 2.0])
        self.assertEqual(report.denied, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1), [0.0, 2.0, 1.0])

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, math.inf])

    def test_invalid_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 0.0, -1.0])
        # Limiter state untouched: the first valid request is still allowed.
        self.assertTrue(bucket.request(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
