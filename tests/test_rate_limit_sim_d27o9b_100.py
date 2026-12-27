import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_100 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.allow(10.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_bucket_denied_request_does_not_consume(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(0.5).allowed)
        self.assertTrue(bucket.allow(1.0).allowed)

    def test_sliding_window_admits_up_to_limit_in_burst(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        results = [counter.allow(1.0).allowed for _ in range(5)]
        self.assertEqual(results, [True] * 4 + [False])

    def test_sliding_window_previous_window_weighs_into_estimate(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(counter.allow(5.0).allowed)
        # Half-way into the next window the previous 10 still count for 5,
        # so 5 more fit but a 6th unit does not.
        self.assertTrue(counter.allow(15.0, cost=5).allowed)
        self.assertFalse(counter.allow(15.0, cost=1).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_token(self) -> None:
        # rate 0.1 tokens/s, one-second steps: each refill adds exactly 0.1 token.
        bucket = TokenBucket(rate=0.1, capacity=10)
        self.assertTrue(bucket.allow(0.0, cost=10).allowed)  # drain
        decisions = [bucket.allow(float(t), cost=1) for t in range(1, 11)]
        self.assertEqual([d.allowed for d in decisions], [False] * 9 + [True])

    def test_ten_refills_at_decimal_timestamps_give_one_token(self) -> None:
        # Timestamps k/10 are the decimal values 0.1..1.0; rate 1 token/s.
        bucket = TokenBucket(rate=1.0, capacity=10)
        self.assertTrue(bucket.allow(0.0, cost=10).allowed)  # drain
        decisions = [bucket.allow(k / 10, cost=1) for k in range(1, 11)]
        self.assertEqual([d.allowed for d in decisions], [False] * 9 + [True])

    def test_refill_rate_0_3_is_exact(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        wait = bucket.allow(0.0).retry_after_s
        self.assertTrue(bucket.allow(0.0 + wait).allowed)

    def test_large_timestamp_retry_is_admitted(self) -> None:
        base = 1_700_000_000.123
        bucket = TokenBucket(rate=1.1, capacity=1)
        self.assertTrue(bucket.allow(base).allowed)
        denied = bucket.allow(base + 0.01)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow((base + 0.01) + denied.retry_after_s).allowed)

    def test_sliding_window_retry_at_large_timestamp_is_admitted(self) -> None:
        base = 1_700_000_000.7
        counter = SlidingWindowCounter(limit=3, window_s=0.3)
        for _ in range(3):
            self.assertTrue(counter.allow(base).allowed)
        denied = counter.allow(base + 0.05)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.allow((base + 0.05) + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_admitted_requests_report_zero_wait(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)

    def test_denied_request_never_waits_zero(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_token_bucket_retry_value(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=12)

    def test_sliding_window_retry_value(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.allow(0.0)
        counter.allow(0.0)
        denied = counter.allow(0.0)
        # Next window (t=10): prev=2, cur=0. Need 2*(1 - s/10) + 1 <= 2 -> s >= 5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 15.0, places=9)
        self.assertTrue(counter.allow(0.0 + denied.retry_after_s).allowed)

    def test_sliding_window_partial_overlap_retry_value(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            counter.allow(0.0)
        # Next window: prev=4, cur=0. At s into window 1: 4*(1-s/10) + 1 <= 4 -> s >= 2.5
        denied = counter.allow(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5, places=9)
        self.assertTrue(counter.allow(10.0 + denied.retry_after_s).allowed)


class TestSimulationStats(unittest.TestCase):
    def test_trace_returns_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True, False])
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.4)
        self.assertEqual(result.decisions[0].remaining, 1.0)

    def test_trace_with_costs(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        result = simulate_trace(counter, [(0.0, 3), (0.1, 3), (0.2, 2)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate_trace(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_remaining_tokens_reported(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        d = bucket.allow(0.0)
        self.assertEqual(d.remaining, 2.0)
        d = bucket.allow(0.5)  # refill 0.5 -> 2.5, consume 1
        self.assertEqual(d.remaining, 1.5)


class TestInvalidParameters(unittest.TestCase):
    def assertRejects(self, factory):
        with self.assertRaises(ValueError):
            factory()

    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            self.assertRejects(lambda r=rate: TokenBucket(rate=r, capacity=1))

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for cap in (0, -2.0):
            self.assertRejects(lambda c=cap: TokenBucket(rate=1.0, capacity=c))

    def test_non_finite_parameters_rejected(self) -> None:
        self.assertRejects(lambda: TokenBucket(rate=math.inf, capacity=1))
        self.assertRejects(lambda: TokenBucket(rate=math.nan, capacity=1))
        self.assertRejects(lambda: SlidingWindowCounter(limit=1, window_s=math.inf))

    def test_bool_parameters_rejected(self) -> None:
        self.assertRejects(lambda: TokenBucket(rate=True, capacity=1))
        self.assertRejects(lambda: SlidingWindowCounter(limit=True, window_s=1.0))

    def test_sliding_window_rejects_bad_limit_and_window(self) -> None:
        self.assertRejects(lambda: SlidingWindowCounter(limit=0, window_s=1.0))
        self.assertRejects(lambda: SlidingWindowCounter(limit=2.0, window_s=1.0))
        self.assertRejects(lambda: SlidingWindowCounter(limit=2, window_s=0.0))

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.allow(5.0)
        self.assertRejects(lambda: bucket.allow(4.9))
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.allow(5.0)
        self.assertRejects(lambda: counter.allow(4.0))

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertRejects(lambda: bucket.allow(math.nan))
        self.assertRejects(lambda: bucket.allow(math.inf))

    def test_trace_non_monotonic_rejected(self) -> None:
        self.assertRejects(lambda: simulate_trace(TokenBucket(rate=1.0, capacity=5),
                                                  [0.0, 2.0, 1.0]))

    def test_invalid_cost_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        self.assertRejects(lambda: bucket.allow(0.0, cost=0))
        self.assertRejects(lambda: bucket.allow(0.0, cost=3))
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertRejects(lambda: counter.allow(0.0, cost=-1))

    def test_rejected_request_leaves_state_unchanged(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        self.assertRejects(lambda: bucket.allow(1.0, cost=9))
        self.assertTrue(bucket.allow(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
