import ast
import math
import unittest
from pathlib import Path

from repo_ready.rate_limit_sim_d26o7a_112 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    TraceStats,
    simulate,
)

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "repo_ready" / "rate_limit_sim_d26o7a_112.py"


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_burst_up_to_capacity_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions, stats = simulate(bucket, [0.0] * 7)
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)
        self.assertEqual(stats.allowed, 5)
        self.assertEqual(stats.denied, 2)
        self.assertAlmostEqual(stats.rejection_rate, 2 / 7)

    def test_bucket_refills_after_burst_at_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertTrue(bucket.request(0.5).allowed)  # 0.5 s * 2/s = 1 token

    def test_sliding_window_admits_limit_then_denies_in_same_window(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions, stats = simulate(window, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False] * 2)
        self.assertEqual(stats.denied, 2)

    def test_sliding_window_previous_window_weighs_into_burst(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=1.0)
        simulate(window, [0.0, 0.0, 0.0, 0.0])
        # Half-way into the next window the previous 4 weigh 2, leaving room
        # for exactly two more admissions.
        decisions, _ = simulate(window, [1.5, 1.5, 1.5])
        self.assertEqual([d.allowed for d in decisions], [True, True, False])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_tenth_second_give_one_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0, start_s=0.0)
        self.assertTrue(bucket.request(0.0).allowed)
        stamps = [round(0.1 * i, 10) for i in range(1, 11)]
        decisions = [bucket.request(t) for t in stamps]
        self.assertFalse(decisions[-2].allowed)
        self.assertTrue(decisions[-1].allowed)

    def test_refill_at_rate_point_three_is_exact_at_tenth_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.request(0.0)
        # 1 token takes 1/0.3 s; exactly 10 tokens of 0.1 s at rate 1 would be
        # 1 token, so at rate 0.3 the 10/3 s mark must admit.
        self.assertFalse(bucket.request(3.0).allowed)
        self.assertTrue(bucket.request(10.0 / 3.0).allowed)

    def test_refill_at_rate_point_one_point_one_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=1.0)
        bucket.request(0.0)
        decision = bucket.request(0.0)
        self.assertFalse(decision.allowed)
        self.assertTrue(bucket.request(decision.retry_after_s).allowed)

    def test_tokens_never_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=5.0, capacity=3.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_sliding_window_weight_decays_linearly(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=1.0)
        simulate(window, [0.0] * 10)
        # Half-way into window 1 the previous 10 weigh 5, leaving room for
        # exactly 5 more admissions.
        decisions, _ = simulate(window, [1.5] * 6)
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertAlmostEqual(decisions[-1].remaining, 0.0)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=0.7, capacity=1.0)
        bucket.request(0.0)
        decision = bucket.request(0.0)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)

    def test_retry_after_is_admitted_exactly_token_bucket(self) -> None:
        for rate in (0.3, 1.1, 0.7, 2.5):
            for start in (0.0, 1.7, 1e9 + 0.3):
                with self.subTest(rate=rate, start=start):
                    bucket = TokenBucket(rate_per_s=rate, capacity=2.0, start_s=start)
                    bucket.request(start)
                    bucket.request(start)
                    denied = bucket.request(start)
                    self.assertFalse(denied.allowed)
                    self.assertTrue(bucket.request(start + denied.retry_after_s).allowed)

    def test_retry_after_is_admitted_exactly_sliding_window(self) -> None:
        for limit, window_s, start in ((3, 1.0, 0.0), (5, 0.3, 1.1), (2, 2.5, 1e9 + 0.7)):
            with self.subTest(limit=limit, window_s=window_s, start=start):
                counter = SlidingWindowCounter(limit=limit, window_s=window_s)
                simulate(counter, [start] * limit)
                denied = counter.request(start)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                self.assertTrue(counter.request(start + denied.retry_after_s).allowed)

    def test_retry_after_is_not_too_early_token_bucket(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 2.0, places=9)
        self.assertFalse(bucket.request(denied.retry_after_s * 0.5).allowed)

    def test_retry_after_is_minimal_sliding_window(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        simulate(counter, [0.0, 0.0, 0.0])
        denied = counter.request(0.0)
        # Previous window weight falls from 3 to 2 at t = 1/3 into the next window.
        self.assertAlmostEqual(denied.retry_after_s, 1.0 + 1.0 / 3.0, places=9)

    def test_retry_after_zero_for_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.0)


class TestSimulationOutputs(unittest.TestCase):
    def test_decisions_report_remaining_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions, _ = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertTrue(all(isinstance(d, Decision) for d in decisions))

    def test_stats_aggregate_rejections(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        decisions, stats = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertIsInstance(stats, TraceStats)
        self.assertEqual(stats.total, 5)
        self.assertEqual(stats.allowed, 3)
        self.assertEqual(stats.denied, 2)
        self.assertAlmostEqual(stats.rejection_rate, 0.4)
        self.assertEqual(
            stats.max_retry_after_s,
            max(d.retry_after_s for d in decisions if not d.allowed),
        )

    def test_empty_trace_has_zero_stats(self) -> None:
        _, stats = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual((stats.total, stats.denied, stats.rejection_rate), (0, 0, 0.0))

    def test_module_uses_stdlib_only_and_no_wall_clock(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertLessEqual(imported, {"__future__", "math", "dataclasses", "fractions", "typing"})
        self.assertNotIn("time", imported)
        self.assertNotIn("datetime", imported)


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_bucket_rejects_non_positive_or_sub_token_capacity(self) -> None:
        for capacity in (0.0, -2.0, 0.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_bucket_rejects_non_finite_parameters(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=value, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=value)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=1.0, start_s=value)

    def test_bucket_rejects_bool_and_string_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1.0", capacity=1.0)

    def test_window_rejects_non_positive_window(self) -> None:
        for window_s in (0.0, -1.0, math.nan):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_window_rejects_non_positive_or_non_integer_limit(self) -> None:
        for limit in (0, -3, 2.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_non_finite_request_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.request(math.inf)


class TestMonotonicTraces(unittest.TestCase):
    def test_bucket_request_out_of_order_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_window_request_out_of_order_rejected(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(5.0)
        with self.assertRaises(ValueError):
            window.request(4.0)

    def test_simulate_decreasing_trace_rejected_before_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        # The limiter was untouched, so the full burst is still available.
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertTrue(bucket.request(0.0).allowed)

    def test_simulate_rejects_trace_before_limiter_clock(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.request(3.0)
        with self.assertRaises(ValueError):
            simulate(window, [2.0])

    def test_simulate_rejects_non_finite_trace_value(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [0.0, math.nan])


if __name__ == "__main__":
    unittest.main()
