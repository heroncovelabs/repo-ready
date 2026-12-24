import ast
import inspect
import math
import unittest

from repo_ready import rate_limit_sim_m23_d06 as module
from repo_ready.rate_limit_sim_m23_d06 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual(
            [d.remaining for d in result.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0]
        )
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_matches_refill_time(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        now = 0.0
        for _ in range(99):
            now += 0.1
            decision = bucket.request(now)
            self.assertFalse(decision.allowed)
        # 100 float increments of 0.1 accumulate rounding error; still exactly one token.
        now += 0.1
        decision = bucket.request(now)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_partial_refill_reports_fractional_remaining(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        decision = bucket.request(0.125)
        self.assertEqual(decision, Decision(0.125, False, 0.125, 0.5))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window_then_denied(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0, 1, 2, 3, 4])
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, True, True, False]
        )
        self.assertEqual([d.remaining for d in result.decisions], [3, 2, 1, 0, 0])
        self.assertEqual(result.rejected, 1)

    def test_retry_after_when_current_window_is_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.request(t)
        denied = limiter.request(4.0)
        # Next window starts at 10; prev weight 4 * (1 - x/10) <= 3 needs x >= 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.request(12.4).allowed)
        allowed = limiter.request(4.0 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_retry_after_when_previous_window_dominates(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (5.0, 6.0, 7.0, 8.0):
            limiter.request(t)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.8)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.5)
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_equal_timestamps_are_allowed(self) -> None:
        result = simulate(SlidingWindowCounter(3, 1.0), [1.0, 1.0, 1.0])
        self.assertEqual(result.allowed, 3)

    def test_non_monotonic_trace_fails_without_consuming_quota(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_before_previous_request_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])
        with self.assertRaises(ValueError):
            limiter.request(4.9)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_parameters(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1.0, 1),
            (math.inf, 1),
            (math.nan, 1),
            (True, 1),
            ("1", 1),
            (1.0, 0),
            (1.0, -2),
            (1.0, 0.5),
            (1.0, math.inf),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_sliding_window_rejects_bad_parameters(self) -> None:
        for limit, window in [
            (0, 1.0),
            (-3, 1.0),
            (2.5, 1.0),
            (True, 1.0),
            (1, 0),
            (1, -1.0),
            (1, math.nan),
        ]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None, False):
            with self.subTest(timestamp=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(1.0, 1.0).request(bad)
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [bad])


class TestDeterminism(unittest.TestCase):
    def test_no_wall_clock_or_third_party_imports(self) -> None:
        tree = ast.parse(inspect.getsource(module))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertLessEqual(imported, {"__future__", "dataclasses", "math", "typing"})

    def test_repeated_runs_are_identical(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.7, 1.1, 1.1, 2.5, 2.5, 2.5]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
