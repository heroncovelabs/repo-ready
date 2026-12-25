import ast
import inspect
import math
import unittest

from repo_ready import rate_limit_sim_d25o5_136 as module
from repo_ready.rate_limit_sim_d25o5_136 import SlidingWindowCounter, TokenBucket, simulate


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.request(0.0).allowed)
        denied = bucket.request(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        allowed = bucket.request(2.0)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_many_small_refills_accumulate(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1, initial_tokens=0)
        for step in range(10):
            self.assertFalse(bucket.request(step * 0.01).allowed)
        self.assertTrue(bucket.request(0.1).allowed)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.25, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.request(0.25 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        for initial in (-1, 3, math.nan):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(1.0, 2, initial_tokens=initial)

    def test_invalid_requests(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.request(t).allowed)
        # At t=15 half of the previous window overlaps: 4 * 0.5 = 2 used.
        first = limiter.request(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_previous_window_forgotten_after_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(0.0)
        limiter.request(0.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; previous count 2 must decay to 1 by t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=6, window_s=10.0)
        for _ in range(4):
            limiter.request(0.0)
        self.assertTrue(limiter.request(12.0).allowed)
        self.assertTrue(limiter.request(12.0).allowed)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        # 4 * (1 - e / 10) + 2 + 1 <= 6 first holds at e = 2.5, i.e. t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1), (1, math.inf), ("3", 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)
        limiter = SlidingWindowCounter(2, 1.0)
        with self.assertRaises(ValueError):
            limiter.request(0.0, cost=3)
        limiter.request(1.0)
        with self.assertRaises(ValueError):
            limiter.request(0.5)


class TestSimulate(unittest.TestCase):
    def test_costed_trace_and_stats(self) -> None:
        result = simulate(TokenBucket(1.0, 4), [(0.0, 3), (0.0, 2), (1.0, 2), 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True, False])
        self.assertEqual(result.decisions[1].cost, 2.0)
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(result.rejection_rate, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_before_mutation(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_invalid_trace_items(self) -> None:
        for trace in ([(0.0, 0)], [(0.0, 1, 2)], [math.inf], ["0"]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(1, 1.0), trace)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.5, 2.0, 2.0, 2.0, 7.3]
        first = simulate(SlidingWindowCounter(2, 1.0), trace)
        second = simulate(SlidingWindowCounter(2, 1.0), trace)
        self.assertEqual(first, second)

    def test_no_wall_clock_or_third_party_imports(self) -> None:
        tree = ast.parse(inspect.getsource(module))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("time", imported)
        self.assertNotIn("datetime", imported)
        self.assertLessEqual(imported, {"__future__", "math", "collections", "dataclasses", "typing"})


if __name__ == "__main__":
    unittest.main()
