import ast
import inspect
import math
import unittest

from repo_ready import rate_limit_sim_d25o1_131 as mod
from repo_ready.rate_limit_sim_d25o1_131 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2, initial_tokens=0)
        for step in range(11):
            bucket.try_acquire(step * 0.01, cost=2)  # denied while refilling
        self.assertAlmostEqual(bucket.tokens, 1.0, places=9)
        decision = bucket.try_acquire(0.2, cost=2)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate=100.0, capacity=3)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.try_acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        decision = TokenBucket(rate=1.0, capacity=1).try_acquire(0.0)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate": 0, "capacity": 1},
            {"rate": -1.0, "capacity": 1},
            {"rate": math.nan, "capacity": 1},
            {"rate": 1.0, "capacity": 0},
            {"rate": 1.0, "capacity": math.inf},
            {"rate": True, "capacity": 1},
            {"rate": "1", "capacity": 1},
            {"rate": 1.0, "capacity": 2, "initial_tokens": 3},
            {"rate": 1.0, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_requests(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(-1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        self.assertEqual(bucket.tokens, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(5.0)
        # At t=12.5 the previous window weighs 0.75 -> estimate 3.0.
        decision = limiter.try_acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.try_acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(5.0)
        denied = limiter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        # Estimate drops to 3 once the previous weight reaches 0.75.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.try_acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.try_acquire(0.0)
        limiter.try_acquire(0.0)
        denied = limiter.try_acquire(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; weight of 2 must decay to 1 -> t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.try_acquire(14.9).allowed)
        self.assertTrue(limiter.try_acquire(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.try_acquire(0.0)
        decision = limiter.try_acquire(2.0)
        self.assertTrue(decision.allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1.0},
            {"limit": -2, "window_s": 1.0},
            {"limit": 1, "window_s": 0.0},
            {"limit": 1, "window_s": math.inf},
            {"limit": 1, "window_s": None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).try_acquire(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 5.0)
        self.assertIsNone(bucket.last_timestamp)

    def test_trace_before_previous_request_fails_closed(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [2.0, 4.0])
        self.assertEqual(limiter.last_timestamp, 3.0)

    def test_invalid_trace_values(self) -> None:
        for trace in ([math.nan], [math.inf], [-1.0], ["1"], [True]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(rate=1.0, capacity=1), trace)

    def test_invalid_cost(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1), [0.0], cost=-1)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 0.5, 3.0, 3.0, 3.0, 3.0]
        first = simulate(TokenBucket(rate=1.0, capacity=3), trace)
        second = simulate(TokenBucket(rate=1.0, capacity=3), trace)
        self.assertEqual(first, second)
        self.assertEqual(
            [d.allowed for d in first.decisions],
            [True, True, True, False, False, True, True, True, False],
        )
        self.assertAlmostEqual(first.max_retry_after_s, 1.0)

    def test_no_wall_clock_or_third_party_imports(self) -> None:
        tree = ast.parse(inspect.getsource(mod))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported <= {"__future__", "math", "collections", "dataclasses", "typing"})


if __name__ == "__main__":
    unittest.main()
