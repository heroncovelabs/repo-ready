import ast
import inspect
import math
import unittest

from repo_ready import rate_limit_sim_d24a6_081 as module
from repo_ready.rate_limit_sim_d24a6_081 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=2, capacity=4), [0.0] * 6)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 4 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions], [3.0, 2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in report.decisions], [0.0] * 4 + [0.5] * 2)

    def test_refill_precision_and_cap(self) -> None:
        bucket = TokenBucket(rate_per_s=0.25, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        partial = bucket.acquire(1.0)
        self.assertFalse(partial.allowed)
        self.assertEqual(partial.remaining, 0.25)
        self.assertEqual(partial.retry_after_s, 3.0)
        refilled = bucket.acquire(4.0)
        self.assertTrue(refilled.allowed)
        self.assertEqual(refilled.remaining, 0.0)
        capped = bucket.acquire(1000.0)
        self.assertTrue(capped.allowed)
        self.assertEqual(capped.remaining, 1.0)

    def test_retry_after_is_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=3, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.7 / 3)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        report = simulate(SlidingWindowCounter(limit=4, window_s=10), [1.0] * 5)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in report.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])

    def test_retry_after_spanning_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.acquire(1.0)
        denied = limiter.acquire(1.0)
        # Next window starts at 10; previous count 4 must decay to 3 (2.5 s in).
        self.assertEqual(denied.retry_after_s, 11.5)
        self.assertFalse(limiter.acquire(12.0).allowed)
        allowed = limiter.acquire(12.5)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.remaining, 0.0)

    def test_retry_after_within_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        simulate(limiter, [1.0] * 4 + [12.5])
        denied = limiter.acquire(13.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestSimulationStats(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1, capacity=2), [0.0, 0.0, 0.0, 0.5, 2.0])
        self.assertIsInstance(report, SimulationReport)
        self.assertTrue(all(isinstance(d, Decision) for d in report.decisions))
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True])
        self.assertEqual((report.total, report.allowed, report.rejected), (5, 3, 2))
        self.assertEqual(report.rejection_rate, 0.4)
        self.assertEqual(report.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(1, 1), [])
        self.assertEqual((report.total, report.rejected, report.rejection_rate), (0, 0, 0.0))

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.35, 0.9, 1.7, 1.7, 1.7]
        self.assertEqual(
            simulate(SlidingWindowCounter(3, 1.0), trace),
            simulate(SlidingWindowCounter(3, 1.0), trace),
        )

    def test_no_wall_clock_imports(self) -> None:
        tree = ast.parse(inspect.getsource(module))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertFalse(imported & {"time", "datetime"})


class TestInvalidParameters(unittest.TestCase):
    BAD_POSITIVE = [0, -1, math.nan, math.inf, True, "1", None]

    def test_token_bucket_rejects_bad_parameters(self) -> None:
        for bad in self.BAD_POSITIVE:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1, capacity=bad)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1, capacity=0.5)

    def test_sliding_window_rejects_bad_parameters(self) -> None:
        for bad in self.BAD_POSITIVE:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0.5, window_s=1)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was consumed: the limiter still has its first token.
        self.assertIsNone(bucket.last_timestamp)
        self.assertTrue(bucket.acquire(0.0).allowed)
        with self.assertRaises(ValueError):
            simulate(bucket, [-1.0])

    def test_acquire_rejects_decreasing_and_non_finite_timestamps(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.acquire(5.0)
        for bad in [4.0, math.nan, math.inf, "6", True]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                limiter.acquire(bad)
        self.assertEqual(limiter.last_timestamp, 5.0)


if __name__ == "__main__":
    unittest.main()
