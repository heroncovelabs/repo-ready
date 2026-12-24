import math
import unittest

from repo_ready.rate_limit_sim_m23_a06 import (
    MAX_CAPACITY,
    Decision,
    RateLimitStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = (TokenBucket, SlidingWindowCounter)


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(3, 1.0)
        got = [bucket.allow(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in got], [True, True, True, False])
        self.assertEqual([d.remaining for d in got], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in got], [0.0, 0.0, 0.0, 1.0])

    def test_partial_refill_and_retry(self) -> None:
        bucket = TokenBucket(1, 1.0)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(0.5), Decision(0.5, False, 0.5, 0.5))
        self.assertEqual(bucket.allow(1.0), Decision(1.0, True, 0.0, 0.0))

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(3, 1.0)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(100.0).remaining, 2.0)

    def test_decimal_timestamps_refill_exactly(self) -> None:
        bucket = TokenBucket(3, 10)
        for _ in range(3):
            bucket.allow(0.0)
        self.assertEqual(bucket.allow(0.3).remaining, 2.0)

    def test_small_steps_do_not_drift(self) -> None:
        bucket = TokenBucket(1, 10.0)
        bucket.allow(0.0)
        for step in range(1, 10):
            self.assertFalse(bucket.allow(step / 100).allowed)
        self.assertTrue(bucket.allow(0.1).allowed)

    def test_retry_after_is_sufficient_when_inexact(self) -> None:
        for start in (0.0, 0.7, 1e9, 1e16):
            with self.subTest(start=start):
                bucket = TokenBucket(1, 3.0)
                bucket.allow(start)
                denied = bucket.allow(start)
                self.assertFalse(denied.allowed)
                self.assertTrue(bucket.allow(start + denied.retry_after_s).allowed)

    def test_unrepresentable_retry_is_infinite(self) -> None:
        bucket = TokenBucket(1, 5e-324)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(0.0).retry_after_s, math.inf)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_decay_and_retry(self) -> None:
        window = SlidingWindowCounter(4, 10.0)
        burst = [window.allow(0.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in burst], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in burst], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(burst[-1].retry_after_s, 12.5)
        self.assertEqual(window.allow(10.0), Decision(10.0, False, 2.5, 0.0))
        self.assertEqual(window.allow(12.5), Decision(12.5, True, 0.0, 0.0))
        self.assertEqual(window.allow(12.5), Decision(12.5, False, 2.5, 0.0))
        self.assertEqual(window.allow(15.0), Decision(15.0, True, 0.0, 0.0))

    def test_skipped_window_forgets_history(self) -> None:
        window = SlidingWindowCounter(4, 10.0)
        for _ in range(4):
            window.allow(0.0)
        self.assertEqual(window.allow(25.0).remaining, 3.0)

    def test_negative_timestamps(self) -> None:
        window = SlidingWindowCounter(1, 10)
        self.assertTrue(window.allow(-5.0).allowed)
        self.assertEqual(window.allow(-5.0).retry_after_s, 15.0)
        self.assertFalse(window.allow(9.999).allowed)
        self.assertTrue(window.allow(10.0).allowed)

    def test_retry_after_is_sufficient_when_inexact(self) -> None:
        window = SlidingWindowCounter(3, 0.7)
        for _ in range(3):
            window.allow(0.1)
        denied = window.allow(0.1)
        self.assertTrue(window.allow(0.1 + denied.retry_after_s).allowed)


class TestValidation(unittest.TestCase):
    def test_count_limits(self) -> None:
        for cls in LIMITERS:
            for good in (1, MAX_CAPACITY):
                cls(good, 1.0)
            for bad in (0, -1, MAX_CAPACITY + 1):
                with self.subTest(cls=cls, bad=bad), self.assertRaises(ValueError):
                    cls(bad, 1.0)
            for wrong in (1.0, True, "1", None):
                with self.subTest(cls=cls, wrong=wrong), self.assertRaises(TypeError):
                    cls(wrong, 1.0)

    def test_rate_and_window_limits(self) -> None:
        for cls in LIMITERS:
            for good in (5e-324, 1, 1e308):
                cls(1, good)
            for bad in (0, 0.0, -5e-324, -1, math.inf, math.nan, 10**400):
                with self.subTest(cls=cls, bad=bad), self.assertRaises(ValueError):
                    cls(1, bad)
            for wrong in (True, "1", None):
                with self.subTest(cls=cls, wrong=wrong), self.assertRaises(TypeError):
                    cls(1, wrong)

    def test_bad_timestamps_leave_state_unchanged(self) -> None:
        for cls in LIMITERS:
            limiter = cls(2, 1.0)
            limiter.allow(5.0)
            for bad in (4.999, math.nan, math.inf, -math.inf, 10**400):
                with self.subTest(cls=cls, bad=bad), self.assertRaises(ValueError):
                    limiter.allow(bad)
            for wrong in (True, "6", None):
                with self.subTest(cls=cls, wrong=wrong), self.assertRaises(TypeError):
                    limiter.allow(wrong)
            self.assertTrue(limiter.allow(5.0).allowed)

    def test_simulate_rejects_bad_values(self) -> None:
        for bad in ([], (), [1.0, 0.0], [0.0, math.nan], [10**400]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1, 1), bad)

    def test_simulate_rejects_wrong_types(self) -> None:
        for bad in (None, 1.0, "12", b"12", bytearray(b"1"), {1.0}, {1.0: 2},
                    [0.0, "1"], [True]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                simulate(TokenBucket(1, 1), bad)
        with self.assertRaises(TypeError):
            simulate(object(), [0.0])


class TestSimulate(unittest.TestCase):
    def test_decisions_and_stats(self) -> None:
        result = simulate(TokenBucket(3, 1.0), [0, 0, 0, 0, 0.5, 1])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, True],
        )
        self.assertEqual(result.stats, RateLimitStats(6, 4, 2, 2 / 6, 1.0))

    def test_single_request_from_generator(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1), (t for t in [0.0]))
        self.assertEqual(result.stats, RateLimitStats(1, 1, 0, 0.0, 0.0))

    def test_uses_fresh_state_and_is_deterministic(self) -> None:
        for cls in LIMITERS:
            with self.subTest(cls=cls):
                limiter = cls(1, 1.0)
                limiter.allow(100.0)
                first = simulate(limiter, [0.0, 0.0])
                self.assertEqual(first, simulate(limiter, [0.0, 0.0]))
                self.assertEqual(first.stats.rejected, 1)
                self.assertFalse(limiter.allow(100.0).allowed)


if __name__ == "__main__":
    unittest.main()
