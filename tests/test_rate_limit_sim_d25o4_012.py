import math
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.rate_limit_sim_d25o4_012 import (
    RejectionStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

TINY = math.nextafter(0.0, 1.0)
NOT_NUMBERS = (None, "1", True, Decimal("1"), Fraction(1), [1.0])
NOT_FINITE = (math.nan, math.inf, -math.inf, 10**400, 2**53 + 1)


class TestParameters(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for cls in (TokenBucket, SlidingWindowCounter):
            for bad in NOT_NUMBERS:
                with self.subTest(cls=cls, bad=bad):
                    with self.assertRaises(TypeError):
                        cls(bad, 1.0)
                    with self.assertRaises(TypeError):
                        cls(1.0, bad)
                    with self.assertRaises(TypeError):
                        cls(1.0, 1.0).allow(bad)

    def test_bad_values(self) -> None:
        for cls in (TokenBucket, SlidingWindowCounter):
            for bad in (0, 0.0, -0.0, -TINY, -1) + NOT_FINITE:
                with self.subTest(cls=cls, bad=bad):
                    with self.assertRaises(ValueError):
                        cls(bad, 1.0)
                    with self.assertRaises(ValueError):
                        cls(1.0, bad)

    def test_smallest_positive_values_accepted(self) -> None:
        for cls in (TokenBucket, SlidingWindowCounter):
            cls(TINY, TINY)
        self.assertTrue(TokenBucket(1, TINY).allow(0).allowed)

    def test_bad_timestamps(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            for bad in NOT_FINITE:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    limiter.allow(bad)

    def test_largest_exact_integer_timestamp(self) -> None:
        self.assertTrue(TokenBucket(1, 1).allow(2**53).allowed)

    def test_decreasing_timestamp_leaves_state(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 10)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.allow(5.0)
                with self.assertRaises(ValueError):
                    limiter.allow(math.nextafter(5.0, 0.0))
                self.assertTrue(limiter.allow(5.0).allowed)
                self.assertFalse(limiter.allow(5.0).allowed)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        result = simulate(TokenBucket(3, 1), [0.0] * 5)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, True, False, False]
        )
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0, 0])
        self.assertEqual([d.retry_after_s for d in result.decisions], [0, 0, 0, 1, 1])
        self.assertEqual(result.stats, RejectionStats(5, 3, 2, 0.4, 2, 1.0))

    def test_partial_refill_and_cap(self) -> None:
        bucket = TokenBucket(2, 1)
        simulate(bucket, [0, 0])
        half = bucket.allow(0.5)
        self.assertEqual(
            (half.allowed, half.remaining, half.retry_after_s), (False, 0.5, 0.5)
        )
        self.assertEqual(bucket.allow(100.0).remaining, 1.0)

    def test_refill_is_decimal_exact(self) -> None:
        bucket = TokenBucket(1, 10)
        bucket.allow(0.2)
        self.assertTrue(bucket.allow(0.3).allowed)

    def test_refill_does_not_drift(self) -> None:
        bucket = TokenBucket(1, 0.1)
        result = simulate(bucket, range(11))
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] + [False] * 9 + [True]
        )
        self.assertEqual(result.decisions[1].retry_after_s, 9.0)
        self.assertEqual(result.stats.longest_rejection_streak, 9)

    def test_retry_after_is_rounded_up_and_sufficient(self) -> None:
        for start in (0.0, 1e9, -7.3):
            with self.subTest(start=start):
                bucket = TokenBucket(1, 3)
                bucket.allow(start)
                denied = bucket.allow(start)
                self.assertAlmostEqual(denied.retry_after_s, 1 / 3, places=6)
                self.assertTrue(bucket.allow(start + denied.retry_after_s).allowed)

    def test_retry_after_terminates_when_delay_dwarfs_ready_time(self) -> None:
        now = -3.3e16
        bucket = TokenBucket(1, 3e-17)
        bucket.allow(now)
        denied = bucket.allow(now)
        self.assertFalse(denied.allowed)
        self.assertTrue(math.isfinite(denied.retry_after_s))
        self.assertTrue(bucket.allow(now + denied.retry_after_s).allowed)

    def test_capacity_around_one(self) -> None:
        self.assertTrue(TokenBucket(1, 1).allow(0).allowed)
        denied = TokenBucket(math.nextafter(1.0, 0.0), 1).allow(0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, math.inf)

    def test_unrepresentable_wait_is_infinite(self) -> None:
        bucket = TokenBucket(1, TINY)
        bucket.allow(0)
        self.assertEqual(bucket.allow(0).retry_after_s, math.inf)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_then_wait_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(4, 10)
        result = simulate(limiter, [0.0] * 5)
        self.assertEqual([d.remaining for d in result.decisions], [3, 2, 1, 0, 0])
        self.assertEqual(result.decisions[-1].retry_after_s, 12.5)
        self.assertEqual(result.stats, RejectionStats(5, 4, 1, 0.2, 1, 12.5))
        early = limiter.allow(12.4)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.1)
        self.assertTrue(limiter.allow(12.5).allowed)

    def test_retry_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(4, 10)
        simulate(limiter, [0] * 4)
        result = simulate(limiter, [15, 15, 15])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [1, 0, 0])
        self.assertEqual(result.decisions[-1].retry_after_s, 2.5)
        self.assertTrue(limiter.allow(17.5).allowed)

    def test_retry_at_next_boundary(self) -> None:
        limiter = SlidingWindowCounter(2, 10)
        result = simulate(limiter, [0, 0, 15, 15])
        self.assertEqual(result.decisions[-1].retry_after_s, 5.0)
        self.assertTrue(limiter.allow(20).allowed)

    def test_limit_one_waits_two_windows(self) -> None:
        limiter = SlidingWindowCounter(1, 10)
        limiter.allow(3)
        self.assertEqual(limiter.allow(4).retry_after_s, 16.0)
        self.assertFalse(limiter.allow(19.9).allowed)
        self.assertTrue(limiter.allow(20).allowed)

    def test_idle_windows_reset(self) -> None:
        limiter = SlidingWindowCounter(1, 10)
        limiter.allow(0)
        self.assertTrue(limiter.allow(25).allowed)

    def test_negative_timestamps(self) -> None:
        limiter = SlidingWindowCounter(1, 10)
        self.assertTrue(limiter.allow(-5).allowed)
        self.assertEqual(limiter.allow(-4).retry_after_s, 14.0)

    def test_limit_below_one(self) -> None:
        denied = SlidingWindowCounter(0.5, 1).allow(0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, math.inf)
        self.assertEqual(denied.remaining, 0.5)


class TestSimulate(unittest.TestCase):
    def test_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            simulate(object(), [0])
        for bad in (None, 1.0, "12", b"12", bytearray(b"1"), {0: 1}, {0.0}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                simulate(TokenBucket(1, 1), bad)
        for entry in NOT_NUMBERS:
            with self.subTest(entry=entry), self.assertRaises(TypeError):
                simulate(TokenBucket(1, 1), [entry])

    def test_invalid_trace_leaves_limiter_unchanged(self) -> None:
        for bad in ([], [1, 0], [0, math.nan], [0, math.inf]):
            with self.subTest(bad=bad):
                bucket = TokenBucket(1, 1)
                with self.assertRaises(ValueError):
                    simulate(bucket, bad)
                self.assertTrue(bucket.allow(0).allowed)

    def test_trace_must_follow_earlier_requests(self) -> None:
        bucket = TokenBucket(1, 1)
        bucket.allow(5)
        with self.assertRaises(ValueError):
            simulate(bucket, [4])

    def test_accepts_generator_and_is_deterministic(self) -> None:
        first = simulate(TokenBucket(1, 1), (t for t in (0, 0, 1)))
        second = simulate(TokenBucket(1, 1), (0, 0, 1))
        self.assertEqual(first, second)
        self.assertEqual(first.stats.rejected, 1)


if __name__ == "__main__":
    unittest.main()
