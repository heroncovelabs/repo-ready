import math
import unittest
from fractions import Fraction

from repo_ready.rate_limit_sim_d24e1_042 import (
    Decision,
    RateLimitStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LIMITERS = (TokenBucket, SlidingWindowCounter)
TINY = 5e-324


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_and_stats(self) -> None:
        result = simulate(TokenBucket(5, 1), [0.0] * 6)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False])
        self.assertEqual(
            [d.remaining for d in result.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0]
        )
        self.assertEqual(result.decisions[-1], Decision(0.0, False, 1.0, 0.0))
        self.assertEqual(result.stats, RateLimitStats(6, 5, 1, 1 / 6, 1.0))

    def test_partial_refill_and_retry_after(self) -> None:
        result = simulate(TokenBucket(1, 10), [0.0, 0.05, 0.1])
        self.assertEqual(result.decisions[1], Decision(0.05, False, 0.05, 0.5))
        self.assertTrue(result.decisions[2].allowed)

    def test_both_sides_of_refill_boundary(self) -> None:
        result = simulate(TokenBucket(1, 1), [0.0, 0.999, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertEqual(result.decisions[1].retry_after_s, 0.001)

    def test_refill_has_no_float_drift(self) -> None:
        self.assertEqual(simulate(TokenBucket(1, 1), [0.7, 1.7]).stats.rejected, 0)
        trace = [i / 10 for i in range(100)]
        self.assertEqual(simulate(TokenBucket(1, 10), trace).stats.rejected, 0)

    def test_refill_is_capped_at_capacity(self) -> None:
        result = simulate(TokenBucket(2, 1), [0, 100])
        self.assertEqual(result.decisions[1].remaining, 1.0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_retry_after_rounds_up(self) -> None:
        bucket = TokenBucket(1, 3)
        bucket.allow(0.0)
        wait = bucket.allow(0.0).retry_after_s
        self.assertGreaterEqual(Fraction(repr(wait)), Fraction(1, 3))
        self.assertAlmostEqual(wait, 1 / 3)
        self.assertTrue(bucket.allow(wait).allowed)

    def test_capacity_around_one(self) -> None:
        self.assertEqual(
            TokenBucket(0.5, 1).allow(0), Decision(0.0, False, math.inf, 0.5)
        )
        self.assertTrue(TokenBucket(1, 1).allow(0).allowed)

    def test_wait_beyond_float_range_is_infinite(self) -> None:
        result = simulate(TokenBucket(1, TINY), [0, 0])
        self.assertEqual(result.decisions[1].retry_after_s, math.inf)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_then_wait_into_next_window(self) -> None:
        result = simulate(SlidingWindowCounter(4, 10), [0, 0, 0, 0, 0, 12.4, 12.5])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, True, False, False, True],
        )
        self.assertEqual(
            [d.remaining for d in result.decisions[:5]], [3.0, 2.0, 1.0, 0.0, 0.0]
        )
        self.assertEqual(result.decisions[4].retry_after_s, 12.5)
        self.assertEqual(result.decisions[5].retry_after_s, 0.1)
        self.assertEqual(result.decisions[6].remaining, 0.0)
        self.assertEqual(result.stats, RateLimitStats(7, 5, 2, 2 / 7, 12.5))

    def test_retry_within_current_window(self) -> None:
        result = simulate(SlidingWindowCounter(4, 10), [0, 0, 0, 0, 15, 15, 15, 17.5])
        self.assertEqual(result.decisions[6], Decision(15.0, False, 2.5, 0.0))
        self.assertTrue(result.decisions[7].allowed)

    def test_retry_at_window_boundary(self) -> None:
        result = simulate(SlidingWindowCounter(2, 10), [0, 10, 10, 20])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertEqual(result.decisions[2].retry_after_s, 10.0)

    def test_limit_of_one_needs_two_windows(self) -> None:
        result = simulate(SlidingWindowCounter(1, 10), [0, 0, 10, 20])
        self.assertEqual([d.retry_after_s for d in result.decisions], [0, 20, 10, 0])

    def test_idle_windows_clear_history(self) -> None:
        result = simulate(SlidingWindowCounter(2, 10), [0, 0, 25])
        self.assertEqual(result.decisions[2].remaining, 1.0)

    def test_negative_timestamps(self) -> None:
        result = simulate(SlidingWindowCounter(1, 10), [-5, -5])
        self.assertEqual(result.decisions[1].retry_after_s, 15.0)

    def test_limit_below_one_never_admits(self) -> None:
        decision = SlidingWindowCounter(0.5, 10).allow(0)
        self.assertEqual(decision, Decision(0.0, False, math.inf, 0.5))


class TestValidation(unittest.TestCase):
    def test_constructor_values(self) -> None:
        for cls in LIMITERS:
            for bad in (0, -TINY, -1, math.nan, math.inf, -math.inf, 10**400):
                with self.subTest(cls=cls, bad=bad):
                    with self.assertRaises(ValueError):
                        cls(bad, 1)
                    with self.assertRaises(ValueError):
                        cls(1, bad)
            cls(TINY, TINY)

    def test_constructor_types(self) -> None:
        for cls in LIMITERS:
            for bad in (None, "1", True, Fraction(1)):
                with self.subTest(cls=cls, bad=bad):
                    with self.assertRaises(TypeError):
                        cls(bad, 1)
                    with self.assertRaises(TypeError):
                        cls(1, bad)

    def test_allow_rejects_bad_timestamps_without_changing_state(self) -> None:
        for cls in LIMITERS:
            limiter = cls(2, 1)
            limiter.allow(5)
            for bad in (4.999, math.nan, math.inf, 10**400):
                with self.subTest(cls=cls, bad=bad), self.assertRaises(ValueError):
                    limiter.allow(bad)
            for bad in (None, "6", False):
                with self.subTest(cls=cls, bad=bad), self.assertRaises(TypeError):
                    limiter.allow(bad)
            self.assertTrue(limiter.allow(5).allowed)

    def test_invalid_trace_is_not_partially_applied(self) -> None:
        bucket = TokenBucket(1, 1)
        for trace, error in (
            ([], ValueError),
            ([1, 0], ValueError),
            ([0, math.nan], ValueError),
            ([0, "1"], TypeError),
            ([0, True], TypeError),
        ):
            with self.subTest(trace=trace), self.assertRaises(error):
                simulate(bucket, trace)
        self.assertTrue(bucket.allow(-10).allowed)

    def test_trace_must_not_precede_limiter_state(self) -> None:
        bucket = TokenBucket(1, 1)
        bucket.allow(5)
        with self.assertRaises(ValueError):
            simulate(bucket, [4])
        self.assertFalse(simulate(bucket, (5,)).decisions[0].allowed)

    def test_simulate_argument_types(self) -> None:
        for bad in (None, 1, "12", b"12", bytearray(b"1"), {1.0}, iter([1.0])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                simulate(TokenBucket(1, 1), bad)
        for bad in (None, "bucket", TokenBucket):
            with self.subTest(limiter=bad), self.assertRaises(TypeError):
                simulate(bad, [0])


if __name__ == "__main__":
    unittest.main()
