import math
import sys
import unittest

from repo_ready.rate_limit_sim_d26o7c_100 import (
    MAX_CAPACITY,
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

BAD_NUMBERS = (
    None,
    "1",
    "",
    True,
    math.nan,
    math.inf,
    -math.inf,
    10**400,
    2**53 + 1,
)
BAD_CAPACITIES = (None, "1", True, 1.0, 0, -1, MAX_CAPACITY + 1)
LIMITERS = (lambda: TokenBucket(1, 1.0), lambda: SlidingWindowCounter(1, 1.0))


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_and_stats(self) -> None:
        result = simulate(TokenBucket(3, 1.0), [0.0] * 5)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, True, False, False]
        )
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0, 0])
        self.assertEqual([d.retry_after_s for d in result.decisions], [0, 0, 0, 1, 1])
        self.assertEqual((result.total, result.allowed, result.rejected), (5, 3, 2))
        self.assertEqual(result.rejection_rate, 0.4)
        self.assertEqual(result.max_retry_after_s, 1.0)

    def test_partial_refill_and_cap(self) -> None:
        bucket = TokenBucket(3, 1.0)
        simulate(bucket, [0.0] * 3)
        self.assertEqual(bucket.allow(0.5), Decision(0.5, False, 0.5, 0.5))
        self.assertEqual(bucket.allow(1.0), Decision(1.0, True, 0.0, 0.0))
        self.assertEqual(bucket.allow(100.0).remaining, 2.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(1, 1.0)
        result = simulate(bucket, [k * 0.125 for k in range(9)])
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] + [False] * 7 + [True]
        )
        bucket = TokenBucket(1, 4.0)
        bucket.allow(0.0)
        self.assertFalse(bucket.allow(math.nextafter(0.25, 0.0)).allowed)
        self.assertTrue(bucket.allow(0.25).allowed)

    def test_retry_after_is_sufficient(self) -> None:
        for start in (-1e9, 0.0, 0.7, 1e9):
            for rate in (0.3, 3.0, 10.0, 1e6):
                with self.subTest(start=start, rate=rate):
                    bucket = TokenBucket(1, rate)
                    bucket.allow(start)
                    denied = bucket.allow(start)
                    self.assertFalse(denied.allowed)
                    self.assertTrue(bucket.allow(start + denied.retry_after_s).allowed)

    def test_retry_after_value(self) -> None:
        bucket = TokenBucket(1, 10.0)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.1)

    def test_unreachable_retry_is_infinite(self) -> None:
        for bucket, now in (
            (TokenBucket(1, 5e-324), 0.0),
            (TokenBucket(1, 1.0), sys.float_info.max),
        ):
            bucket.allow(now)
            self.assertEqual(bucket.allow(now).retry_after_s, math.inf)

    def test_parameter_limits(self) -> None:
        self.assertTrue(TokenBucket(1, 5e-324).allow(0.0).allowed)
        self.assertTrue(TokenBucket(1, sys.float_info.max).allow(0.0).allowed)
        big = TokenBucket(MAX_CAPACITY, 1)
        self.assertEqual(big.allow(0).remaining, MAX_CAPACITY - 1)

    def test_invalid_parameters(self) -> None:
        for bad in BAD_CAPACITIES:
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(bad, 1.0)
        for bad in (*BAD_NUMBERS, 0, 0.0, -5e-324):
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(1, bad)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_weighting_and_retry(self) -> None:
        counter = SlidingWindowCounter(4, 8.0)
        result = simulate(counter, [0.0] * 5)
        self.assertEqual([d.remaining for d in result.decisions], [3, 2, 1, 0, 0])
        self.assertEqual(result.rejected, 1)
        self.assertEqual(result.decisions[-1].retry_after_s, 10.0)
        self.assertEqual(counter.allow(8.0), Decision(8.0, False, 2.0, 0.0))
        self.assertEqual(counter.allow(10.0), Decision(10.0, True, 0.0, 0.0))
        self.assertEqual(counter.allow(10.0), Decision(10.0, False, 2.0, 0.0))
        self.assertEqual(counter.allow(12.0), Decision(12.0, True, 0.0, 0.0))

    def test_fractional_remaining(self) -> None:
        counter = SlidingWindowCounter(4, 8.0)
        simulate(counter, [0.0] * 4)
        self.assertEqual(counter.allow(11.0).remaining, 0.5)

    def test_retry_at_window_boundary(self) -> None:
        counter = SlidingWindowCounter(2, 8.0)
        simulate(counter, [0.0, 0.0, 12.0])
        self.assertEqual(counter.allow(12.0).retry_after_s, 4.0)
        self.assertTrue(counter.allow(16.0).allowed)

    def test_limit_one(self) -> None:
        counter = SlidingWindowCounter(1, 10.0)
        counter.allow(0.0)
        self.assertEqual(counter.allow(5.0).retry_after_s, 15.0)
        self.assertFalse(counter.allow(math.nextafter(20.0, 0.0)).allowed)
        self.assertTrue(counter.allow(20.0).allowed)

    def test_skipped_windows_and_negative_time(self) -> None:
        counter = SlidingWindowCounter(4, 8.0)
        simulate(counter, [-5.0] * 4)
        self.assertEqual(counter.allow(100.0).remaining, 3.0)

    def test_retry_after_is_sufficient(self) -> None:
        for start in (-1e9, 0.3, 1e9):
            for window in (0.1, 0.7, 60.0):
                with self.subTest(start=start, window=window):
                    counter = SlidingWindowCounter(3, window)
                    denied = simulate(counter, [start] * 4).decisions[-1]
                    self.assertFalse(denied.allowed)
                    self.assertTrue(counter.allow(start + denied.retry_after_s).allowed)

    def test_parameter_limits(self) -> None:
        self.assertTrue(SlidingWindowCounter(1, 5e-324).allow(1.0).allowed)
        big = SlidingWindowCounter(MAX_CAPACITY, sys.float_info.max)
        self.assertEqual(big.allow(0.0).remaining, MAX_CAPACITY - 1)

    def test_invalid_parameters(self) -> None:
        for bad in BAD_CAPACITIES:
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(bad, 1.0)
        for bad in (*BAD_NUMBERS, 0, 0.0, -5e-324):
            with self.subTest(window=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(1, bad)


class TestTraceValidation(unittest.TestCase):
    def test_invalid_timestamps(self) -> None:
        for make in LIMITERS:
            for bad in BAD_NUMBERS:
                with self.subTest(bad=bad):
                    limiter = make()
                    with self.assertRaises(ValueError):
                        limiter.allow(bad)
                    with self.assertRaises(ValueError):
                        simulate(limiter, [0.0, bad])
                    self.assertIsNone(limiter.last_timestamp)

    def test_timestamp_limits(self) -> None:
        trace = (-sys.float_info.max, 2**53, sys.float_info.max)
        for make in LIMITERS:
            self.assertEqual(simulate(make(), trace).total, 3)

    def test_monotonicity(self) -> None:
        for make in LIMITERS:
            limiter = make()
            with self.assertRaises(ValueError):
                simulate(limiter, [1.0, math.nextafter(1.0, 0.0)])
            self.assertIsNone(limiter.last_timestamp)
            limiter.allow(1.0)
            with self.assertRaises(ValueError):
                limiter.allow(0.5)
            with self.assertRaises(ValueError):
                simulate(limiter, [0.5])
            self.assertEqual(limiter.last_timestamp, 1.0)
            self.assertEqual(simulate(limiter, [1.0]).rejected, 1)

    def test_invalid_trace_container(self) -> None:
        for bad in (None, 1.0, "12", b"12", bytearray(b"1"), {1.0}, {}, [], ()):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1, 1.0), bad)

    def test_invalid_limiter(self) -> None:
        for bad in (None, "bucket", object()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                simulate(bad, [0.0])


class TestResultRecords(unittest.TestCase):
    def test_no_rejections(self) -> None:
        result = simulate(TokenBucket(1, 1.0), [0.0])
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_invalid_decision(self) -> None:
        for args in (
            (math.nan, True, 0.0, 0.0),
            (0.0, 1, 0.0, 0.0),
            (0.0, True, 1.0, 0.0),
            (0.0, False, 0.0, 0.0),
            (0.0, False, -1.0, 0.0),
            (0.0, False, math.nan, 0.0),
            (0.0, False, "1", 0.0),
            (0.0, True, 0.0, -1.0),
            (0.0, True, 0.0, math.inf),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Decision(*args)

    def test_invalid_result(self) -> None:
        for bad in (None, [], (1,)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                SimulationResult(bad)
        with self.assertRaises(ValueError):
            SimulationResult(())


if __name__ == "__main__":
    unittest.main()
