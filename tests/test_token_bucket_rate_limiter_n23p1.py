import math
import unittest

from repo_ready.token_bucket_rate_limiter_n23p1 import TokenBucketRateLimiter


class ConstructionTest(unittest.TestCase):
    def test_starts_full(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=5, refill_rate=1)
        self.assertEqual(bucket.available(0.0), 5.0)

    def test_exposes_configuration(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=5, refill_rate=2.5)
        self.assertEqual(bucket.capacity, 5.0)
        self.assertEqual(bucket.refill_rate, 2.5)

    def test_zero_refill_rate_is_allowed(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=0)
        self.assertTrue(bucket.try_acquire(0.0))
        self.assertTrue(bucket.try_acquire(0.0))
        self.assertFalse(bucket.try_acquire(1_000_000.0))

    def test_start_offset_is_respected(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1, start=100.0)
        self.assertTrue(bucket.try_acquire(100.0))
        self.assertFalse(bucket.try_acquire(100.5))
        self.assertTrue(bucket.try_acquire(101.0))

    def test_rejects_non_numeric_arguments(self) -> None:
        for kwargs in (
            {"capacity": "5", "refill_rate": 1},
            {"capacity": 5, "refill_rate": None},
            {"capacity": 5, "refill_rate": 1, "start": "0"},
            {"capacity": True, "refill_rate": 1},
            {"capacity": 5, "refill_rate": False},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                TokenBucketRateLimiter(**kwargs)  # type: ignore[arg-type]

    def test_rejects_non_finite_arguments(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucketRateLimiter(capacity=value, refill_rate=1)
                with self.assertRaises(ValueError):
                    TokenBucketRateLimiter(capacity=5, refill_rate=value)
                with self.assertRaises(ValueError):
                    TokenBucketRateLimiter(capacity=5, refill_rate=1, start=value)

    def test_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -1, -0.5):
            with self.subTest(capacity=capacity), self.assertRaisesRegex(
                ValueError, "capacity must be > 0"
            ):
                TokenBucketRateLimiter(capacity=capacity, refill_rate=1)

    def test_rejects_negative_refill_rate(self) -> None:
        with self.assertRaisesRegex(ValueError, "refill_rate must be >= 0"):
            TokenBucketRateLimiter(capacity=1, refill_rate=-0.1)


class TryAcquireTest(unittest.TestCase):
    def test_drains_full_bucket_then_rejects(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=3, refill_rate=1)
        results = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual(results, [True, True, True, False])

    def test_rejection_does_not_consume_tokens(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1)
        self.assertTrue(bucket.try_acquire(0.0, tokens=1.5))
        self.assertFalse(bucket.try_acquire(0.0, tokens=1.0))
        self.assertAlmostEqual(bucket.available(0.0), 0.5)

    def test_refills_at_rate(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=2)
        self.assertTrue(bucket.try_acquire(0.0, tokens=2))
        self.assertFalse(bucket.try_acquire(0.25))
        self.assertTrue(bucket.try_acquire(0.5))
        self.assertFalse(bucket.try_acquire(0.5))

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=10)
        self.assertTrue(bucket.try_acquire(0.0))
        self.assertEqual(bucket.available(1_000.0), 2.0)
        self.assertTrue(bucket.try_acquire(1_000.0, tokens=2))
        self.assertFalse(bucket.try_acquire(1_000.0))

    def test_fractional_tokens(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=4)
        self.assertTrue(bucket.try_acquire(0.0, tokens=0.5))
        self.assertAlmostEqual(bucket.available(0.0), 0.5)
        self.assertTrue(bucket.try_acquire(0.0, tokens=0.5))
        self.assertFalse(bucket.try_acquire(0.0, tokens=0.25))
        self.assertTrue(bucket.try_acquire(0.0625, tokens=0.25))

    def test_exact_available_amount_is_accepted(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1)
        self.assertTrue(bucket.try_acquire(0.0, tokens=1))
        self.assertTrue(bucket.try_acquire(1.0, tokens=1))

    def test_identical_inputs_give_identical_outputs(self) -> None:
        schedule = [0.0, 0.1, 0.2, 0.9, 1.0, 1.05, 2.5, 2.5, 3.0]

        def run() -> list[bool]:
            bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1.5)
            return [bucket.try_acquire(t) for t in schedule]

        self.assertEqual(run(), run())

    def test_rejects_non_positive_tokens(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1)
        for tokens in (0, -1):
            with self.subTest(tokens=tokens), self.assertRaisesRegex(
                ValueError, "tokens must be > 0"
            ):
                bucket.try_acquire(0.0, tokens=tokens)

    def test_rejects_tokens_above_capacity(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1)
        with self.assertRaisesRegex(ValueError, "exceeds bucket capacity"):
            bucket.try_acquire(0.0, tokens=2.5)

    def test_rejects_non_numeric_tokens(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1)
        for tokens in ("1", None, True):
            with self.subTest(tokens=tokens), self.assertRaises(TypeError):
                bucket.try_acquire(0.0, tokens=tokens)  # type: ignore[arg-type]

    def test_rejects_non_finite_tokens(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1)
        for tokens in (float("nan"), float("inf")):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, tokens=tokens)


class MonotonicTimeTest(unittest.TestCase):
    def test_equal_timestamps_are_allowed(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1)
        self.assertTrue(bucket.try_acquire(5.0))
        self.assertFalse(bucket.try_acquire(5.0))

    def test_going_backwards_raises_in_try_acquire(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1, start=10.0)
        with self.assertRaisesRegex(ValueError, "must not go backwards"):
            bucket.try_acquire(9.999)

    def test_going_backwards_raises_in_available(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1)
        bucket.available(3.0)
        with self.assertRaisesRegex(ValueError, "must not go backwards"):
            bucket.available(2.0)

    def test_going_backwards_raises_in_time_until_available(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1)
        bucket.try_acquire(4.0)
        with self.assertRaisesRegex(ValueError, "must not go backwards"):
            bucket.time_until_available(3.0)

    def test_rejected_backwards_call_leaves_state_unchanged(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1)
        bucket.try_acquire(10.0, tokens=2)
        with self.assertRaises(ValueError):
            bucket.try_acquire(5.0)
        self.assertFalse(bucket.try_acquire(10.5))
        self.assertTrue(bucket.try_acquire(11.0))

    def test_rejects_invalid_now(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1)
        for now in ("1.0", None, True):
            with self.subTest(now=now), self.assertRaises(TypeError):
                bucket.try_acquire(now)  # type: ignore[arg-type]
        for now in (float("nan"), float("inf")):
            with self.subTest(now=now), self.assertRaises(ValueError):
                bucket.try_acquire(now)

    def test_integer_timestamps_are_accepted(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1)
        self.assertTrue(bucket.try_acquire(0))
        self.assertTrue(bucket.try_acquire(1))


class AvailableTest(unittest.TestCase):
    def test_reports_without_consuming(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=4, refill_rate=1)
        self.assertEqual(bucket.available(0.0), 4.0)
        self.assertEqual(bucket.available(0.0), 4.0)
        self.assertTrue(bucket.try_acquire(0.0, tokens=4))

    def test_reports_refilled_amount(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=4, refill_rate=2)
        bucket.try_acquire(0.0, tokens=4)
        self.assertAlmostEqual(bucket.available(0.5), 1.0)
        self.assertAlmostEqual(bucket.available(1.0), 2.0)

    def test_zero_refill_never_grows(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=3, refill_rate=0)
        bucket.try_acquire(0.0, tokens=2)
        self.assertEqual(bucket.available(100.0), 1.0)


class TimeUntilAvailableTest(unittest.TestCase):
    def test_zero_when_already_available(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1)
        self.assertEqual(bucket.time_until_available(0.0, tokens=2), 0.0)

    def test_waits_for_deficit(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=2)
        bucket.try_acquire(0.0, tokens=2)
        self.assertAlmostEqual(bucket.time_until_available(0.0), 0.5)
        self.assertAlmostEqual(bucket.time_until_available(0.25), 0.25)

    def test_wait_time_is_consistent_with_try_acquire(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=3, refill_rate=0.5)
        bucket.try_acquire(0.0, tokens=3)
        wait = bucket.time_until_available(0.0, tokens=2)
        self.assertAlmostEqual(wait, 4.0)
        self.assertFalse(bucket.try_acquire(wait - 0.01, tokens=2))
        self.assertTrue(bucket.try_acquire(wait, tokens=2))

    def test_infinite_when_zero_refill_and_insufficient(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=0)
        bucket.try_acquire(0.0)
        self.assertTrue(math.isinf(bucket.time_until_available(50.0)))

    def test_zero_refill_with_tokens_available_is_zero(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=0)
        self.assertEqual(bucket.time_until_available(0.0), 0.0)

    def test_does_not_consume(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=1, refill_rate=1)
        bucket.try_acquire(0.0)
        bucket.time_until_available(0.5)
        self.assertAlmostEqual(bucket.available(0.5), 0.5)

    def test_rejects_invalid_tokens(self) -> None:
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=1)
        with self.assertRaises(ValueError):
            bucket.time_until_available(0.0, tokens=0)
        with self.assertRaises(ValueError):
            bucket.time_until_available(0.0, tokens=3)
        with self.assertRaises(TypeError):
            bucket.time_until_available(0.0, tokens="1")  # type: ignore[arg-type]


class LongRunTest(unittest.TestCase):
    def test_steady_rate_admits_expected_count(self) -> None:
        # One request every 0.1s against a 5 req/s bucket with burst 2.
        bucket = TokenBucketRateLimiter(capacity=2, refill_rate=5)
        admitted = 0
        for i in range(1, 101):
            if bucket.try_acquire(i * 0.1):
                admitted += 1
        # Refill is 0.5 tokens per request interval. The full burst covers
        # t=0.1, 0.2, 0.3 (3 accepts); t=0.4 is rejected, then accept/reject
        # alternate, so the odd tenths 0.5..9.9 are accepted (48 accepts).
        self.assertEqual(admitted, 3 + 48)


if __name__ == "__main__":
    unittest.main()
