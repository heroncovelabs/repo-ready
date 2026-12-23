import unittest

from repo_ready.token_bucket_rate_limiter_m23p1 import AcquireResult, TokenBucket


class TestTokenBucketAcquire(unittest.TestCase):
    def test_starts_full(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1, start=0.0)
        self.assertEqual(bucket.available(0.0), 3.0)

    def test_default_start_is_zero(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=1)
        self.assertEqual(bucket.available(0.0), 2.0)

    def test_allowed_acquires_drain_bucket(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        self.assertEqual(bucket.try_acquire(0.0), AcquireResult(True, 2.0, 0.0))
        self.assertEqual(bucket.try_acquire(0.0), AcquireResult(True, 1.0, 0.0))
        self.assertEqual(bucket.try_acquire(0.0), AcquireResult(True, 0.0, 0.0))

    def test_denied_when_empty_reports_retry_after(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        for _ in range(3):
            bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(0.0), AcquireResult(False, 0.0, 1.0))

    def test_denied_request_takes_nothing(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1)
        bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(0.25).allowed)
        self.assertEqual(bucket.available(0.25), 0.25)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_refill_is_continuous(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        for _ in range(3):
            bucket.try_acquire(0.0)
        self.assertEqual(bucket.available(0.5), 0.5)
        self.assertEqual(bucket.available(1.0), 1.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.available(100.0), 3.0)

    def test_fractional_rate(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=0.5)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(1.0), AcquireResult(False, 0.5, 1.0))
        self.assertEqual(bucket.try_acquire(2.0), AcquireResult(True, 0.0, 0.0))

    def test_multi_token_cost(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        self.assertEqual(bucket.try_acquire(0.0, tokens=2), AcquireResult(True, 1.0, 0.0))
        self.assertEqual(bucket.try_acquire(0.0, tokens=2), AcquireResult(False, 1.0, 1.0))

    def test_cost_equal_to_capacity_allowed_when_full(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=2)
        self.assertEqual(bucket.try_acquire(0.0, tokens=3), AcquireResult(True, 0.0, 0.0))
        self.assertEqual(bucket.try_acquire(1.0, tokens=3), AcquireResult(False, 2.0, 0.5))

    def test_same_timestamp_is_allowed(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1, start=5.0)
        self.assertTrue(bucket.try_acquire(5.0).allowed)
        self.assertFalse(bucket.try_acquire(5.0).allowed)

    def test_deterministic_replay(self) -> None:
        times = [0.0, 0.1, 0.2, 0.9, 1.5, 1.5, 3.0]

        def run() -> list[AcquireResult]:
            bucket = TokenBucket(capacity=2, refill_rate=1.5)
            return [bucket.try_acquire(t) for t in times]

        self.assertEqual(run(), run())


class TestTimeUntil(unittest.TestCase):
    def test_zero_when_enough_tokens(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=1)
        self.assertEqual(bucket.time_until(0.0), 0.0)

    def test_wait_for_missing_tokens(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=2)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.time_until(0.0), 0.5)
        self.assertEqual(bucket.time_until(0.25), 0.25)

    def test_does_not_consume(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.time_until(0.5, tokens=1), 0.5)
        self.assertEqual(bucket.available(0.5), 0.5)

    def test_multi_token_wait(self) -> None:
        bucket = TokenBucket(capacity=4, refill_rate=2)
        self.assertEqual(bucket.time_until(0.0, tokens=4), 0.0)
        bucket.try_acquire(0.0, tokens=4)
        self.assertEqual(bucket.time_until(0.0, tokens=3), 1.5)


class TestTimestampValidation(unittest.TestCase):
    def test_backwards_timestamp_raises(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1)
        bucket.try_acquire(2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(1.9)
        with self.assertRaises(ValueError):
            bucket.available(1.0)
        with self.assertRaises(ValueError):
            bucket.time_until(1.0)

    def test_rejected_backwards_call_changes_nothing(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1)
        bucket.try_acquire(2.0)
        with self.assertRaises(ValueError):
            bucket.available(0.0)
        self.assertEqual(bucket.available(2.5), 0.5)

    def test_non_finite_now_raises(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.available(bad)

    def test_non_numeric_now_raises(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1)
        for bad in ("1.0", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.try_acquire(bad)  # type: ignore[arg-type]

    def test_integer_timestamps_accepted(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=1)
        bucket.try_acquire(0)
        self.assertEqual(bucket.available(1), 2.0)


class TestConstructorValidation(unittest.TestCase):
    def test_properties(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate=2.5)
        self.assertEqual(bucket.capacity, 5.0)
        self.assertEqual(bucket.refill_rate, 2.5)

    def test_capacity_must_be_positive_finite(self) -> None:
        for bad in (0, -1, float("nan"), float("inf"), True, "3", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(capacity=bad, refill_rate=1)  # type: ignore[arg-type]

    def test_refill_rate_must_be_positive_finite(self) -> None:
        for bad in (0.0, -0.5, float("nan"), float("inf"), False, "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_start_must_be_finite_number(self) -> None:
        for bad in (float("nan"), float("-inf"), True, "0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(capacity=1, refill_rate=1, start=bad)  # type: ignore[arg-type]

    def test_arguments_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucket(1, 1)  # type: ignore[misc]


class TestTokensValidation(unittest.TestCase):
    def test_tokens_must_be_positive(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        for bad in (0, -1, float("nan"), True, "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, tokens=bad)  # type: ignore[arg-type]

    def test_tokens_above_capacity_raise(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, tokens=3.5)
        with self.assertRaises(ValueError):
            bucket.time_until(0.0, tokens=4)

    def test_invalid_tokens_leave_bucket_unchanged(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, tokens=0)
        self.assertEqual(bucket.available(0.0), 3.0)


if __name__ == "__main__":
    unittest.main()
