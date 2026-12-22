import dataclasses
import unittest

from repo_ready.token_bucket_rate_limiter import (
    Decision,
    TokenBucket,
    TokenBucketError,
)


class TestConstruction(unittest.TestCase):
    def test_starts_full_by_default(self) -> None:
        bucket = TokenBucket(5, 2.0, start_time=100.0)
        self.assertEqual(bucket.capacity, 5.0)
        self.assertEqual(bucket.refill_rate, 2.0)
        self.assertEqual(bucket.last_time, 100.0)
        self.assertEqual(bucket.available(100.0), 5.0)

    def test_initial_tokens_bounds_are_accepted(self) -> None:
        for initial in (0, 1.5, 4):
            with self.subTest(initial_tokens=initial):
                bucket = TokenBucket(4, 1, start_time=0, initial_tokens=initial)
                self.assertEqual(bucket.available(0), float(initial))

    def test_negative_start_time_is_allowed(self) -> None:
        bucket = TokenBucket(2, 1, start_time=-10.0, initial_tokens=0)
        self.assertEqual(bucket.available(-9.0), 1.0)

    def test_rejects_invalid_capacity_and_rate(self) -> None:
        for bad in (0, -1, -0.5, float("nan"), float("inf"), True, "1", None):
            with self.subTest(capacity=bad), self.assertRaises(TokenBucketError):
                TokenBucket(bad, 1.0, start_time=0.0)  # type: ignore[arg-type]
            with self.subTest(refill_rate=bad), self.assertRaises(TokenBucketError):
                TokenBucket(1.0, bad, start_time=0.0)  # type: ignore[arg-type]

    def test_rejects_invalid_start_time(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), False, "0", None):
            with self.subTest(start_time=bad), self.assertRaises(TokenBucketError):
                TokenBucket(1.0, 1.0, start_time=bad)  # type: ignore[arg-type]

    def test_rejects_invalid_initial_tokens(self) -> None:
        for bad in (-0.1, 4.01, float("nan"), float("inf"), True, "2"):
            with self.subTest(initial_tokens=bad), self.assertRaises(TokenBucketError):
                TokenBucket(
                    4, 1, start_time=0, initial_tokens=bad  # type: ignore[arg-type]
                )

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(TokenBucketError, ValueError))


class TestAcquire(unittest.TestCase):
    def test_burst_up_to_capacity_then_reject(self) -> None:
        bucket = TokenBucket(3, 1.0, start_time=0.0)
        decisions = [bucket.acquire(0.0) for _ in range(4)]
        self.assertEqual(
            decisions,
            [
                Decision(allowed=True, remaining=2.0, retry_after=0.0),
                Decision(allowed=True, remaining=1.0, retry_after=0.0),
                Decision(allowed=True, remaining=0.0, retry_after=0.0),
                Decision(allowed=False, remaining=0.0, retry_after=1.0),
            ],
        )

    def test_refills_linearly_over_time(self) -> None:
        bucket = TokenBucket(10, 4.0, start_time=0.0, initial_tokens=0)
        self.assertEqual(bucket.available(0.25), 1.0)
        self.assertEqual(bucket.available(1.0), 4.0)
        self.assertEqual(bucket.available(1.5), 6.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(2, 1.0, start_time=0.0, initial_tokens=0)
        self.assertEqual(bucket.available(1_000_000.0), 2.0)
        self.assertTrue(bucket.acquire(1_000_000.0, 2).allowed)
        self.assertFalse(bucket.acquire(1_000_000.0).allowed)

    def test_multi_token_and_fractional_requests(self) -> None:
        bucket = TokenBucket(5, 1.0, start_time=0.0)
        self.assertEqual(bucket.acquire(0.0, 2.5), Decision(True, 2.5, 0.0))
        self.assertEqual(bucket.acquire(0.0, 2.5), Decision(True, 0.0, 0.0))
        self.assertEqual(bucket.acquire(0.0, 0.5), Decision(False, 0.0, 0.5))

    def test_request_equal_to_capacity_is_allowed(self) -> None:
        bucket = TokenBucket(4, 1.0, start_time=0.0)
        self.assertEqual(bucket.acquire(0.0, 4), Decision(True, 0.0, 0.0))

    def test_rejection_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(4, 1.0, start_time=0.0, initial_tokens=1.5)
        decision = bucket.acquire(0.0, 3)
        self.assertEqual(decision, Decision(False, 1.5, 1.5))
        self.assertEqual(bucket.available(0.0), 1.5)

    def test_retry_after_is_exactly_enough(self) -> None:
        bucket = TokenBucket(1, 0.5, start_time=0.0)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.5)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 1.5)
        self.assertFalse(bucket.acquire(1.9).allowed)
        self.assertTrue(bucket.acquire(0.5 + denied.retry_after).allowed)

    def test_retry_after_tolerates_float_rounding(self) -> None:
        bucket = TokenBucket(1, 0.7, start_time=0.0, initial_tokens=0.3)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after).allowed)

    def test_steady_rate_is_enforced(self) -> None:
        bucket = TokenBucket(1, 2.0, start_time=0.0)
        allowed = [bucket.acquire(t / 8).allowed for t in range(17)]
        # One token every 0.5s: allowed at t = 0, 0.5, 1.0, 1.5, 2.0.
        self.assertEqual([i for i, ok in enumerate(allowed) if ok], [0, 4, 8, 12, 16])

    def test_same_timestamp_repeated_is_allowed(self) -> None:
        bucket = TokenBucket(2, 1.0, start_time=5.0)
        self.assertTrue(bucket.acquire(5.0).allowed)
        self.assertTrue(bucket.acquire(5.0).allowed)
        self.assertEqual(bucket.last_time, 5.0)

    def test_integer_timestamps_are_accepted(self) -> None:
        bucket = TokenBucket(1, 1, start_time=0, initial_tokens=0)
        self.assertEqual(bucket.acquire(1), Decision(True, 0.0, 0.0))

    def test_identical_sequences_give_identical_results(self) -> None:
        def run() -> list[Decision]:
            bucket = TokenBucket(3, 1.5, start_time=10.0, initial_tokens=1)
            times = [10.0, 10.1, 10.4, 11.0, 11.0, 12.75, 13.0]
            return [bucket.acquire(t, 1.25) for t in times]

        self.assertEqual(run(), run())

    def test_decision_is_frozen(self) -> None:
        decision = Decision(True, 1.0, 0.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class TestTimeUntilAvailable(unittest.TestCase):
    def test_zero_when_tokens_available(self) -> None:
        bucket = TokenBucket(3, 1.0, start_time=0.0)
        self.assertEqual(bucket.time_until_available(0.0, 3), 0.0)

    def test_reports_wait_without_consuming(self) -> None:
        bucket = TokenBucket(4, 2.0, start_time=0.0, initial_tokens=1)
        self.assertEqual(bucket.time_until_available(0.0, 4), 1.5)
        self.assertEqual(bucket.time_until_available(0.5, 4), 1.0)
        self.assertEqual(bucket.available(0.5), 2.0)
        self.assertEqual(bucket.time_until_available(1.5, 4), 0.0)

    def test_matches_acquire_retry_after(self) -> None:
        bucket = TokenBucket(5, 0.25, start_time=0.0, initial_tokens=0.5)
        wait = bucket.time_until_available(0.0, 2)
        self.assertEqual(bucket.acquire(0.0, 2).retry_after, wait)


class TestInvalidCalls(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = TokenBucket(3, 1.0, start_time=10.0, initial_tokens=1)

    def test_rejects_time_going_backwards(self) -> None:
        self.bucket.acquire(12.0)
        bucket = self.bucket
        for call in (bucket.acquire, bucket.available, bucket.time_until_available):
            with self.subTest(call=call.__name__), self.assertRaises(TokenBucketError):
                call(11.999)
        self.assertEqual(self.bucket.last_time, 12.0)
        self.assertEqual(self.bucket.available(12.0), 2.0)

    def test_rejects_non_finite_or_non_numeric_timestamps(self) -> None:
        for bad in (float("nan"), float("inf"), True, "11", None):
            with self.subTest(now=bad), self.assertRaises(TokenBucketError):
                self.bucket.acquire(bad)  # type: ignore[arg-type]
            with self.subTest(now=bad), self.assertRaises(TokenBucketError):
                self.bucket.available(bad)  # type: ignore[arg-type]

    def test_rejects_invalid_token_requests(self) -> None:
        for bad in (0, -1, 3.5, float("nan"), float("inf"), True, "1", None):
            with self.subTest(tokens=bad), self.assertRaises(TokenBucketError):
                self.bucket.acquire(11.0, bad)  # type: ignore[arg-type]
            with self.subTest(tokens=bad), self.assertRaises(TokenBucketError):
                self.bucket.time_until_available(11.0, bad)  # type: ignore[arg-type]

    def test_invalid_calls_leave_state_untouched(self) -> None:
        with self.assertRaises(TokenBucketError):
            self.bucket.acquire(20.0, 99)
        self.assertEqual(self.bucket.last_time, 10.0)
        self.assertEqual(self.bucket.available(10.0), 1.0)


if __name__ == "__main__":
    unittest.main()
