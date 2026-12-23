import unittest

from repo_ready.sliding_window_rate_counter_a23p1 import (
    RateCounterError,
    SlidingWindowCounter,
)


class TestConstruction(unittest.TestCase):
    def test_properties(self) -> None:
        counter = SlidingWindowCounter(window_size=60, bucket_count=6)
        self.assertEqual(counter.window_size, 60)
        self.assertEqual(counter.bucket_count, 6)
        self.assertEqual(counter.bucket_width, 10)

    def test_single_bucket_allowed(self) -> None:
        counter = SlidingWindowCounter(window_size=5, bucket_count=1)
        self.assertEqual(counter.bucket_width, 5)

    def test_rejects_non_positive_values(self) -> None:
        for window_size, bucket_count in [(0, 1), (-10, 1), (10, 0), (10, -2)]:
            with self.subTest(window_size=window_size, bucket_count=bucket_count):
                with self.assertRaises(RateCounterError):
                    SlidingWindowCounter(window_size, bucket_count)

    def test_rejects_non_int_values(self) -> None:
        for window_size, bucket_count in [(10.0, 2), (10, 2.0), ("10", 2), (True, 1)]:
            with self.subTest(window_size=window_size, bucket_count=bucket_count):
                with self.assertRaises(RateCounterError):
                    SlidingWindowCounter(window_size, bucket_count)  # type: ignore[arg-type]

    def test_rejects_indivisible_window(self) -> None:
        with self.assertRaisesRegex(RateCounterError, "divisible"):
            SlidingWindowCounter(window_size=10, bucket_count=3)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RateCounterError, ValueError))


class TestRecordAndCount(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = SlidingWindowCounter(window_size=60, bucket_count=6)

    def test_empty_counter_counts_zero(self) -> None:
        self.assertEqual(self.counter.count(0), 0)
        self.assertEqual(self.counter.snapshot(0), ())

    def test_record_returns_running_total(self) -> None:
        self.assertEqual(self.counter.record(0), 1)
        self.assertEqual(self.counter.record(5, count=3), 4)
        self.assertEqual(self.counter.record(15), 5)
        self.assertEqual(self.counter.count(15), 5)

    def test_events_grouped_into_sub_buckets(self) -> None:
        for now in (0, 3, 9, 10, 25, 29):
            self.counter.record(now)
        self.assertEqual(
            self.counter.snapshot(29), ((0, 3), (10, 1), (20, 2))
        )

    def test_bucket_expires_after_full_window(self) -> None:
        self.counter.record(0, count=2)
        self.counter.record(10)
        # Bucket [0, 10) is still within the window ending in bucket [50, 60).
        self.assertEqual(self.counter.count(59), 3)
        # At t=60 the window is buckets [10, 70); bucket [0, 10) expires.
        self.assertEqual(self.counter.count(60), 1)
        self.assertEqual(self.counter.snapshot(60), ((10, 1),))
        self.assertEqual(self.counter.count(70), 0)

    def test_expiry_is_whole_bucket_granularity(self) -> None:
        self.counter.record(9)
        # The event at t=9 lives in bucket [0, 10) and expires at t=60,
        # not at t=69.
        self.assertEqual(self.counter.count(59), 1)
        self.assertEqual(self.counter.count(60), 0)

    def test_long_gap_clears_everything(self) -> None:
        for now in range(0, 60, 7):
            self.counter.record(now)
        self.assertEqual(self.counter.count(10_000), 0)
        self.assertEqual(self.counter.snapshot(10_000), ())

    def test_same_timestamp_repeated(self) -> None:
        for _ in range(5):
            self.counter.record(42)
        self.assertEqual(self.counter.count(42), 5)
        self.assertEqual(self.counter.snapshot(42), ((40, 5),))

    def test_single_bucket_window_behaves_as_fixed_window(self) -> None:
        counter = SlidingWindowCounter(window_size=10, bucket_count=1)
        counter.record(0)
        counter.record(9)
        self.assertEqual(counter.count(9), 2)
        self.assertEqual(counter.count(10), 0)

    def test_deterministic_across_instances(self) -> None:
        events = [(0, 1), (4, 2), (13, 1), (27, 5), (61, 1), (75, 3)]

        def run() -> list[object]:
            counter = SlidingWindowCounter(window_size=60, bucket_count=6)
            results: list[object] = [counter.record(now, n) for now, n in events]
            results.append(counter.snapshot(79))
            return results

        self.assertEqual(run(), run())
        self.assertEqual(run()[-1], ((20, 5), (60, 1), (70, 3)))


class TestTryRecord(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = SlidingWindowCounter(window_size=10, bucket_count=5)

    def test_allows_up_to_limit(self) -> None:
        results = [self.counter.try_record(1, limit=3) for _ in range(5)]
        self.assertEqual(results, [True, True, True, False, False])
        self.assertEqual(self.counter.count(1), 3)

    def test_rejected_request_is_not_recorded(self) -> None:
        self.counter.record(0, count=2)
        self.assertFalse(self.counter.try_record(0, limit=3, count=2))
        self.assertEqual(self.counter.count(0), 2)
        self.assertTrue(self.counter.try_record(0, limit=3, count=1))
        self.assertEqual(self.counter.count(0), 3)

    def test_capacity_returns_after_expiry(self) -> None:
        self.assertTrue(self.counter.try_record(0, limit=1))
        self.assertFalse(self.counter.try_record(9, limit=1))
        self.assertTrue(self.counter.try_record(10, limit=1))

    def test_zero_limit_rejects_everything(self) -> None:
        self.assertFalse(self.counter.try_record(0, limit=0))
        self.assertEqual(self.counter.count(0), 0)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(RateCounterError):
            self.counter.try_record(0, limit=-1)
        with self.assertRaises(RateCounterError):
            self.counter.try_record(0, limit=5, count=0)
        with self.assertRaises(RateCounterError):
            self.counter.try_record(0, limit=1.5)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = SlidingWindowCounter(window_size=60, bucket_count=6)

    def test_rejects_invalid_count(self) -> None:
        for count in (0, -1, 1.0, True, None):
            with self.subTest(count=count):
                with self.assertRaises(RateCounterError):
                    self.counter.record(0, count=count)  # type: ignore[arg-type]

    def test_rejects_invalid_timestamp(self) -> None:
        for now in (-1, 1.5, "0", None, False):
            with self.subTest(now=now):
                with self.assertRaises(RateCounterError):
                    self.counter.count(now)  # type: ignore[arg-type]

    def test_rejects_time_going_backwards(self) -> None:
        self.counter.record(30)
        for call in (self.counter.count, self.counter.record, self.counter.snapshot):
            with self.subTest(call=call.__name__):
                with self.assertRaisesRegex(RateCounterError, "non-decreasing"):
                    call(29)
        with self.assertRaisesRegex(RateCounterError, "non-decreasing"):
            self.counter.try_record(29, limit=10)

    def test_invalid_call_leaves_state_unchanged(self) -> None:
        self.counter.record(10, count=2)
        with self.assertRaises(RateCounterError):
            self.counter.record(1_000, count=0)
        with self.assertRaises(RateCounterError):
            self.counter.try_record(1_000, limit=-1)
        # The rejected calls must not have advanced time or expired buckets.
        self.assertEqual(self.counter.count(10), 2)


if __name__ == "__main__":
    unittest.main()
