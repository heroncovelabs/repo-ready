import unittest

from repo_ready.sliding_window_rate_counter_m23p1 import (
    BucketCount,
    SlidingWindowRateCounter,
)


class TestConstruction(unittest.TestCase):
    def test_exposes_configuration(self) -> None:
        counter = SlidingWindowRateCounter(window_size=60, bucket_count=6)
        self.assertEqual(counter.window_size, 60)
        self.assertEqual(counter.bucket_count, 6)
        self.assertEqual(counter.bucket_width, 10)

    def test_single_bucket_is_allowed(self) -> None:
        counter = SlidingWindowRateCounter(window_size=5, bucket_count=1)
        self.assertEqual(counter.bucket_width, 5)

    def test_rejects_non_positive_sizes(self) -> None:
        for window_size, bucket_count in [(0, 1), (-10, 2), (10, 0), (10, -1)]:
            with self.subTest(window_size=window_size, bucket_count=bucket_count):
                with self.assertRaises(ValueError):
                    SlidingWindowRateCounter(window_size, bucket_count)

    def test_rejects_indivisible_window(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible"):
            SlidingWindowRateCounter(window_size=10, bucket_count=3)

    def test_rejects_non_int_sizes(self) -> None:
        for window_size, bucket_count in [(10.0, 2), ("10", 2), (True, 1), (10, 2.0), (10, None)]:
            with self.subTest(window_size=window_size, bucket_count=bucket_count):
                with self.assertRaises(TypeError):
                    SlidingWindowRateCounter(window_size, bucket_count)  # type: ignore[arg-type]


class TestRecordAndCount(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = SlidingWindowRateCounter(window_size=60, bucket_count=6)

    def test_empty_counter_counts_zero(self) -> None:
        self.assertEqual(self.counter.count(0), 0)
        self.assertEqual(self.counter.buckets(0), ())

    def test_record_returns_running_total(self) -> None:
        self.assertEqual(self.counter.record(0), 1)
        self.assertEqual(self.counter.record(5), 2)
        self.assertEqual(self.counter.record(15, count=3), 5)
        self.assertEqual(self.counter.count(15), 5)

    def test_requests_in_same_bucket_are_aggregated(self) -> None:
        self.counter.record(10)
        self.counter.record(11)
        self.counter.record(19, count=2)
        self.assertEqual(self.counter.buckets(19), (BucketCount(start=10, count=4),))

    def test_buckets_are_ordered_oldest_first(self) -> None:
        self.counter.record(3)
        self.counter.record(25, count=2)
        self.counter.record(41)
        self.assertEqual(
            self.counter.buckets(41),
            (
                BucketCount(start=0, count=1),
                BucketCount(start=20, count=2),
                BucketCount(start=40, count=1),
            ),
        )

    def test_bucket_expires_once_window_slides_past_it(self) -> None:
        self.counter.record(0, count=2)
        self.counter.record(10, count=3)
        # Bucket [0, 10) is still within the window ending in bucket [50, 60).
        self.assertEqual(self.counter.count(59), 5)
        # At 60 the window covers buckets [10, 70); bucket [0, 10) drops out.
        self.assertEqual(self.counter.count(60), 3)
        self.assertEqual(self.counter.count(70), 0)

    def test_long_gap_clears_everything(self) -> None:
        self.counter.record(0, count=10)
        self.assertEqual(self.counter.count(10_000), 0)
        self.assertEqual(self.counter.buckets(10_000), ())

    def test_same_timestamp_may_repeat(self) -> None:
        self.counter.record(7)
        self.assertEqual(self.counter.record(7), 2)
        self.assertEqual(self.counter.count(7), 2)

    def test_single_bucket_window_behaves_as_fixed_window(self) -> None:
        counter = SlidingWindowRateCounter(window_size=10, bucket_count=1)
        counter.record(0)
        counter.record(9)
        self.assertEqual(counter.count(9), 2)
        self.assertEqual(counter.count(10), 0)

    def test_identical_inputs_produce_identical_results(self) -> None:
        events = [(0, 1), (4, 2), (12, 1), (33, 5), (61, 1), (75, 2)]

        def run() -> tuple[list[int], tuple[BucketCount, ...]]:
            counter = SlidingWindowRateCounter(window_size=60, bucket_count=6)
            totals = [counter.record(ts, count=n) for ts, n in events]
            return totals, counter.buckets(80)

        first = run()
        self.assertEqual(first, run())
        # At 61 bucket [0, 10) expires (-3); at 75 bucket [10, 20) expires (-1).
        self.assertEqual(first[0], [1, 3, 4, 9, 7, 8])


class TestRecordErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = SlidingWindowRateCounter(window_size=60, bucket_count=6)

    def test_rejects_negative_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self.counter.record(-1)
        with self.assertRaises(ValueError):
            self.counter.count(-5)

    def test_rejects_non_int_timestamp(self) -> None:
        for bad in [1.5, "3", None, False]:
            with self.subTest(timestamp=bad):
                with self.assertRaises(TypeError):
                    self.counter.record(bad)  # type: ignore[arg-type]

    def test_rejects_timestamp_going_backwards(self) -> None:
        self.counter.record(30)
        with self.assertRaisesRegex(ValueError, "earlier"):
            self.counter.record(29)
        with self.assertRaises(ValueError):
            self.counter.count(0)
        with self.assertRaises(ValueError):
            self.counter.buckets(10)

    def test_rejected_backwards_timestamp_leaves_state_unchanged(self) -> None:
        self.counter.record(30, count=2)
        with self.assertRaises(ValueError):
            self.counter.record(20)
        self.assertEqual(self.counter.count(30), 2)

    def test_rejects_invalid_count(self) -> None:
        for bad in [0, -1]:
            with self.subTest(count=bad):
                with self.assertRaises(ValueError):
                    self.counter.record(0, count=bad)
        for bad_type in [1.0, True, "1"]:
            with self.subTest(count=bad_type):
                with self.assertRaises(TypeError):
                    self.counter.record(0, count=bad_type)  # type: ignore[arg-type]
        self.assertEqual(self.counter.count(0), 0)


class TestTryAcquire(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = SlidingWindowRateCounter(window_size=10, bucket_count=5)

    def test_allows_until_limit_then_denies(self) -> None:
        results = [self.counter.try_acquire(1, limit=3) for _ in range(5)]
        self.assertEqual(results, [True, True, True, False, False])
        self.assertEqual(self.counter.count(1), 3)

    def test_allows_again_after_window_slides(self) -> None:
        for _ in range(3):
            self.assertTrue(self.counter.try_acquire(0, limit=3))
        self.assertFalse(self.counter.try_acquire(9, limit=3))
        self.assertTrue(self.counter.try_acquire(10, limit=3))

    def test_cost_counts_against_limit(self) -> None:
        self.assertTrue(self.counter.try_acquire(0, limit=5, cost=4))
        self.assertFalse(self.counter.try_acquire(0, limit=5, cost=2))
        self.assertTrue(self.counter.try_acquire(0, limit=5, cost=1))
        self.assertEqual(self.counter.count(0), 5)

    def test_zero_limit_always_denies(self) -> None:
        self.assertFalse(self.counter.try_acquire(0, limit=0))
        self.assertEqual(self.counter.count(0), 0)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.counter.try_acquire(0, limit=-1)
        with self.assertRaises(ValueError):
            self.counter.try_acquire(0, limit=5, cost=0)
        with self.assertRaises(TypeError):
            self.counter.try_acquire(0, limit=5.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.counter.try_acquire(0, limit=5, cost=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.counter.try_acquire(-1, limit=5)
        self.assertEqual(self.counter.count(0), 0)


if __name__ == "__main__":
    unittest.main()
