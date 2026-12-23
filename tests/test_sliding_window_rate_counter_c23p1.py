import unittest

from repo_ready.sliding_window_rate_counter_c23p1 import SlidingWindowRateCounter


class TestConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        counter = SlidingWindowRateCounter(60)
        self.assertEqual(counter.window_seconds, 60.0)
        self.assertEqual(counter.bucket_count, 10)

    def test_int_window_is_returned_as_float(self) -> None:
        self.assertIsInstance(SlidingWindowRateCounter(5).window_seconds, float)

    def test_rejects_bool_window(self) -> None:
        with self.assertRaises(TypeError):
            SlidingWindowRateCounter(True)

    def test_rejects_non_numeric_window(self) -> None:
        with self.assertRaises(TypeError):
            SlidingWindowRateCounter("60")  # type: ignore[arg-type]

    def test_rejects_non_finite_window(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowRateCounter(bad)

    def test_rejects_zero_and_negative_window(self) -> None:
        for bad in (0, -1, -0.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowRateCounter(bad)

    def test_rejects_bad_bucket_count(self) -> None:
        with self.assertRaises(TypeError):
            SlidingWindowRateCounter(10, bucket_count=2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SlidingWindowRateCounter(10, bucket_count=True)
        with self.assertRaises(ValueError):
            SlidingWindowRateCounter(10, bucket_count=0)
        with self.assertRaises(ValueError):
            SlidingWindowRateCounter(10, bucket_count=-3)


class TestRecordAndTotal(unittest.TestCase):
    def test_empty_counter_totals_zero(self) -> None:
        self.assertEqual(SlidingWindowRateCounter(10, 5).total(0), 0)

    def test_counts_within_window(self) -> None:
        counter = SlidingWindowRateCounter(10, 10)
        counter.record(0.0)
        counter.record(1.0)
        counter.record(2.5, count=3)
        self.assertEqual(counter.total(3.0), 5)

    def test_same_bucket_events_accumulate(self) -> None:
        counter = SlidingWindowRateCounter(10, 2)
        counter.record(1.0)
        counter.record(1.2)
        counter.record(1.4, count=4)
        self.assertEqual(counter.total(1.5), 6)
        self.assertEqual(len(counter._buckets), 1)

    def test_events_expire_after_window(self) -> None:
        counter = SlidingWindowRateCounter(10, 10)
        counter.record(0.0)
        counter.record(5.0)
        self.assertEqual(counter.total(9.0), 2)
        # Event at t=0 sits in bucket 0, which leaves the window at now=10.
        self.assertEqual(counter.total(10.0), 1)
        self.assertEqual(counter.total(15.0), 0)

    def test_window_boundary_is_half_open(self) -> None:
        counter = SlidingWindowRateCounter(10, 10)
        counter.record(3.0)
        self.assertEqual(counter.total(12.999), 1)
        self.assertEqual(counter.total(13.0), 0)

    def test_sub_bucket_granularity(self) -> None:
        # Window 10s split into 5 buckets of 2s: an event at t=1 (bucket 0)
        # stays counted until the query reaches bucket 5, i.e. t=10.
        counter = SlidingWindowRateCounter(10, 5)
        counter.record(1.0)
        self.assertEqual(counter.total(9.9), 1)
        self.assertEqual(counter.total(10.0), 0)

    def test_total_is_idempotent(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        counter.record(1.0, count=2)
        self.assertEqual(counter.total(2.0), 2)
        self.assertEqual(counter.total(2.0), 2)

    def test_bucket_storage_stays_bounded(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        for step in range(1000):
            counter.record(step * 0.5)
        self.assertLessEqual(len(counter._buckets), 6)

    def test_single_bucket_window(self) -> None:
        counter = SlidingWindowRateCounter(4, 1)
        counter.record(0.0)
        counter.record(3.9)
        self.assertEqual(counter.total(3.9), 2)
        self.assertEqual(counter.total(4.0), 0)

    def test_integer_timestamps_and_floats_agree(self) -> None:
        a = SlidingWindowRateCounter(10, 10)
        b = SlidingWindowRateCounter(10, 10)
        a.record(2)
        b.record(2.0)
        self.assertEqual(a.total(5), b.total(5.0))

    def test_negative_timestamps_are_supported(self) -> None:
        counter = SlidingWindowRateCounter(10, 10)
        counter.record(-5.0)
        self.assertEqual(counter.total(0.0), 1)
        self.assertEqual(counter.total(5.0), 0)

    def test_deterministic_across_instances(self) -> None:
        events = [(0.1, 1), (0.2, 2), (3.3, 1), (7.7, 4), (9.9, 1)]
        results = []
        for _ in range(2):
            counter = SlidingWindowRateCounter(5, 5)
            for ts, n in events:
                counter.record(ts, count=n)
            results.append(counter.total(9.95))
        self.assertEqual(results[0], results[1])


class TestInvalidInput(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = SlidingWindowRateCounter(10, 10)
        self.counter.record(1.0)

    def test_record_rejects_bool_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            self.counter.record(True)  # type: ignore[arg-type]

    def test_record_rejects_string_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            self.counter.record("1.0")  # type: ignore[arg-type]

    def test_record_rejects_none_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            self.counter.record(None)  # type: ignore[arg-type]

    def test_record_rejects_non_finite_timestamp(self) -> None:
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.counter.record(bad)

    def test_record_rejects_zero_and_negative_count(self) -> None:
        for bad in (0, -2):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.counter.record(2.0, count=bad)

    def test_record_rejects_bad_count_types(self) -> None:
        with self.assertRaises(TypeError):
            self.counter.record(2.0, count=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.counter.record(2.0, count=True)

    def test_out_of_order_record_rejected(self) -> None:
        self.counter.record(5.0)
        with self.assertRaises(ValueError):
            self.counter.record(4.0)

    def test_total_rejects_time_before_latest(self) -> None:
        self.counter.record(5.0)
        with self.assertRaises(ValueError):
            self.counter.total(4.0)

    def test_total_rejects_invalid_types(self) -> None:
        with self.assertRaises(TypeError):
            self.counter.total(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.counter.total(float("nan"))

    def test_failed_calls_do_not_modify_state(self) -> None:
        before = self.counter.total(1.0)
        with self.assertRaises(ValueError):
            self.counter.record(0.5)
        with self.assertRaises(ValueError):
            self.counter.record(2.0, count=0)
        self.assertEqual(self.counter.total(1.0), before)
        self.assertEqual(self.counter.total(1.0), 1)


if __name__ == "__main__":
    unittest.main()
