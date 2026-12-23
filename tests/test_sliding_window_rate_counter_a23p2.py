"""Tests for the sliding-window rate counter."""

from __future__ import annotations

import unittest

from repo_ready.sliding_window_rate_counter_a23p2 import SlidingWindowRateCounter


def make_counter() -> SlidingWindowRateCounter:
    """A 60-unit window made of six 10-unit sub-buckets."""
    return SlidingWindowRateCounter(window=60, bucket_count=6)


class TestConstruction(unittest.TestCase):
    def test_properties(self) -> None:
        counter = make_counter()
        self.assertEqual(counter.window, 60)
        self.assertEqual(counter.bucket_count, 6)
        self.assertEqual(counter.bucket_width, 10)

    def test_non_positive_arguments_rejected(self) -> None:
        for window, bucket_count in ((0, 1), (-60, 6), (60, 0), (60, -6)):
            with self.subTest(window=window, bucket_count=bucket_count):
                with self.assertRaises(ValueError):
                    SlidingWindowRateCounter(window, bucket_count)

    def test_non_integer_arguments_rejected(self) -> None:
        for window, bucket_count in (
            (60.0, 6),
            (60, 6.0),
            ("60", 6),
            (60, None),
            (True, 1),
            (60, True),
        ):
            with self.subTest(window=window, bucket_count=bucket_count):
                with self.assertRaises(TypeError):
                    SlidingWindowRateCounter(window, bucket_count)

    def test_uneven_split_rejected(self) -> None:
        for window, bucket_count in ((60, 7), (5, 10)):
            with self.subTest(window=window, bucket_count=bucket_count):
                with self.assertRaisesRegex(ValueError, "multiple"):
                    SlidingWindowRateCounter(window, bucket_count)


class TestCounting(unittest.TestCase):
    def test_new_counter_is_empty(self) -> None:
        counter = make_counter()
        self.assertEqual(counter.count(0), 0)
        self.assertEqual(counter.rate(0), 0.0)
        self.assertEqual(counter.buckets(0), ())

    def test_record_returns_window_total(self) -> None:
        counter = make_counter()
        self.assertEqual(counter.record(0), 1)
        self.assertEqual(counter.record(0), 2)
        self.assertEqual(counter.record(15, count=3), 5)
        self.assertEqual(counter.count(15), 5)

    def test_buckets_group_by_start_oldest_first(self) -> None:
        counter = make_counter()
        counter.record(3)
        counter.record(9)
        counter.record(10, count=4)
        counter.record(35)
        self.assertEqual(counter.buckets(35), ((0, 2), (10, 4), (30, 1)))

    def test_rate_is_total_over_window(self) -> None:
        counter = make_counter()
        counter.record(5, count=30)
        self.assertEqual(counter.rate(5), 0.5)

    def test_bucket_expires_as_a_whole_at_boundary(self) -> None:
        counter = make_counter()
        counter.record(0)
        counter.record(9)
        counter.record(10)
        self.assertEqual(counter.count(59), 3)
        self.assertEqual(counter.count(60), 1)
        self.assertEqual(counter.count(69), 1)
        self.assertEqual(counter.count(70), 0)

    def test_covered_span_for_event_at_end_of_bucket(self) -> None:
        counter = make_counter()
        counter.record(9)
        self.assertEqual(counter.count(59), 1)
        self.assertEqual(counter.count(60), 0)

    def test_record_evicts_expired_buckets(self) -> None:
        counter = make_counter()
        counter.record(0, count=5)
        counter.record(20, count=2)
        self.assertEqual(counter.record(60), 3)
        self.assertEqual(counter.buckets(60), ((20, 2), (60, 1)))

    def test_long_gap_clears_window(self) -> None:
        counter = make_counter()
        counter.record(0, count=100)
        self.assertEqual(counter.record(10**12), 1)

    def test_single_bucket_behaves_as_fixed_window(self) -> None:
        counter = SlidingWindowRateCounter(window=10, bucket_count=1)
        counter.record(0)
        counter.record(9)
        self.assertEqual(counter.count(9), 2)
        self.assertEqual(counter.count(10), 0)

    def test_unit_width_buckets_give_exact_window(self) -> None:
        counter = SlidingWindowRateCounter(window=5, bucket_count=5)
        events: list[int] = []
        for now in (0, 1, 1, 4, 5, 6, 6, 9, 11, 30):
            events.append(now)
            expected = sum(1 for seen in events if seen > now - 5)
            self.assertEqual(counter.record(now), expected, f"now={now}")

    def test_stored_buckets_are_bounded(self) -> None:
        counter = make_counter()
        for now in range(1000):
            counter.record(now)
        self.assertEqual(len(counter.buckets(999)), 6)
        self.assertEqual(counter.count(999), 60)

    def test_same_inputs_give_same_results(self) -> None:
        def run() -> list[int]:
            counter = make_counter()
            return [counter.record(now) for now in (0, 7, 33, 61, 61, 140)]

        self.assertEqual(run(), run())

    def test_instances_are_independent(self) -> None:
        first = make_counter()
        second = make_counter()
        first.record(100)
        self.assertEqual(second.count(0), 0)


class TestInvalidInput(unittest.TestCase):
    def test_bad_timestamp_values_rejected_by_every_method(self) -> None:
        counter = make_counter()
        methods = (counter.record, counter.count, counter.rate, counter.buckets)
        for method in methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method(-1)
                for bad in (1.5, "1", None, True):
                    with self.assertRaises(TypeError):
                        method(bad)

    def test_bad_count_rejected(self) -> None:
        counter = make_counter()
        for bad in (0, -1):
            with self.subTest(count=bad):
                with self.assertRaises(ValueError):
                    counter.record(0, count=bad)
        for bad in (1.0, "2", None, True):
            with self.subTest(count=bad):
                with self.assertRaises(TypeError):
                    counter.record(0, count=bad)
        self.assertEqual(counter.count(0), 0)

    def test_backwards_timestamp_rejected_after_every_method(self) -> None:
        for name in ("record", "count", "rate", "buckets"):
            with self.subTest(method=name):
                counter = make_counter()
                getattr(counter, name)(50)
                with self.assertRaisesRegex(ValueError, "earlier"):
                    counter.record(49)
                with self.assertRaisesRegex(ValueError, "earlier"):
                    counter.count(49)

    def test_rejected_record_leaves_state_unchanged(self) -> None:
        counter = make_counter()
        counter.record(10, count=2)
        with self.assertRaises(ValueError):
            counter.record(500, count=0)
        with self.assertRaises(ValueError):
            counter.record(9)
        self.assertEqual(counter.buckets(10), ((10, 2),))


if __name__ == "__main__":
    unittest.main()
