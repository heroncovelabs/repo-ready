import unittest
from dataclasses import FrozenInstanceError

from repo_ready.histogram_bucket_aggregator_a23p2 import (
    BucketCount,
    HistogramSummary,
    aggregate_histogram,
)


class TestAggregateHistogram(unittest.TestCase):
    def test_cumulative_counts_and_exact_summary(self) -> None:
        result = aggregate_histogram([0.5, 1, 3, 7, 12], [1, 5, 10])
        self.assertEqual(
            result,
            HistogramSummary(
                buckets=(
                    BucketCount(upper_bound=1, cumulative_count=2),
                    BucketCount(upper_bound=5, cumulative_count=3),
                    BucketCount(upper_bound=10, cumulative_count=4),
                ),
                count=5,
                total=23.5,
                minimum=0.5,
                maximum=12,
            ),
        )

    def test_value_equal_to_bound_goes_in_that_bucket(self) -> None:
        result = aggregate_histogram([1, 5, 10], [1, 5, 10])
        self.assertEqual([b.cumulative_count for b in result.buckets], [1, 2, 3])

    def test_values_above_all_bounds_only_counted_in_count(self) -> None:
        result = aggregate_histogram([11, 100], [1, 10])
        self.assertEqual([b.cumulative_count for b in result.buckets], [0, 0])
        self.assertEqual(result.count, 2)
        self.assertEqual(result.total, 111)

    def test_negative_values_and_bounds(self) -> None:
        result = aggregate_histogram([-5, -1, 0], [-2, 0])
        self.assertEqual([b.cumulative_count for b in result.buckets], [1, 3])
        self.assertEqual(result.minimum, -5)
        self.assertEqual(result.maximum, 0)
        self.assertEqual(result.total, -6)

    def test_single_observation(self) -> None:
        result = aggregate_histogram([2.5], [1, 3])
        self.assertEqual([b.cumulative_count for b in result.buckets], [0, 1])
        self.assertEqual((result.count, result.total), (1, 2.5))
        self.assertEqual((result.minimum, result.maximum), (2.5, 2.5))

    def test_single_bound(self) -> None:
        result = aggregate_histogram([0, 1, 2], [1])
        self.assertEqual(result.buckets, (BucketCount(1, 2),))
        self.assertEqual(result.count, 3)

    def test_empty_observations(self) -> None:
        result = aggregate_histogram([], [1, 2])
        self.assertEqual(
            result,
            HistogramSummary(
                buckets=(BucketCount(1, 0), BucketCount(2, 0)),
                count=0,
                total=0,
                minimum=None,
                maximum=None,
            ),
        )

    def test_generator_observations(self) -> None:
        result = aggregate_histogram((x for x in (4, 2, 6)), (3, 5))
        self.assertEqual([b.cumulative_count for b in result.buckets], [1, 2])
        self.assertEqual((result.minimum, result.maximum), (2, 6))

    def test_total_uses_exact_float_sum(self) -> None:
        result = aggregate_histogram([0.1] * 10, [1])
        self.assertEqual(result.total, 1.0)

    def test_bounds_accepts_tuple_and_float_bounds(self) -> None:
        result = aggregate_histogram([0.25, 0.75], (0.5, 1.0))
        self.assertEqual([b.cumulative_count for b in result.buckets], [1, 2])
        self.assertEqual(result.buckets[0].upper_bound, 0.5)

    def test_buckets_are_cumulative_and_non_decreasing(self) -> None:
        result = aggregate_histogram([1, 2, 2, 3, 9], [2, 4, 8])
        counts = [b.cumulative_count for b in result.buckets]
        self.assertEqual(counts, [3, 4, 4])
        self.assertEqual(sorted(counts), counts)
        self.assertLessEqual(counts[-1], result.count)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = aggregate_histogram([1, 7, 3, 9], [2, 5])
        backward = aggregate_histogram([9, 3, 7, 1], [2, 5])
        self.assertEqual(forward, backward)

    def test_result_is_frozen(self) -> None:
        result = aggregate_histogram([1], [2])
        with self.assertRaises(FrozenInstanceError):
            result.count = 5  # type: ignore[misc]

    def test_invalid_observation_raises(self) -> None:
        bad_values = [True, "3", None, float("nan"), float("inf"), float("-inf")]
        for bad in bad_values:
            with self.subTest(value=bad), self.assertRaises(ValueError):
                aggregate_histogram([1, bad], [2])

    def test_invalid_bound_raises(self) -> None:
        for bad in ([True], ["1"], [float("nan")], [1, None]):
            with self.subTest(bounds=bad), self.assertRaises(ValueError):
                aggregate_histogram([1], bad)

    def test_empty_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_histogram([1], [])

    def test_string_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_histogram([1], "12")  # type: ignore[arg-type]

    def test_non_increasing_bounds_raise(self) -> None:
        for bad in ([2, 2], [3, 1], [1, 5, 4]):
            with self.subTest(bounds=bad), self.assertRaises(ValueError):
                aggregate_histogram([1], bad)

    def test_invalid_input_is_rejected_before_counting(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_histogram([1, 2], [5, 1])


if __name__ == "__main__":
    unittest.main()
