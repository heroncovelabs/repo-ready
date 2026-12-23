import dataclasses
import math
import unittest
from fractions import Fraction

from repo_ready.histogram_bucket_aggregator_c23p1 import (
    BucketCount,
    HistogramBucketAggregator,
    HistogramBucketError,
    HistogramSnapshot,
)


class TestConstruction(unittest.TestCase):
    def test_empty_snapshot_has_zero_counts_and_no_extremes(self) -> None:
        snap = HistogramBucketAggregator([1, 2, 3]).snapshot()
        self.assertEqual(
            snap,
            HistogramSnapshot(
                buckets=(
                    BucketCount(1, 0),
                    BucketCount(2, 0),
                    BucketCount(3, 0),
                ),
                count=0,
                total=Fraction(0),
                minimum=None,
                maximum=None,
            ),
        )

    def test_accepts_mixed_int_and_float_bounds(self) -> None:
        agg = HistogramBucketAggregator([0.5, 1, 2.5])
        self.assertEqual(agg.upper_bounds, (0.5, 1, 2.5))

    def test_accepts_negative_bounds(self) -> None:
        agg = HistogramBucketAggregator([-10, -1, 0])
        agg.observe(-5)
        self.assertEqual(
            [b.cumulative_count for b in agg.snapshot().buckets], [0, 1, 1]
        )

    def test_accepts_any_iterable_of_bounds(self) -> None:
        agg = HistogramBucketAggregator(iter([1, 2]))
        self.assertEqual(agg.upper_bounds, (1, 2))

    def test_rejects_empty_bounds(self) -> None:
        with self.assertRaises(HistogramBucketError):
            HistogramBucketAggregator([])

    def test_rejects_non_strictly_increasing_bounds(self) -> None:
        for bounds in ([2, 1], [1, 1], [1, 3, 2], [0.5, 0.5]):
            with self.subTest(bounds=bounds), self.assertRaises(HistogramBucketError):
                HistogramBucketAggregator(bounds)

    def test_rejects_non_finite_bounds(self) -> None:
        for bounds in ([math.nan], [1, math.inf], [-math.inf, 1]):
            with self.subTest(bounds=bounds), self.assertRaises(HistogramBucketError):
                HistogramBucketAggregator(bounds)

    def test_rejects_bool_bounds(self) -> None:
        with self.assertRaises(HistogramBucketError):
            HistogramBucketAggregator([True, 2])

    def test_rejects_non_numeric_bounds(self) -> None:
        for bounds in ("123", b"12", ["1", "2"], [1, None], [1, [2]]):
            with self.subTest(bounds=bounds), self.assertRaises(HistogramBucketError):
                HistogramBucketAggregator(bounds)  # type: ignore[arg-type]

    def test_rejects_non_iterable_bounds(self) -> None:
        with self.assertRaises(HistogramBucketError):
            HistogramBucketAggregator(5)  # type: ignore[arg-type]


class TestObserveBuckets(unittest.TestCase):
    def test_cumulative_counts_use_less_than_or_equal(self) -> None:
        agg = HistogramBucketAggregator([1, 2, 5])
        agg.observe(1)  # exactly on a bound lands in that bucket
        agg.observe(2)
        agg.observe(3)
        agg.observe(5)
        snap = agg.snapshot()
        self.assertEqual(
            [(b.upper_bound, b.cumulative_count) for b in snap.buckets],
            [(1, 1), (2, 2), (5, 4)],
        )
        self.assertEqual(snap.count, 4)

    def test_values_above_largest_bound_only_count_toward_total_count(self) -> None:
        agg = HistogramBucketAggregator([1, 2])
        agg.observe(100)
        snap = agg.snapshot()
        self.assertEqual([b.cumulative_count for b in snap.buckets], [0, 0])
        self.assertEqual(snap.count, 1)
        self.assertEqual(snap.total, Fraction(100))

    def test_values_below_smallest_bound_fill_every_bucket(self) -> None:
        agg = HistogramBucketAggregator([10, 20, 30])
        agg.observe(-3)
        agg.observe(0)
        snap = agg.snapshot()
        self.assertEqual([b.cumulative_count for b in snap.buckets], [2, 2, 2])
        self.assertEqual(snap.minimum, -3)

    def test_cumulative_counts_are_monotonic_non_decreasing(self) -> None:
        agg = HistogramBucketAggregator([1, 2, 3, 4])
        agg.observe_many([0.5, 1.5, 1.7, 3.9, 9, 2.0])
        counts = [b.cumulative_count for b in agg.snapshot().buckets]
        self.assertEqual(counts, sorted(counts))
        self.assertEqual(counts, [1, 4, 4, 5])

    def test_single_bound_histogram(self) -> None:
        agg = HistogramBucketAggregator([0])
        agg.observe_many([-1, 0, 1])
        snap = agg.snapshot()
        self.assertEqual(snap.buckets, (BucketCount(0, 2),))
        self.assertEqual(snap.count, 3)

    def test_duplicate_observations_are_counted_each_time(self) -> None:
        agg = HistogramBucketAggregator([1])
        agg.observe_many([1, 1, 1])
        snap = agg.snapshot()
        self.assertEqual(snap.buckets, (BucketCount(1, 3),))
        self.assertEqual(snap.count, 3)
        self.assertEqual(snap.total, Fraction(3))

    def test_float_bounds_compare_exactly(self) -> None:
        agg = HistogramBucketAggregator([0.1])
        agg.observe(0.1)
        agg.observe(0.10000000000000002)
        counts = [b.cumulative_count for b in agg.snapshot().buckets]
        self.assertEqual(counts, [1])

    def test_observe_many_accepts_generator(self) -> None:
        agg = HistogramBucketAggregator([5])
        agg.observe_many(x for x in range(10))
        snap = agg.snapshot()
        self.assertEqual(snap.count, 10)
        self.assertEqual(snap.buckets, (BucketCount(5, 6),))

    def test_observe_many_with_empty_iterable_changes_nothing(self) -> None:
        agg = HistogramBucketAggregator([1])
        agg.observe_many([])
        self.assertEqual(agg.snapshot().count, 0)


class TestCountSumMinMax(unittest.TestCase):
    def test_count_sum_min_max_for_integers(self) -> None:
        agg = HistogramBucketAggregator([10])
        agg.observe_many([4, -2, 7, 11])
        snap = agg.snapshot()
        self.assertEqual(snap.count, 4)
        self.assertEqual(snap.total, Fraction(20))
        self.assertEqual(snap.minimum, -2)
        self.assertEqual(snap.maximum, 11)

    def test_total_is_exact_for_floats(self) -> None:
        agg = HistogramBucketAggregator([1])
        agg.observe_many([0.1] * 10)
        snap = agg.snapshot()
        # Fraction(0.1) is the exact binary value, so ten copies sum to exactly
        # ten times that value, with no float rounding error.
        self.assertEqual(snap.total, 10 * Fraction(0.1))
        self.assertNotEqual(snap.total, Fraction(1))

    def test_total_is_exact_for_large_integers(self) -> None:
        big = 10**30
        agg = HistogramBucketAggregator([1])
        agg.observe_many([big, 1, -big])
        self.assertEqual(agg.snapshot().total, Fraction(1))

    def test_minimum_and_maximum_keep_original_type(self) -> None:
        agg = HistogramBucketAggregator([1])
        agg.observe(2.5)
        agg.observe(-0.5)
        snap = agg.snapshot()
        self.assertEqual(snap.minimum, -0.5)
        self.assertEqual(snap.maximum, 2.5)

    def test_single_observation_sets_min_and_max_to_it(self) -> None:
        agg = HistogramBucketAggregator([1])
        agg.observe(3)
        snap = agg.snapshot()
        self.assertEqual((snap.minimum, snap.maximum), (3, 3))

    def test_zero_is_a_valid_observation(self) -> None:
        agg = HistogramBucketAggregator([0])
        agg.observe(0)
        snap = agg.snapshot()
        self.assertEqual(snap.buckets, (BucketCount(0, 1),))
        self.assertEqual(snap.total, Fraction(0))
        self.assertEqual((snap.minimum, snap.maximum), (0, 0))


class TestObservationValidation(unittest.TestCase):
    def test_rejects_non_finite_observations(self) -> None:
        agg = HistogramBucketAggregator([1])
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(HistogramBucketError):
                agg.observe(value)

    def test_rejects_bool_observations(self) -> None:
        agg = HistogramBucketAggregator([1])
        with self.assertRaises(HistogramBucketError):
            agg.observe(True)

    def test_rejects_non_numeric_observations(self) -> None:
        agg = HistogramBucketAggregator([1])
        for value in ("1", None, [1], Fraction(1, 2)):
            with self.subTest(value=value), self.assertRaises(HistogramBucketError):
                agg.observe(value)  # type: ignore[arg-type]

    def test_invalid_observation_leaves_state_unchanged(self) -> None:
        agg = HistogramBucketAggregator([1])
        agg.observe(0)
        with self.assertRaises(HistogramBucketError):
            agg.observe(math.nan)
        snap = agg.snapshot()
        self.assertEqual(snap.count, 1)
        self.assertEqual(snap.total, Fraction(0))
        self.assertEqual(snap.buckets, (BucketCount(1, 1),))

    def test_observe_many_keeps_values_before_invalid_one(self) -> None:
        agg = HistogramBucketAggregator([10])
        with self.assertRaises(HistogramBucketError):
            agg.observe_many([1, 2, "bad", 3])
        snap = agg.snapshot()
        self.assertEqual(snap.count, 2)
        self.assertEqual(snap.total, Fraction(3))
        self.assertEqual(snap.maximum, 2)


class TestSnapshotIsolation(unittest.TestCase):
    def test_snapshot_does_not_change_after_later_observations(self) -> None:
        agg = HistogramBucketAggregator([1, 2])
        agg.observe(0)
        before = agg.snapshot()
        agg.observe(1.5)
        agg.observe(9)
        self.assertEqual(before.count, 1)
        self.assertEqual(before.buckets, (BucketCount(1, 1), BucketCount(2, 1)))
        self.assertEqual(before.maximum, 0)

    def test_snapshot_is_frozen(self) -> None:
        snap = HistogramBucketAggregator([1]).snapshot()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.count = 5  # type: ignore[misc]

    def test_bucket_count_is_frozen(self) -> None:
        bucket = BucketCount(1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            bucket.cumulative_count = 3  # type: ignore[misc]

    def test_repeated_snapshots_are_equal_and_deterministic(self) -> None:
        agg = HistogramBucketAggregator([1, 3])
        agg.observe_many([0.5, 2, 4])
        self.assertEqual(agg.snapshot(), agg.snapshot())

    def test_same_input_yields_same_snapshot(self) -> None:
        values = [3, 0.25, -1, 7, 2]
        first = HistogramBucketAggregator([1, 2, 5])
        second = HistogramBucketAggregator([1, 2, 5])
        first.observe_many(values)
        second.observe_many(values)
        self.assertEqual(first.snapshot(), second.snapshot())


if __name__ == "__main__":
    unittest.main()
