import math
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.histogram_bucket_aggregator_m23p1 import (
    HistogramBucket,
    HistogramSnapshot,
    aggregate_histogram,
)


def _counts(snapshot: HistogramSnapshot) -> list[int]:
    return [bucket.cumulative_count for bucket in snapshot.buckets]


class TestHappyPath(unittest.TestCase):
    def test_cumulative_buckets_and_statistics(self) -> None:
        snapshot = aggregate_histogram([0.5, 3, 1, 7, 12, 2], [1, 5, 10])
        self.assertEqual(
            snapshot.buckets,
            (
                HistogramBucket(1, 2),
                HistogramBucket(5, 4),
                HistogramBucket(10, 5),
                HistogramBucket(math.inf, 6),
            ),
        )
        self.assertEqual(snapshot.count, 6)
        self.assertEqual(snapshot.sum, Fraction(51, 2))
        self.assertEqual(snapshot.min, 0.5)
        self.assertEqual(snapshot.max, 12)

    def test_value_equal_to_bound_is_included(self) -> None:
        snapshot = aggregate_histogram([1, 5, 10], [1, 5, 10])
        self.assertEqual(_counts(snapshot), [1, 2, 3, 3])

    def test_values_below_first_bound_and_negatives(self) -> None:
        snapshot = aggregate_histogram([-5, -1, 0], [-2, 0])
        self.assertEqual(_counts(snapshot), [1, 3, 3])
        self.assertEqual(snapshot.sum, -6)
        self.assertEqual(snapshot.min, -5)
        self.assertEqual(snapshot.max, 0)

    def test_overflow_bucket_holds_total(self) -> None:
        snapshot = aggregate_histogram([100, 200], [1, 2])
        self.assertEqual(_counts(snapshot), [0, 0, 2])
        self.assertEqual(snapshot.buckets[-1].upper_bound, math.inf)

    def test_sum_is_exact_for_floats(self) -> None:
        snapshot = aggregate_histogram([0.1] * 10, [1])
        self.assertEqual(snapshot.sum, Fraction(0.1) * 10)
        self.assertNotEqual(snapshot.sum, Fraction(sum([0.1] * 10)))

    def test_sum_is_order_independent(self) -> None:
        values = [1e16, 1.0, -1e16, 0.25]
        forward = aggregate_histogram(values, [0])
        backward = aggregate_histogram(list(reversed(values)), [0])
        self.assertEqual(forward, backward)
        self.assertEqual(forward.sum, Fraction(5, 4))

    def test_mixed_numeric_types(self) -> None:
        snapshot = aggregate_histogram(
            [Decimal("0.1"), Fraction(1, 3), 2, 2.5], [Decimal("0.5"), Fraction(5, 2)]
        )
        self.assertEqual(_counts(snapshot), [2, 4, 4])
        self.assertEqual(snapshot.sum, Fraction(1, 10) + Fraction(1, 3) + 2 + Fraction(5, 2))
        self.assertEqual(snapshot.min, Decimal("0.1"))
        self.assertEqual(snapshot.max, 2.5)

    def test_bound_objects_are_preserved(self) -> None:
        bounds = [Decimal("0.5"), 2]
        snapshot = aggregate_histogram([1], bounds)
        self.assertEqual(
            [bucket.upper_bound for bucket in snapshot.buckets], [Decimal("0.5"), 2, math.inf]
        )
        self.assertIsInstance(snapshot.buckets[0].upper_bound, Decimal)

    def test_accepts_generator_and_tuple_bounds(self) -> None:
        snapshot = aggregate_histogram((x for x in range(5)), (1, 3))
        self.assertEqual(_counts(snapshot), [2, 4, 5])
        self.assertEqual(snapshot.sum, 10)

    def test_deterministic_repeated_calls(self) -> None:
        values = [3, 1, 4, 1, 5, 9, 2, 6]
        self.assertEqual(
            aggregate_histogram(values, [2, 4, 8]), aggregate_histogram(values, [2, 4, 8])
        )

    def test_inputs_not_mutated(self) -> None:
        values = [3, 1, 2]
        bounds = [2, 1.5 + 1.5]
        aggregate_histogram(values, bounds)
        self.assertEqual(values, [3, 1, 2])
        self.assertEqual(bounds, [2, 3.0])

    def test_snapshot_is_immutable(self) -> None:
        snapshot = aggregate_histogram([1], [1])
        with self.assertRaises(AttributeError):
            snapshot.count = 5  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_no_observations(self) -> None:
        snapshot = aggregate_histogram([], [1, 2])
        self.assertEqual(_counts(snapshot), [0, 0, 0])
        self.assertEqual(snapshot.count, 0)
        self.assertEqual(snapshot.sum, 0)
        self.assertIsInstance(snapshot.sum, Fraction)
        self.assertIsNone(snapshot.min)
        self.assertIsNone(snapshot.max)

    def test_no_bounds_yields_only_overflow_bucket(self) -> None:
        snapshot = aggregate_histogram([1, 2, 3], [])
        self.assertEqual(snapshot.buckets, (HistogramBucket(math.inf, 3),))

    def test_single_observation_is_min_and_max(self) -> None:
        snapshot = aggregate_histogram([4], [5])
        self.assertEqual(snapshot.min, 4)
        self.assertEqual(snapshot.max, 4)

    def test_min_max_ties_keep_first_seen_object(self) -> None:
        snapshot = aggregate_histogram([1, 1.0, Decimal(1)], [2])
        self.assertIsInstance(snapshot.min, int)
        self.assertIsInstance(snapshot.max, int)

    def test_negative_zero_and_zero(self) -> None:
        snapshot = aggregate_histogram([-0.0, 0], [0])
        self.assertEqual(_counts(snapshot), [2, 2])
        self.assertEqual(snapshot.sum, 0)

    def test_large_integers_are_exact(self) -> None:
        big = 10**400
        snapshot = aggregate_histogram([big, 1], [big - 1])
        self.assertEqual(_counts(snapshot), [1, 2])
        self.assertEqual(snapshot.sum, big + 1)

    def test_tiny_float_difference_from_bound(self) -> None:
        bound = 0.3
        above = math.nextafter(bound, 1.0)
        snapshot = aggregate_histogram([bound, above], [bound])
        self.assertEqual(_counts(snapshot), [1, 2])


class TestErrors(unittest.TestCase):
    def test_bool_observation_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, r"observations\[1\]"):
            aggregate_histogram([1, True], [1])

    def test_string_observation_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, r"observations\[0\].*str"):
            aggregate_histogram(["1"], [1])

    def test_none_observation_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_histogram([None], [1])

    def test_complex_observation_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_histogram([1j], [1])

    def test_nan_observation_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            aggregate_histogram([math.nan], [1])

    def test_infinite_observation_rejected(self) -> None:
        for value in (math.inf, -math.inf, Decimal("Infinity"), Decimal("NaN")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                aggregate_histogram([value], [1])

    def test_observations_string_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "observations"):
            aggregate_histogram("123", [1])  # type: ignore[arg-type]

    def test_observations_non_iterable_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "observations"):
            aggregate_histogram(5, [1])  # type: ignore[arg-type]

    def test_bounds_non_sequence_rejected(self) -> None:
        for bounds in ({1, 2}, 5, "12", None, (x for x in [1])):
            with self.subTest(bounds=bounds), self.assertRaisesRegex(TypeError, "bounds"):
                aggregate_histogram([1], bounds)  # type: ignore[arg-type]

    def test_bound_bad_type_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, r"bounds\[1\]"):
            aggregate_histogram([1], [1, "2"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            aggregate_histogram([1], [False])  # type: ignore[list-item]

    def test_non_finite_bound_rejected(self) -> None:
        for bound in (math.inf, math.nan, Decimal("-Infinity")):
            with self.subTest(bound=bound), self.assertRaisesRegex(ValueError, "finite"):
                aggregate_histogram([1], [1, bound])

    def test_unsorted_bounds_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            aggregate_histogram([1], [5, 1])

    def test_duplicate_bounds_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            aggregate_histogram([1], [1, 2, 2])

    def test_numerically_equal_bounds_of_different_types_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            aggregate_histogram([1], [Decimal("0.5"), Fraction(1, 2)])

    def test_bounds_validated_even_without_observations(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_histogram([], [2, 1])


if __name__ == "__main__":
    unittest.main()
