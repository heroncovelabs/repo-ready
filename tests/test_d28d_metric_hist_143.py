import json
import unittest

from repo_ready.d28d_metric_hist_143 import FixedBucketHistogram, HistogramBucket

BOUNDS = (10.0, 20.0, 50.0)


def make(*values: object) -> FixedBucketHistogram:
    h = FixedBucketHistogram(BOUNDS)
    h.record_many(values)
    return h


class TestConstruction(unittest.TestCase):
    def test_bounds_are_stored_as_floats(self) -> None:
        h = FixedBucketHistogram([1, 2, 3])
        self.assertEqual(h.bounds, (1.0, 2.0, 3.0))
        self.assertEqual(h.total, 0)

    def test_accepts_tuple_and_list(self) -> None:
        self.assertEqual(FixedBucketHistogram((1.0,)).bounds, (1.0,))
        self.assertEqual(FixedBucketHistogram([1.0]).bounds, (1.0,))

    def test_rejects_non_sequence_bounds(self) -> None:
        for bad in (None, 5, "10,20", b"10", {10.0}, (x for x in [1.0])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                FixedBucketHistogram(bad)  # type: ignore[arg-type]

    def test_rejects_empty_bounds(self) -> None:
        with self.assertRaises(ValueError):
            FixedBucketHistogram([])

    def test_rejects_non_numeric_bound(self) -> None:
        for bad in ("10", None, [10.0], True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                FixedBucketHistogram([bad])  # type: ignore[list-item]

    def test_rejects_non_finite_bound(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                FixedBucketHistogram([bad])

    def test_rejects_huge_int_bound_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            FixedBucketHistogram([10**400])

    def test_rejects_non_positive_bound(self) -> None:
        for bad in (0, 0.0, -1.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                FixedBucketHistogram([bad])

    def test_rejects_non_increasing_bounds(self) -> None:
        for bad in ([10.0, 10.0], [20.0, 10.0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                FixedBucketHistogram(bad)


class TestRecord(unittest.TestCase):
    def test_bucket_assignment_and_boundaries(self) -> None:
        h = make(0, 9.99, 10, 19.99, 20, 49.99, 50, 1e9)
        self.assertEqual([b.count for b in h.buckets()], [2, 2, 2, 2])
        self.assertEqual(h.total, 8)

    def test_value_equal_to_bound_goes_to_next_bucket(self) -> None:
        h = make(10)
        self.assertEqual(h.buckets()[1].count, 1)
        self.assertEqual(h.buckets()[0].count, 0)

    def test_accepts_int_and_float(self) -> None:
        h = make(5, 5.5)
        self.assertEqual(h.total, 2)

    def test_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            make(True)

    def test_rejects_non_numeric(self) -> None:
        for bad in ("5", None, [5], {"v": 5}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                make(bad)

    def test_rejects_nan_and_inf(self) -> None:
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                make(bad)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            make(-0.001)

    def test_rejects_huge_int_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            make(10**400)

    def test_record_many_rejects_string_and_none(self) -> None:
        h = FixedBucketHistogram(BOUNDS)
        for bad in ("123", b"1", None, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                h.record_many(bad)  # type: ignore[arg-type]
        self.assertEqual(h.total, 0)

    def test_record_many_validates_each_value(self) -> None:
        h = FixedBucketHistogram(BOUNDS)
        with self.assertRaises(TypeError):
            h.record_many([1, 2, "x"])
        self.assertEqual(h.total, 2)

    def test_record_many_accepts_empty_iterable(self) -> None:
        h = FixedBucketHistogram(BOUNDS)
        h.record_many([])
        self.assertEqual(h.total, 0)


class TestBuckets(unittest.TestCase):
    def test_bucket_edges(self) -> None:
        buckets = FixedBucketHistogram(BOUNDS).buckets()
        self.assertEqual(
            buckets,
            (
                HistogramBucket(lower=0.0, upper=10.0, count=0),
                HistogramBucket(lower=10.0, upper=20.0, count=0),
                HistogramBucket(lower=20.0, upper=50.0, count=0),
                HistogramBucket(lower=50.0, upper=None, count=0),
            ),
        )

    def test_buckets_is_deterministic_and_sized(self) -> None:
        h = make(1, 30)
        self.assertEqual(len(h.buckets()), len(BOUNDS) + 1)
        self.assertEqual(h.buckets(), h.buckets())


class TestPercentile(unittest.TestCase):
    def test_empty_returns_none(self) -> None:
        self.assertIsNone(FixedBucketHistogram(BOUNDS).percentile(50))

    def test_single_value_all_percentiles(self) -> None:
        h = make(15)
        self.assertEqual(h.percentile(0), 10.0)
        self.assertEqual(h.percentile(50), 15.0)
        self.assertEqual(h.percentile(100), 20.0)

    def test_linear_interpolation_within_bucket(self) -> None:
        # four values all in [10, 20): p50 -> rank 2 -> 10 + 2/4 * 10
        h = make(11, 12, 13, 14)
        self.assertEqual(h.percentile(50), 15.0)
        self.assertEqual(h.percentile(25), 12.5)

    def test_interpolation_across_buckets(self) -> None:
        h = make(5, 5, 15, 15)  # two in [0,10), two in [10,20)
        self.assertEqual(h.percentile(50), 10.0)
        self.assertEqual(h.percentile(75), 15.0)
        self.assertEqual(h.percentile(100), 20.0)

    def test_skips_empty_buckets(self) -> None:
        h = make(1, 45)  # bucket 0 and bucket 2
        self.assertEqual(h.percentile(100), 50.0)
        self.assertEqual(h.percentile(75), 35.0)

    def test_overflow_reports_lower_edge(self) -> None:
        h = make(100, 200)
        self.assertEqual(h.percentile(50), 50.0)
        self.assertEqual(h.percentile(100), 50.0)

    def test_monotonic_in_p(self) -> None:
        h = make(1, 5, 12, 18, 25, 33, 49, 70)
        values = [h.percentile(p) for p in range(0, 101, 5)]
        self.assertEqual(values, sorted(values))

    def test_accepts_float_and_int_p(self) -> None:
        h = make(5)
        self.assertEqual(h.percentile(50.0), h.percentile(50))

    def test_rejects_out_of_range_p(self) -> None:
        h = make(5)
        for bad in (-0.1, 100.1, float("nan"), float("inf"), 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                h.percentile(bad)

    def test_rejects_non_numeric_p(self) -> None:
        h = make(5)
        for bad in ("50", None, [50], True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                h.percentile(bad)

    def test_invalid_p_checked_even_when_empty(self) -> None:
        with self.assertRaises(ValueError):
            FixedBucketHistogram(BOUNDS).percentile(101)


class TestMerge(unittest.TestCase):
    def test_merge_adds_counts_without_mutating_operands(self) -> None:
        a = make(1, 15)
        b = make(15, 60)
        merged = a.merge(b)
        self.assertEqual([x.count for x in merged.buckets()], [1, 2, 0, 1])
        self.assertEqual(a.total, 2)
        self.assertEqual(b.total, 2)

    def test_merge_is_commutative(self) -> None:
        a = make(1, 30)
        b = make(12)
        self.assertEqual(a.merge(b), b.merge(a))

    def test_merge_with_empty_is_identity(self) -> None:
        a = make(1, 30)
        self.assertEqual(a.merge(FixedBucketHistogram(BOUNDS)), a)

    def test_merge_rejects_different_bounds(self) -> None:
        with self.assertRaises(ValueError):
            make(1).merge(FixedBucketHistogram([10.0, 21.0, 50.0]))

    def test_merge_rejects_different_length_bounds(self) -> None:
        with self.assertRaises(ValueError):
            make(1).merge(FixedBucketHistogram([10.0]))

    def test_merge_rejects_non_histogram(self) -> None:
        for bad in (None, {"counts": [1]}, [1, 2], 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                make(1).merge(bad)

    def test_merge_percentile_matches_single_histogram(self) -> None:
        values_a = [1, 2, 3, 30]
        values_b = [12, 40, 41]
        merged = make(*values_a).merge(make(*values_b))
        combined = make(*values_a, *values_b)
        self.assertEqual(merged, combined)
        self.assertEqual(merged.percentile(90), combined.percentile(90))


class TestExport(unittest.TestCase):
    def test_to_dict(self) -> None:
        h = make(5, 15, 15, 100)
        self.assertEqual(
            h.to_dict(),
            {"bounds": [10.0, 20.0, 50.0], "counts": [1, 2, 0, 1], "total": 4},
        )

    def test_to_dict_returns_fresh_copy(self) -> None:
        h = make(5)
        d = h.to_dict()
        d["counts"][0] = 99  # type: ignore[index]
        self.assertEqual(h.total, 1)

    def test_to_json_is_compact_sorted_and_stable(self) -> None:
        h = make(5, 15)
        text = h.to_json()
        self.assertEqual(
            text,
            '{"bounds":[10.0,20.0,50.0],"counts":[1,1,0,0],"total":2}',
        )
        self.assertEqual(text, make(15, 5).to_json())
        self.assertEqual(json.loads(text), h.to_dict())

    def test_to_json_empty(self) -> None:
        self.assertEqual(
            FixedBucketHistogram([1.0]).to_json(),
            '{"bounds":[1.0],"counts":[0,0],"total":0}',
        )


class TestEquality(unittest.TestCase):
    def test_equal_when_bounds_and_counts_match(self) -> None:
        self.assertEqual(make(1, 2), make(2, 1))

    def test_not_equal_on_different_counts_or_bounds(self) -> None:
        self.assertNotEqual(make(1), make(1, 1))
        self.assertNotEqual(make(1), FixedBucketHistogram([10.0, 20.0]))

    def test_not_equal_to_other_types(self) -> None:
        self.assertNotEqual(make(1), {"total": 1})

    def test_unhashable_because_mutable(self) -> None:
        with self.assertRaises(TypeError):
            hash(make(1))


if __name__ == "__main__":
    unittest.main()
