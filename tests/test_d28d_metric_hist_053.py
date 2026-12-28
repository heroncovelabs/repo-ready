import json
import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_metric_hist_053 import DEFAULT_BOUNDS, Histogram, build_histogram

class TestBuildHistogram(unittest.TestCase):
    def test_inclusive_bounds_and_overflow(self) -> None:
        records = (0, 10, math.nextafter(10, math.inf), 20, 35)
        hist = build_histogram(iter(records), iter((10, 20)))
        self.assertEqual(hist.bounds, (10.0, 20.0))
        self.assertEqual(hist.counts, (2, 2, 1))
        self.assertEqual(hist.total, 5)
        self.assertEqual((hist.minimum, hist.maximum), (0.0, 35.0))

    def test_default_bounds_and_mapping_records(self) -> None:
        records = ({"latency_ms": 1, "route": "/health"}, 5, {"latency_ms": 1001})
        hist = build_histogram(records)
        self.assertEqual(hist.bounds, DEFAULT_BOUNDS)
        self.assertEqual(hist.counts[:2], (1, 1))
        self.assertFalse(any(hist.counts[2:-1]))
        self.assertEqual(hist.counts[-1], 1)

    def test_rejects_bad_bounds_even_when_no_records(self) -> None:
        for bounds in (
            (), (0,), (-1,), (10, 10.0), (20, 10), (True,), ("10",),
            (float("nan"),), (float("inf"),), (10**400,), "10", b"", None,
            {10: 20}, {10, 20},
        ):
            with self.subTest(bounds=bounds):
                with self.assertRaisesRegex(ValueError, "bounds"):
                    build_histogram([], bounds)

    def test_rejects_malformed_records_with_index(self) -> None:
        for record in (
            None, True, "5", -1, float("inf"), -float("inf"), float("nan"),
            10**400, (), {}, {"duration": 5}, {"latency_ms": "5"},
            {"latency_ms": None}, {"latency_ms": False},
        ):
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, r"record 1\b"):
                    build_histogram([0, record], (10,))

    def test_rejects_invalid_record_containers(self) -> None:
        for records in (None, 5, "", b"", bytearray(), {}, {"latency_ms": 5}):
            with self.subTest(records=records):
                with self.assertRaisesRegex(ValueError, "records"):
                    build_histogram(records, (10,))

class TestPercentile(unittest.TestCase):
    def test_interpolates_within_selected_bucket(self) -> None:
        hist = build_histogram([0, 10, 15, 20, 25, 40, 40, 40], (10, 20))
        for p, expected in ((0, 0), (12.5, 5), (25, 10), (37.5, 15),
                            (50, 20), (75, 30), (100, 40)):
            with self.subTest(p=p):
                self.assertEqual(hist.percentile(p), expected)

    def test_skips_empty_buckets_and_clips_to_observed_range(self) -> None:
        hist = build_histogram([8, 10, 35, 36], (10, 20, 30, 40))
        self.assertEqual(hist.counts, (2, 0, 0, 2, 0))
        self.assertEqual(hist.percentile(25), 9)
        self.assertEqual(hist.percentile(50), 10)
        self.assertAlmostEqual(hist.percentile(75), 33)
        self.assertEqual(hist.percentile(100), 36)

    def test_single_value_and_empty(self) -> None:
        for value in (0, 7, 40):
            hist = build_histogram([value], (10, 20))
            for p in (0, 1, 50, 99.5, 100):
                self.assertEqual(hist.percentile(p), value)
        empty = build_histogram([], (10, 20))
        self.assertEqual(empty.counts, (0, 0, 0))
        self.assertEqual(empty.total, 0)
        for p in (0, 50, 100):
            self.assertIsNone(empty.percentile(p))

    def test_large_integer_counts_do_not_overflow_rank(self) -> None:
        hist = Histogram((10,), (10**400, 0), 0, 10)
        self.assertEqual(hist.percentile(50), 5)

    def test_invalid_percentiles_even_when_empty(self) -> None:
        hist = build_histogram([])
        for p in (-1, 100.1, True, "50", None, float("inf"), float("nan"), 10**400):
            with self.subTest(p=p):
                with self.assertRaisesRegex(ValueError, "percentile"):
                    hist.percentile(p)

class TestMergeAndExport(unittest.TestCase):
    def test_merge_matches_build_and_does_not_mutate(self) -> None:
        bounds = (5, 20)
        left = build_histogram([4, 5, 100], bounds)
        right = build_histogram([0, 20, 25], bounds)
        empty = build_histogram([], bounds)
        combined = build_histogram([4, 5, 100, 0, 20, 25], bounds)
        self.assertEqual(left.merge(right), combined)
        self.assertEqual(right.merge(left).to_json(), combined.to_json())
        self.assertEqual(left.merge(empty), left)
        self.assertEqual(empty.merge(right), right)
        self.assertEqual(empty.merge(empty), empty)
        self.assertEqual(left.counts, (2, 0, 1))
        self.assertEqual(right.counts, (1, 1, 1))

    def test_rejects_incompatible_merges(self) -> None:
        hist = build_histogram([7], (10,))
        with self.assertRaisesRegex(ValueError, "different bounds"):
            hist.merge(build_histogram([], (20,)))
        with self.assertRaisesRegex(ValueError, "Histogram"):
            hist.merge(None)

    def test_json_is_stable_across_input_order(self) -> None:
        first = build_histogram([-0.0, 10, 20, 50], (10, 20))
        second = build_histogram([50, 20, 10, 0.0], (10, 20))
        expected = '{"bounds":[10.0,20.0],"counts":[2,1,1],"maximum":50.0,"minimum":0.0,"total":4}'
        self.assertEqual(first.to_json(), expected)
        self.assertEqual(second.to_json(), expected)
        self.assertEqual(
            json.loads(build_histogram([], (10,)).to_json()),
            {"bounds": [10.0], "counts": [0, 0], "maximum": None, "minimum": None, "total": 0},
        )

class TestHistogramSnapshot(unittest.TestCase):
    def test_constructor_copies_mutable_inputs(self) -> None:
        bounds, counts = [10], [1, 0]
        hist = Histogram(bounds, counts, 5, 5)
        bounds[0], counts[0] = 20, 2
        self.assertEqual(hist.bounds, (10.0,))
        self.assertEqual(hist.counts, (1, 0))
        with self.assertRaises(FrozenInstanceError):
            hist.minimum = 0

    def test_constructor_rejects_inconsistent_state(self) -> None:
        for counts, minimum, maximum in (
            ((0,), None, None),
            ((1, 0, 0), 1, 1),
            ((-1, 0), None, None),
            ((True, 0), None, None),
            ((1.0, 0), 1, 1),
            ({0, 1}, 1, 1),
            ((0, 0), 1, 1),
            ((1, 0), None, None),
            ((1, 0), 1, 2),
            ((2, 0), 3, 2),
            ((2, 0), 1, float("inf")),
            ((2, 0), 1, 11),
            ((0, 2), 10, 11),
        ):
            with self.subTest(counts=counts, minimum=minimum, maximum=maximum):
                with self.assertRaises(ValueError):
                    Histogram((10,), counts, minimum, maximum)

if __name__ == "__main__":
    unittest.main()
