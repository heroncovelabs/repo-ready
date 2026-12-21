import json
import unittest

from repo_ready.ops_tools_metric_series_downsampler import (
    MetricBucket,
    MetricPoint,
    downsample,
)


class TestDownsample(unittest.TestCase):
    def test_groups_samples_into_fixed_buckets(self) -> None:
        points = [(0, 1.0), (5, 3.0), (9.999, 2.0), (10, 7.0), (25, 4.0)]
        buckets = downsample(points, 10)
        self.assertEqual(
            buckets,
            [
                MetricBucket(start=0, end=10, count=3, min=1.0, avg=2.0, max=3.0),
                MetricBucket(start=10, end=20, count=1, min=7.0, avg=7.0, max=7.0),
                MetricBucket(start=20, end=30, count=1, min=4.0, avg=4.0, max=4.0),
            ],
        )

    def test_empty_buckets_are_omitted(self) -> None:
        buckets = downsample([(1, 1.0), (95, 2.0)], 10)
        self.assertEqual([b.start for b in buckets], [0, 90])

    def test_empty_input_returns_no_buckets(self) -> None:
        self.assertEqual(downsample([], 60), [])

    def test_output_is_independent_of_input_order(self) -> None:
        points = [(t, float(t % 7) * 0.1) for t in range(0, 120, 3)]
        expected = downsample(points, 30)
        self.assertEqual(downsample(list(reversed(points)), 30), expected)
        self.assertEqual(downsample(points[1::2] + points[::2], 30), expected)

    def test_origin_shifts_bucket_alignment(self) -> None:
        buckets = downsample([(4, 1.0), (6, 2.0), (16, 3.0)], 10, origin=5)
        self.assertEqual(
            [(b.start, b.end, b.count) for b in buckets],
            [(-5, 5, 1), (5, 15, 1), (15, 25, 1)],
        )

    def test_negative_timestamps_floor_toward_earlier_bucket(self) -> None:
        buckets = downsample([(-0.5, 1.0), (0, 2.0)], 1)
        self.assertEqual([(b.start, b.count) for b in buckets], [(-1, 1), (0, 1)])

    def test_fractional_bucket_width(self) -> None:
        buckets = downsample([(0.1, 1.0), (0.3, 3.0), (0.6, 5.0)], 0.5)
        self.assertEqual([b.count for b in buckets], [2, 1])
        self.assertEqual(buckets[0].avg, 2.0)
        self.assertEqual(buckets[1].start, 0.5)

    def test_average_is_exactly_rounded(self) -> None:
        buckets = downsample([(0, 0.1)] * 10, 60)
        self.assertEqual(buckets[0].avg, 0.1)

    def test_negative_values_are_supported(self) -> None:
        buckets = downsample([(0, -3.0), (1, 1.0), (2, -1.0)], 10)
        self.assertEqual(buckets[0], MetricBucket(0, 10, 3, -3.0, -1.0, 1.0))

    def test_accepts_metric_points_lists_and_generators(self) -> None:
        mixed = [MetricPoint(0, 2.0), [1, 4.0], (2, 6.0)]
        self.assertEqual(downsample(mixed, 10)[0].avg, 4.0)
        generated = downsample(((t, 1.0) for t in range(3)), 10)
        self.assertEqual(generated[0].count, 3)

    def test_to_dict_is_json_serialisable(self) -> None:
        bucket = downsample([(0, 1), (1, 2)], 60)[0]
        self.assertEqual(
            json.dumps(bucket.to_dict()),
            '{"start": 0, "end": 60, "count": 2, "min": 1, "avg": 1.5, "max": 2}',
        )


class TestInvalidInput(unittest.TestCase):
    def test_bucket_seconds_must_be_positive(self) -> None:
        for width in (0, -1, -0.5):
            with self.assertRaises(ValueError):
                downsample([(0, 1.0)], width)

    def test_bucket_seconds_must_be_finite_number(self) -> None:
        with self.assertRaises(ValueError):
            downsample([(0, 1.0)], float("inf"))
        with self.assertRaises(ValueError):
            downsample([(0, 1.0)], float("nan"))
        for width in ("10", None, True):
            with self.assertRaises(TypeError):
                downsample([(0, 1.0)], width)  # type: ignore[arg-type]

    def test_origin_must_be_finite_number(self) -> None:
        with self.assertRaises(ValueError):
            downsample([(0, 1.0)], 10, origin=float("-inf"))
        with self.assertRaises(TypeError):
            downsample([(0, 1.0)], 10, origin="0")  # type: ignore[arg-type]

    def test_points_must_be_iterable(self) -> None:
        for points in (None, 5, "0,1", b"01"):
            with self.assertRaises(TypeError):
                downsample(points, 10)  # type: ignore[arg-type]

    def test_malformed_points_are_rejected_with_index(self) -> None:
        for bad in ((1,), (1, 2, 3), {"timestamp": 0, "value": 1}, 7):
            with self.assertRaisesRegex(TypeError, "point 1"):
                downsample([(0, 1.0), bad], 10)  # type: ignore[list-item]

    def test_non_numeric_sample_fields_are_rejected(self) -> None:
        for bad in (("0", 1.0), (0, "1"), (0, None), (False, 1.0), (0, True)):
            with self.assertRaisesRegex(TypeError, "point 0"):
                downsample([bad], 10)  # type: ignore[list-item]

    def test_non_finite_sample_fields_are_rejected(self) -> None:
        for bad in ((float("nan"), 1.0), (0, float("inf")), (0, float("nan"))):
            with self.assertRaisesRegex(ValueError, "point 0"):
                downsample([bad], 10)

    def test_metric_point_validates_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            MetricPoint(0, float("inf"))
        with self.assertRaises(TypeError):
            MetricPoint("0", 1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
