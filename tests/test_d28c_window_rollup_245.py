import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_245 import (
    MetricPoint,
    WindowRollup,
    percentile,
    rollup_windows,
)

UTC = timezone.utc
BASE = datetime(2024, 1, 1, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return BASE + timedelta(seconds=seconds)


class TestPercentile(unittest.TestCase):
    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.0], 50), 7.0)
        self.assertEqual(percentile([7.0], 95), 7.0)

    def test_linear_interpolation(self) -> None:
        values = [float(v) for v in range(1, 11)]
        self.assertAlmostEqual(percentile(values, 50), 5.5)
        self.assertAlmostEqual(percentile(values, 95), 9.55)
        self.assertEqual(percentile(values, 0), 1.0)
        self.assertEqual(percentile(values, 100), 10.0)

    def test_unsorted_input(self) -> None:
        self.assertEqual(percentile([3.0, 1.0, 2.0], 50), 2.0)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)
        for q in (-1, 101, True, "50"):
            with self.subTest(q=q), self.assertRaises(ValueError):
                percentile([1.0], q)  # type: ignore[arg-type]


class TestFixedWindows(unittest.TestCase):
    def test_happy_path(self) -> None:
        points = [
            MetricPoint(at(0), 1.0),
            MetricPoint(at(30), 3.0),
            MetricPoint(at(59), 2.0),
            MetricPoint(at(60), 10.0),
        ]
        result = rollup_windows(points, window_seconds=60)
        self.assertEqual(len(result), 2)
        first, second = result
        self.assertAlmostEqual(first.p95, 2.9)
        self.assertEqual(
            first,
            WindowRollup(
                start=at(0),
                end=at(60),
                count=3,
                total=6.0,
                minimum=1.0,
                maximum=3.0,
                mean=2.0,
                p50=2.0,
                p95=first.p95,
            ),
        )
        self.assertEqual((second.start, second.count, second.p50), (at(60), 1, 10.0))

    def test_aligned_to_epoch(self) -> None:
        result = rollup_windows([MetricPoint(at(125), 1.0)], window_seconds=60)
        self.assertEqual(result[0].start, at(120))
        self.assertEqual(result[0].end, at(180))

    def test_boundary_timestamp_starts_new_window(self) -> None:
        result = rollup_windows(
            [MetricPoint(at(59.999999), 1.0), MetricPoint(at(60), 2.0)],
            window_seconds=60,
        )
        self.assertEqual([(r.start, r.count) for r in result], [(at(0), 1), (at(60), 1)])

    def test_gap_filling(self) -> None:
        result = rollup_windows(
            [MetricPoint(at(0), 1.0), MetricPoint(at(180), 2.0)], window_seconds=60
        )
        self.assertEqual([r.count for r in result], [1, 0, 0, 1])
        gap = result[1]
        self.assertEqual((gap.start, gap.end), (at(60), at(120)))
        self.assertEqual(gap.total, 0.0)
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.maximum)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)

    def test_range_extends_and_filters(self) -> None:
        points = [
            MetricPoint(at(-1), 99.0),
            MetricPoint(at(70), 1.0),
            MetricPoint(at(240), 99.0),
        ]
        result = rollup_windows(points, window_seconds=60, start=at(0), end=at(240))
        self.assertEqual([r.start for r in result], [at(0), at(60), at(120), at(180)])
        self.assertEqual([r.count for r in result], [0, 1, 0, 0])

    def test_unaligned_range_rounds_outward(self) -> None:
        result = rollup_windows([], window_seconds=60, start=at(30), end=at(90))
        self.assertEqual([(r.start, r.end) for r in result], [(at(0), at(60)), (at(60), at(120))])

    def test_range_without_points_is_gap_filled(self) -> None:
        result = rollup_windows([], window_seconds=60, start=at(0), end=at(120))
        self.assertEqual([r.count for r in result], [0, 0])

    def test_ordering_is_deterministic(self) -> None:
        points = [MetricPoint(at(s), float(s)) for s in (300, 0, 150, 61, 5)]
        forward = rollup_windows(points, window_seconds=60)
        backward = rollup_windows(list(reversed(points)), window_seconds=60)
        self.assertEqual(forward, backward)
        starts = [r.start for r in forward]
        self.assertEqual(starts, sorted(starts))

    def test_non_utc_timestamps_normalised(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        local = datetime(2024, 1, 1, 2, 0, 30, tzinfo=plus_two)
        result = rollup_windows([MetricPoint(local, 1.0)], window_seconds=60)
        self.assertEqual(result[0].start, BASE)
        self.assertEqual(result[0].start.tzinfo, UTC)

    def test_mapping_records(self) -> None:
        result = rollup_windows(
            [{"timestamp": at(0), "value": 2}, {"timestamp": at(1), "value": 4.0}],
            window_seconds=60,
        )
        self.assertEqual(result[0].count, 2)
        self.assertEqual(result[0].mean, 3.0)

    def test_empty_inputs(self) -> None:
        self.assertEqual(rollup_windows([], window_seconds=60), [])
        self.assertEqual(rollup_windows([], window_seconds=60, start=at(0)), [])
        self.assertEqual(
            rollup_windows([MetricPoint(at(0), 1.0)], window_seconds=60, start=at(60)),
            [],
        )

    def test_accepts_generator(self) -> None:
        result = rollup_windows((MetricPoint(at(s), 1.0) for s in (0, 1)), window_seconds=10)
        self.assertEqual(result[0].count, 2)


class TestTumblingWindows(unittest.TestCase):
    def test_anchored_at_first_point(self) -> None:
        points = [MetricPoint(at(125), 1.0), MetricPoint(at(184), 2.0), MetricPoint(at(185), 3.0)]
        result = rollup_windows(points, window_seconds=60, mode="tumbling")
        self.assertEqual([(r.start, r.count) for r in result], [(at(125), 2), (at(185), 1)])

    def test_anchored_at_start(self) -> None:
        result = rollup_windows(
            [MetricPoint(at(50), 1.0)],
            window_seconds=60,
            mode="tumbling",
            start=at(10),
            end=at(130),
        )
        self.assertEqual([(r.start, r.end) for r in result], [(at(10), at(70)), (at(70), at(130))])
        self.assertEqual([r.count for r in result], [1, 0])

    def test_gap_filling(self) -> None:
        points = [MetricPoint(at(7), 1.0), MetricPoint(at(37), 2.0)]
        result = rollup_windows(points, window_seconds=10, mode="tumbling")
        self.assertEqual([r.count for r in result], [1, 0, 0, 1])
        self.assertEqual(result[-1].start, at(37))

    def test_empty(self) -> None:
        self.assertEqual(rollup_windows([], window_seconds=60, mode="tumbling"), [])
        self.assertEqual(rollup_windows([], window_seconds=60, mode="tumbling", end=at(60)), [])


class TestValidation(unittest.TestCase):
    def test_window_seconds(self) -> None:
        for window in (0, -5, 1.5, True, "60", None):
            with self.subTest(window=window), self.assertRaises(ValueError):
                rollup_windows([], window_seconds=window)  # type: ignore[arg-type]

    def test_mode(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([], window_seconds=60, mode="sliding")  # type: ignore[arg-type]

    def test_range(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([], window_seconds=60, start=at(60), end=at(60))
        with self.assertRaises(ValueError):
            rollup_windows([], window_seconds=60, start=datetime(2024, 1, 1))
        with self.assertRaises(ValueError):
            rollup_windows([], window_seconds=60, end="2024-01-01")  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        cases = [
            "not a point",
            None,
            {"value": 1.0},
            {"timestamp": at(0)},
            {"timestamp": "2024-01-01T00:00:00Z", "value": 1.0},
            {"timestamp": datetime(2024, 1, 1), "value": 1.0},
            {"timestamp": at(0), "value": "1"},
            {"timestamp": at(0), "value": True},
            {"timestamp": at(0), "value": float("nan")},
            {"timestamp": at(0), "value": float("inf")},
            MetricPoint(datetime(2024, 1, 1), 1.0),
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(ValueError):
                rollup_windows([record], window_seconds=60)  # type: ignore[list-item]

    def test_error_names_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"point 1"):
            rollup_windows([MetricPoint(at(0), 1.0), {"value": 1.0}], window_seconds=60)


if __name__ == "__main__":
    unittest.main()
