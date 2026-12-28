import dataclasses
import math
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_225 import (
    MetricPoint,
    WindowRollup,
    fixed_rollup,
    tumbling_rollup,
    window_rollup,
)


def at(minute: int, second: int = 0, microsecond: int = 0) -> datetime:
    return datetime(2026, 1, 1, 0, minute, second, microsecond, tzinfo=timezone.utc)


def rec(value: object, timestamp: object = None, metric: object = "m") -> dict:
    return {
        "metric": metric,
        "timestamp": at(0) if timestamp is None else timestamp,
        "value": value,
    }


class TestTumbling(unittest.TestCase):
    def test_summary_statistics(self) -> None:
        rows = tumbling_rollup([rec(v, at(0, v)) for v in (4, 1, 3, 2)], 60)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.window_start, row.window_end), (at(0), at(1)))
        self.assertEqual((row.count, row.total, row.mean), (4, 10.0, 2.5))
        self.assertEqual((row.minimum, row.maximum), (1.0, 4.0))
        self.assertAlmostEqual(row.p50, 2.5)
        self.assertAlmostEqual(row.p95, 3.85)

    def test_gaps_are_filled(self) -> None:
        rows = tumbling_rollup([rec(1, at(0, 30)), rec(2, at(3, 30))], 60)
        self.assertEqual([r.window_start for r in rows], [at(0), at(1), at(2), at(3)])
        self.assertEqual([r.count for r in rows], [1, 0, 0, 1])
        self.assertEqual(
            rows[1], WindowRollup("m", at(1), at(2), 0, 0.0, None, None, None, None, None)
        )

    def test_boundaries_are_half_open(self) -> None:
        rows = tumbling_rollup([rec(1, at(0, 59, 999999)), rec(2, at(1))], 60)
        self.assertEqual([(r.count, r.total) for r in rows], [(1, 1.0), (1, 2.0)])

    def test_pre_epoch_alignment(self) -> None:
        moment = datetime(1969, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        row = tumbling_rollup([rec(1, moment)], 60)[0]
        self.assertEqual(row.window_start, datetime(1969, 12, 31, 23, 59, tzinfo=timezone.utc))
        self.assertEqual(row.window_end, datetime(1970, 1, 1, tzinfo=timezone.utc))

    def test_offsets_are_converted_to_utc(self) -> None:
        local = datetime(2026, 1, 1, 2, 0, tzinfo=timezone(timedelta(hours=2)))
        row = tumbling_rollup([rec(1, local)], 60)[0]
        self.assertEqual(row.window_start, at(0))
        self.assertIs(row.window_start.tzinfo, timezone.utc)

    def test_metrics_sorted_and_share_one_grid(self) -> None:
        rows = tumbling_rollup([rec(1, at(1), "b"), rec(2, at(0), "a")], 60)
        self.assertEqual(
            [(r.metric, r.window_start, r.count) for r in rows],
            [("a", at(0), 1), ("a", at(1), 0), ("b", at(0), 0), ("b", at(1), 1)],
        )

    def test_input_order_does_not_matter(self) -> None:
        records = [rec(v, at(0, i)) for i, v in enumerate((0.0, -0.0, 1e16, 0.1, 1.0))]
        forward = tumbling_rollup(records, 60)
        backward = tumbling_rollup(reversed(records), 60)
        self.assertEqual(repr(forward), repr(backward))

    def test_metric_points_and_generators(self) -> None:
        points = (MetricPoint("m", at(0), v) for v in (5, 5))
        row = tumbling_rollup(points, 60)[0]
        self.assertEqual((row.count, row.p50, row.p95), (2, 5.0, 5.0))

    def test_empty_input(self) -> None:
        self.assertEqual(tumbling_rollup([], 60), ())

    def test_extreme_values_interpolate_without_overflow(self) -> None:
        row = tumbling_rollup([rec(-1e308), rec(1e308)], 60)[0]
        self.assertEqual(row.p50, 0.0)
        self.assertTrue(math.isfinite(row.p95))

    def test_results_are_frozen(self) -> None:
        row = tumbling_rollup([rec(1)], 60)[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            row.count = 0  # type: ignore[misc]


class TestFixed(unittest.TestCase):
    def test_anchored_clipped_and_filtered(self) -> None:
        records = [
            rec(100, at(0, 29)),
            rec(1, at(0, 30)),
            rec(2, at(2, 30)),
            rec(200, at(3)),
        ]
        rows = fixed_rollup(records, 60, start=at(0, 30), end=at(3))
        self.assertEqual(
            [(r.window_start, r.window_end, r.total) for r in rows],
            [
                (at(0, 30), at(1, 30), 1.0),
                (at(1, 30), at(2, 30), 0.0),
                (at(2, 30), at(3), 2.0),
            ],
        )

    def test_metric_outside_range_is_gap_filled(self) -> None:
        rows = fixed_rollup([rec(1, at(9))], 60, start=at(0), end=at(2))
        self.assertEqual([r.count for r in rows], [0, 0])

    def test_empty_input(self) -> None:
        self.assertEqual(fixed_rollup([], 60, start=at(0), end=at(1)), ())


class TestDispatch(unittest.TestCase):
    def test_selects_layout(self) -> None:
        records = [rec(1, at(0, 30))]
        self.assertEqual(window_rollup(records, 60), tumbling_rollup(records, 60))
        self.assertEqual(
            window_rollup(records, 60, start=at(0, 15), end=at(2)),
            fixed_rollup(records, 60, start=at(0, 15), end=at(2)),
        )

    def test_single_bound_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], 60, start=at(0))
        with self.assertRaises(ValueError):
            window_rollup([], 60, end=at(0))


class TestInvalidInput(unittest.TestCase):
    def test_window_seconds(self) -> None:
        for bad in (1.5, True, "60", None):
            with self.assertRaises(TypeError):
                tumbling_rollup([], bad)  # type: ignore[arg-type]
        for bad in (0, -60):
            with self.assertRaises(ValueError):
                tumbling_rollup([], bad)

    def test_records_container(self) -> None:
        for bad in (None, 1, "abc", b"abc", rec(1)):
            with self.assertRaises(TypeError):
                tumbling_rollup(bad, 60)  # type: ignore[arg-type]

    def test_wrong_types(self) -> None:
        for bad in (
            None,
            rec("1"),
            rec(True),
            rec(None),
            rec(1, "2026-01-01T00:00:00Z"),
            rec(1, metric=5),
        ):
            with self.assertRaisesRegex(TypeError, "record 1"):
                tumbling_rollup([rec(1), bad], 60)  # type: ignore[list-item]

    def test_wrong_values(self) -> None:
        for bad in (
            {},
            {"metric": "m", "value": 1},
            rec(math.nan),
            rec(math.inf),
            rec(10**400),
            rec(1, datetime(2026, 1, 1)),
            rec(1, metric="  "),
        ):
            with self.assertRaisesRegex(ValueError, "record 0"):
                tumbling_rollup([bad], 60)

    def test_metric_point_validates_directly(self) -> None:
        with self.assertRaises(ValueError):
            MetricPoint("", at(0), 1)

    def test_bounds(self) -> None:
        with self.assertRaises(TypeError):
            fixed_rollup([], 60, start="x", end=at(1))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            fixed_rollup([], 60, start=datetime(2026, 1, 1), end=at(1))
        for end in (at(1), at(0)):
            with self.assertRaises(ValueError):
                fixed_rollup([], 60, start=at(1), end=end)

    def test_sum_overflow(self) -> None:
        with self.assertRaises(ValueError):
            tumbling_rollup([rec(1e308), rec(1e308)], 60)

    def test_boundary_outside_datetime_range(self) -> None:
        last = datetime.max.replace(tzinfo=timezone.utc)
        with self.assertRaises(ValueError):
            tumbling_rollup([rec(1, last)], 60)


if __name__ == "__main__":
    unittest.main()
