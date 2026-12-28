import unittest
from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_179 import (
    Interval,
    IntervalError,
    MergeResult,
    coerce_interval,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(ts(start), ts(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_iso_parsing(self) -> None:
        interval = Interval("2026-01-01T01:00:00Z", "2026-01-01T03:30:00+00:00")
        self.assertEqual(interval, Interval(ts(1), ts(3, 30)))
        self.assertEqual(interval.duration, timedelta(hours=2, minutes=30))
        self.assertIs(interval.start.tzinfo, timezone.utc)

    def test_minimal_interval_allowed(self) -> None:
        start = ts(0)
        interval = Interval(start, start + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_empty_or_reversed_raises(self) -> None:
        for start, end in ((ts(1), ts(1)), (ts(2), ts(1))):
            with self.subTest(start=start, end=end), self.assertRaises(IntervalError):
                Interval(start, end)

    def test_invalid_timestamps_raise(self) -> None:
        for bad in (
            datetime(2026, 1, 1),
            datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=2))),
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:00+05:00",
            "not-a-time",
            "",
            date(2026, 1, 1),
            1767225600,
            None,
        ):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                Interval(bad, ts(5))  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(1))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(0, 1).start = ts(2)  # type: ignore[misc]


class TestCoerceInterval(unittest.TestCase):
    def test_accepts_instance_pair_and_mapping(self) -> None:
        expected = iv(1, 2)
        self.assertIs(coerce_interval(expected), expected)
        self.assertEqual(coerce_interval((ts(1), ts(2))), expected)
        self.assertEqual(coerce_interval([ts(1), ts(2)]), expected)
        self.assertEqual(
            coerce_interval({"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T02:00:00Z"}),
            expected,
        )

    def test_malformed_records_raise(self) -> None:
        for bad in (
            {"start": ts(1)},
            {},
            (ts(1),),
            (ts(1), ts(2), ts(3)),
            "2026-01-01T01:00:00Z",
            None,
            42,
        ):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                coerce_interval(bad)


class TestMergeIntervals(unittest.TestCase):
    def test_merges_overlapping_and_touching_with_gaps(self) -> None:
        result = merge_intervals([iv(5, 6), iv(0, 2), iv(1, 3), iv(3, 4), (ts(8), ts(9))])
        self.assertEqual(
            result,
            MergeResult(
                intervals=(iv(0, 4), iv(5, 6), iv(8, 9)),
                gaps=(iv(4, 5), iv(6, 8)),
                covered=timedelta(hours=6),
                gap_total=timedelta(hours=3),
            ),
        )

    def test_contained_and_duplicate_intervals(self) -> None:
        result = merge_intervals([iv(0, 10), iv(2, 3), iv(0, 10)])
        self.assertEqual(result.intervals, (iv(0, 10),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.covered, timedelta(hours=10))

    def test_microsecond_gap_reported_exactly(self) -> None:
        end = ts(1)
        later = end + timedelta(microseconds=1)
        result = merge_intervals([Interval(ts(0), end), Interval(later, ts(2))])
        self.assertEqual(result.gaps, (Interval(end, later),))
        self.assertEqual(result.gap_total, timedelta(microseconds=1))

    def test_empty_input_and_generator(self) -> None:
        self.assertEqual(merge_intervals([]), MergeResult((), (), timedelta(0), timedelta(0)))
        result = merge_intervals(iv(h, h + 1) for h in (4, 0, 2))
        self.assertEqual(result.intervals, (iv(0, 1), iv(2, 3), iv(4, 5)))

    def test_order_independent(self) -> None:
        records = [iv(3, 5), iv(0, 1), iv(4, 7), iv(1, 2), iv(9, 10)]
        self.assertEqual(merge_intervals(records), merge_intervals(list(reversed(records))))

    def test_invalid_inputs_raise(self) -> None:
        for bad in ("abc", {"start": ts(0), "end": ts(1)}, None, 5, [iv(0, 1), "bad"]):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                merge_intervals(bad)  # type: ignore[arg-type]

    def test_total_duration(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(1, 3), iv(5, 6)]), timedelta(hours=4))
        self.assertEqual(total_duration([]), timedelta(0))


class TestIntersectIntervals(unittest.TestCase):
    def test_intersects_sets(self) -> None:
        left = [iv(0, 4), iv(6, 10)]
        right = [iv(2, 7), iv(8, 9), iv(11, 12)]
        self.assertEqual(intersect_intervals(left, right), (iv(2, 4), iv(6, 7), iv(8, 9)))

    def test_is_symmetric(self) -> None:
        left = [iv(0, 4), iv(6, 10)]
        right = [iv(3, 8)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())

    def test_unmerged_input_is_normalised(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2), iv(1, 4)], [iv(1, 3)]), (iv(1, 3),))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(IntervalError):
            intersect_intervals([iv(0, 1)], [(ts(2), ts(1))])


class TestSubtractIntervals(unittest.TestCase):
    def test_punches_holes(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(2, 3), iv(5, 7)])
        self.assertEqual(result, (iv(0, 2), iv(3, 5), iv(7, 10)))

    def test_trims_edges_and_spans_multiple_bases(self) -> None:
        result = subtract_intervals([iv(0, 4), iv(6, 10)], [iv(3, 7), iv(9, 12)])
        self.assertEqual(result, (iv(0, 3), iv(7, 9)))

    def test_touching_cut_leaves_base_intact(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 1), iv(2, 3)]), (iv(1, 2),))

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2), iv(3, 4)], [iv(0, 5)]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())
        self.assertEqual(subtract_intervals([iv(1, 2), iv(0, 1)], []), (iv(0, 2),))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(IntervalError):
            subtract_intervals([iv(0, 1)], [{"start": "2026-01-01T00:00:00"}])


if __name__ == "__main__":
    unittest.main()
