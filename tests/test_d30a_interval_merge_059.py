import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_059 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def at(hour: int, minute: int = 0) -> datetime:
    return BASE + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


def pairs(intervals) -> list[tuple[int, int]]:
    out = []
    for item in intervals:
        out.append(
            (int((item.start - BASE).total_seconds() // 60),
             int((item.end - BASE).total_seconds() // 60))
        )
    return out


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_non_utc_aware_is_normalised(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 2, tzinfo=plus_two), at(1))
        self.assertEqual(item.start, at(0))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(0, 1).start = at(5)  # type: ignore[misc]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01", at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(0), 5)  # type: ignore[arg-type]

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_out_of_range_timestamp(self) -> None:
        tz = timezone(timedelta(hours=-14))
        high = datetime.max.replace(tzinfo=tz)
        with self.assertRaises(ValueError):
            Interval(high, datetime.max.replace(tzinfo=UTC))

    def test_ordering_is_by_start_then_end(self) -> None:
        self.assertLess(iv(0, 5), iv(1, 2))
        self.assertLess(iv(0, 1), iv(0, 2))


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 2)])), [(60, 120)])

    def test_overlapping_merge(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 3), iv(2, 5)])), [(0, 300)])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 1), iv(1, 2)])), [(0, 120)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 10), iv(2, 3)])), [(0, 600)])

    def test_disjoint_stay_separate_and_sorted(self) -> None:
        result = merge_intervals([iv(5, 6), iv(0, 1), iv(2, 3)])
        self.assertEqual(pairs(result), [(0, 60), (120, 180), (300, 360)])

    def test_order_independent(self) -> None:
        items = [iv(0, 2), iv(1, 4), iv(6, 7), iv(7, 8)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 1), iv(0, 1)])), [(0, 60)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(
            pairs(merge_intervals(i for i in [iv(0, 1), iv(1, 2)])), [(0, 120)]
        )

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("")
        with self.assertRaises(TypeError):
            merge_intervals(b"")

    def test_rejects_mapping_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals({})

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), ("2026-01-01", "2026-01-02")])  # type: ignore[list-item]

    def test_rejects_list_record_without_crashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]


class TestIntersect(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(pairs(intersect_intervals([iv(0, 3)], [iv(2, 5)])), [(120, 180)])

    def test_touching_yields_nothing(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 4), iv(6, 10)]
        right = [iv(2, 7), iv(9, 12)]
        self.assertEqual(
            pairs(intersect_intervals(left, right)),
            [(120, 240), (360, 420), (540, 600)],
        )

    def test_symmetric(self) -> None:
        left = [iv(0, 4), iv(6, 10)]
        right = [iv(2, 7)]
        self.assertEqual(
            intersect_intervals(left, right), intersect_intervals(right, left)
        )

    def test_rejects_bad_record_on_either_side(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(["x"], [iv(0, 1)])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_empty_subtrahend_returns_merged_minuend(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 2), iv(1, 3)], [])), [(0, 180)])

    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())

    def test_fully_covered_removed(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 3)]), ())

    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(
            pairs(subtract_intervals([iv(0, 10)], [iv(3, 4)])),
            [(0, 180), (240, 600)],
        )

    def test_trim_left_and_right(self) -> None:
        self.assertEqual(
            pairs(subtract_intervals([iv(0, 5)], [iv(-1, 1), iv(4, 9)])),
            [(60, 240)],
        )

    def test_touching_subtrahend_removes_nothing(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 2)], [iv(2, 3)])), [(0, 120)])

    def test_multiple_holes(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 5), iv(8, 9)])
        self.assertEqual(
            pairs(result), [(0, 60), (120, 240), (300, 480), (540, 600)]
        )

    def test_not_symmetric(self) -> None:
        a = [iv(0, 4)]
        b = [iv(2, 6)]
        self.assertEqual(pairs(subtract_intervals(a, b)), [(0, 120)])
        self.assertEqual(pairs(subtract_intervals(b, a)), [(240, 360)])

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [1])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals(None, [])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_gaps_inside_window(self) -> None:
        gaps = find_gaps([iv(1, 2), iv(4, 5)], iv(0, 6))
        self.assertEqual(pairs(gaps), [(0, 60), (120, 240), (300, 360)])

    def test_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(pairs(find_gaps([], iv(0, 2))), [(0, 120)])

    def test_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)], iv(1, 3)), ())

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(pairs(find_gaps([iv(10, 11)], iv(0, 2))), [(0, 120)])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([], None)  # type: ignore[arg-type]

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1), "x"], iv(0, 2))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_exact_microseconds(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(seconds=1), BASE + timedelta(seconds=1, microseconds=2))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(0, 1), 3])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            total_duration(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
