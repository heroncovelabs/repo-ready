import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone, tzinfo

from repo_ready.d29a_interval_merge_049 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2024, 1, 1, tzinfo=UTC)


def at(hour: int, minute: int = 0) -> datetime:
    return BASE + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


def pairs(intervals) -> list[tuple[int, int]]:
    """Express intervals as minute offsets from BASE for compact assertions."""
    out = []
    for item in intervals:
        out.append(
            (
                int((item.start - BASE).total_seconds() // 60),
                int((item.end - BASE).total_seconds() // 60),
            )
        )
    return out


class TestInterval(unittest.TestCase):
    def test_normalises_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 3, tzinfo=plus_two), datetime(2024, 1, 1, 5, tzinfo=UTC))
        self.assertEqual(item.start, datetime(2024, 1, 1, 1, tzinfo=UTC))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, timedelta(hours=4))

    def test_equal_instants_compare_equal_after_normalising(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        a = Interval(datetime(2024, 1, 1, 3, tzinfo=plus_two), datetime(2024, 1, 1, 4, tzinfo=plus_two))
        self.assertEqual(a, Interval(at(1), at(2)))

    def test_is_immutable(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(0, 1).start = at(5)  # type: ignore[misc]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, object()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_tzinfo_without_offset(self) -> None:
        class NoOffset(tzinfo):
            def utcoffset(self, dt):  # type: ignore[override]
                return None

            def dst(self, dt):  # type: ignore[override]
                return None

        odd = NoOffset()
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, tzinfo=odd), at(1))

    def test_rejects_offset_overflowing_utc_conversion(self) -> None:
        ahead = timezone(timedelta(hours=1))
        with self.assertRaises(ValueError):
            Interval(datetime(1, 1, 1, tzinfo=ahead), datetime(1, 1, 2, tzinfo=UTC))

    def test_duration_property(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(iter(())), ())

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_disjoint_sorted_output(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(5, 6), iv(1, 2)])), [(60, 120), (300, 360)])

    def test_overlapping_merged(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 3), iv(2, 5)])), [(0, 300)])

    def test_adjacent_half_open_intervals_merge(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 1), iv(1, 2)])), [(0, 120)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 10), iv(2, 3)])), [(0, 600)])

    def test_order_independent(self) -> None:
        items = [iv(4, 6), iv(0, 2), iv(1, 3), iv(8, 9)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_accepts_generator(self) -> None:
        self.assertEqual(pairs(merge_intervals(x for x in [iv(0, 1), iv(1, 2)])), [(0, 120)])

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string_and_bytes(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("ab")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(b"ab")  # type: ignore[arg-type]

    def test_rejects_single_interval_not_wrapped(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(42)  # type: ignore[arg-type]

    def test_rejects_malformed_record(self) -> None:
        for bad in ((at(0), at(1)), [at(0), at(1)], None, ["x"], [[1, 2]]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(0, 1), bad])  # type: ignore[list-item]

    def test_unhashable_record_rejected_cleanly(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[iv(0, 1)]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_overlap(self) -> None:
        self.assertEqual(pairs(intersect_intervals([iv(0, 4)], [iv(2, 6)])), [(120, 240)])

    def test_touching_boundaries_yield_nothing(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 2), iv(4, 8)]
        b = [iv(1, 5), iv(7, 9)]
        self.assertEqual(pairs(intersect_intervals(a, b)), [(60, 120), (240, 300), (420, 480)])

    def test_symmetric(self) -> None:
        a = [iv(0, 2), iv(4, 8)]
        b = [iv(1, 5), iv(7, 9)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_subtrahend_returns_merged_minuend(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 1), iv(1, 2)], []), (iv(0, 2),))

    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 3)]), ())

    def test_middle_cut_splits(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 10)], [iv(3, 4)])), [(0, 180), (240, 600)])

    def test_disjoint_leaves_unchanged(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 1)], [iv(2, 3)]), (iv(0, 1),))

    def test_touching_leaves_unchanged(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 1)], [iv(1, 2)]), (iv(0, 1),))

    def test_multiple_cuts(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 5), iv(9, 12)])
        self.assertEqual(pairs(result), [(0, 60), (120, 240), (300, 540)])

    def test_cut_extends_past_both_ends(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(0, 10)]), ())

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps(iv(0, 5), []), (iv(0, 5),))

    def test_full_coverage_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps(iv(1, 2), [iv(0, 3)]), ())

    def test_exact_gaps_between_intervals(self) -> None:
        gaps = find_gaps(iv(0, 10), [iv(1, 2), iv(4, 5), iv(7, 8)])
        self.assertEqual(pairs(gaps), [(0, 60), (120, 240), (300, 420), (480, 600)])

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(pairs(find_gaps(iv(2, 4), [iv(0, 1), iv(5, 6)])), [(120, 240)])

    def test_gaps_are_half_open_and_adjacent_coverage_closes_gap(self) -> None:
        self.assertEqual(find_gaps(iv(0, 2), [iv(0, 1), iv(1, 2)]), ())

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps((at(0), at(1)), [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps(None, [])  # type: ignore[arg-type]

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(iv(0, 1), [{"start": 0}])  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 4)]), timedelta(hours=2))

    def test_exact_microseconds(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(microseconds=1), BASE + timedelta(microseconds=3))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([timedelta(hours=1)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]


class TestIdentities(unittest.TestCase):
    def test_partition_of_window(self) -> None:
        window = iv(0, 24)
        items = [iv(1, 3), iv(2, 5), iv(10, 12)]
        covered = intersect_intervals(items, [window])
        gaps = find_gaps(window, items)
        self.assertEqual(
            total_duration(covered) + total_duration(gaps), window.duration
        )
        self.assertEqual(intersect_intervals(covered, gaps), ())

    def test_subtract_then_merge_restores_union(self) -> None:
        a = [iv(0, 6)]
        b = [iv(2, 3)]
        rest = subtract_intervals(a, b)
        self.assertEqual(merge_intervals(list(rest) + list(intersect_intervals(a, b))), (iv(0, 6),))


if __name__ == "__main__":
    unittest.main()
