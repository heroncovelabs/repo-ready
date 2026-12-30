import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_139 import (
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


def pairs(items: list[Interval]) -> list[tuple[int, int]]:
    return [((i.start - BASE).total_seconds() // 60, (i.end - BASE).total_seconds() // 60) for i in items]


class TestInterval(unittest.TestCase):
    def test_normalises_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 2, tzinfo=plus_two), datetime(2024, 1, 1, 3, tzinfo=UTC))
        self.assertEqual(item.start, at(0))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, timedelta(hours=3))

    def test_accepts_iso_strings_with_offset(self) -> None:
        item = Interval("2024-01-01T00:00:00+00:00", "2024-01-01T01:30:00+01:00")
        self.assertEqual(item.start, at(0))
        self.assertEqual(item.end, at(0, 30))

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(FrozenInstanceError):
            item.start = at(2)  # type: ignore[misc]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1, 1))

    def test_rejects_wrong_types(self) -> None:
        for bad in (None, 0, 1.5, b"2024-01-01T00:00:00+00:00", ["2024-01-01"], datetime(2024, 1, 1).date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_rejects_malformed_string(self) -> None:
        with self.assertRaises(ValueError):
            Interval("not a time", at(1))
        with self.assertRaises(ValueError):
            Interval("2024-01-01T00:00:00+00:00\n", at(1))

    def test_rejects_utc_overflow(self) -> None:
        far_east = timezone(timedelta(hours=1))
        with self.assertRaises(ValueError):
            Interval(datetime.min.replace(tzinfo=far_east), at(1))


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(iter(())), [])

    def test_single_interval(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 2)])), [(60, 120)])

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 3), iv(1, 2), iv(2, 5)])), [(0, 300)])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 1), iv(1, 2)])), [(0, 120)])

    def test_gap_keeps_intervals_separate(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 1), iv(2, 3)])), [(0, 60), (120, 180)])

    def test_order_independent_and_sorted(self) -> None:
        items = [iv(5, 6), iv(0, 1), iv(3, 4), iv(0, 2)]
        forward = merge_intervals(items)
        backward = merge_intervals(list(reversed(items)))
        self.assertEqual(forward, backward)
        self.assertEqual(pairs(forward), [(0, 120), (180, 240), (300, 360)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 1), iv(0, 1), iv(0, 1)])), [(0, 60)])

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), (at(1), at(2))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([None])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        for bad in (None, 5, iv(0, 1), "abc", b"abc"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_empty_operands(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), [])
        self.assertEqual(intersect_intervals([iv(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(pairs(intersect_intervals([iv(0, 2)], [iv(1, 3)])), [(60, 120)])

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), [])

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 4), iv(6, 9)]
        b = [iv(2, 7), iv(8, 10)]
        self.assertEqual(pairs(intersect_intervals(a, b)), [(120, 240), (360, 420), (480, 540)])

    def test_is_symmetric(self) -> None:
        a = [iv(0, 4), iv(6, 9)]
        b = [iv(2, 7), iv(8, 10)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_empty_operands(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), [])
        self.assertEqual(pairs(subtract_intervals([iv(0, 1)], [])), [(0, 60)])

    def test_no_overlap_returns_first(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 1)], [iv(2, 3)])), [(0, 60)])

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 3)]), [])

    def test_splits_interval(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 10)], [iv(3, 4), iv(6, 7)])), [(0, 180), (240, 360), (420, 600)])

    def test_boundary_touching_leaves_untouched(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 2)], [iv(2, 3)])), [(0, 120)])
        self.assertEqual(pairs(subtract_intervals([iv(0, 2)], [iv(-1, 0)])), [(0, 120)])

    def test_trims_edges(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 5)], [iv(-1, 2), iv(4, 9)])), [(120, 240)])

    def test_is_not_symmetric(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(1, 3)]), [iv(0, 1)])
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(0, 2)]), [iv(2, 3)])

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]


class TestGapsAndDuration(unittest.TestCase):
    def test_gaps_within_window(self) -> None:
        gaps = find_gaps([iv(1, 2), iv(4, 5)], iv(0, 6))
        self.assertEqual(pairs(gaps), [(0, 60), (120, 240), (300, 360)])

    def test_gaps_with_no_coverage_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 2)), [iv(0, 2)])

    def test_gaps_fully_covered_is_empty(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)], iv(1, 2)), [])

    def test_gaps_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], (at(0), at(1)))  # type: ignore[arg-type]

    def test_total_duration_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(1, 3), iv(5, 6)]), timedelta(hours=4))

    def test_total_duration_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([1, 2])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
