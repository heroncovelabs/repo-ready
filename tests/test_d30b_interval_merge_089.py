import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_089 import (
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


class TestInterval(unittest.TestCase):
    def test_normalizes_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 2, tzinfo=plus_two), at(1))
        self.assertEqual(item.start, at(0))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(0, 1).start = at(5)  # type: ignore[misc]

    def test_rejects_non_datetime(self) -> None:
        for bad in ("2024-01-01", 0, None, BASE.date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_rejects_naive_datetime(self) -> None:
        naive = datetime(2024, 1, 1)
        with self.assertRaises(ValueError):
            Interval(naive, at(1))
        with self.assertRaises(ValueError):
            Interval(at(0), naive)

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_ordering_is_by_start_then_end(self) -> None:
        self.assertLess(iv(0, 1), iv(0, 2))
        self.assertLess(iv(0, 5), iv(1, 2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_disjoint_sorted_output(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 6), iv(1, 2)]), [iv(1, 2), iv(5, 6)])

    def test_overlapping_merged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 4), iv(3, 6)]), [iv(1, 6)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(3, 4)]), [iv(1, 10)])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), [iv(1, 3)])

    def test_one_minute_gap_does_not_merge(self) -> None:
        gap = [Interval(at(1), at(2)), Interval(at(2, 1), at(3))]
        self.assertEqual(merge_intervals(gap), gap)

    def test_chain_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(4, 5), iv(1, 2), iv(3, 4)]),
                         [iv(0, 2), iv(3, 5)])

    def test_deterministic_regardless_of_order(self) -> None:
        items = [iv(5, 7), iv(0, 2), iv(1, 3), iv(6, 9)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(i, i + 1) for i in range(2)), [iv(0, 2)])

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals("ab")  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        for bad in ([0, 1], ([at(0), at(1)],), (None,), ((at(0), at(1)),)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(0, 1), bad])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), [])
        self.assertEqual(intersect_intervals([iv(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 5)], [iv(3, 8)]), [iv(3, 5)])

    def test_touching_yields_nothing(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), [])

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 10)]
        self.assertEqual(intersect_intervals(left, right), [iv(2, 3), iv(5, 6), iv(8, 9)])

    def test_symmetric(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), [])

    def test_empty_removed(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], []), [iv(0, 2)])

    def test_middle_cut_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), [iv(0, 3), iv(5, 10)])

    def test_cut_covering_base_removes_it(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), [])

    def test_touching_cut_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(4, 6), iv(0, 2)]), [iv(2, 4)])

    def test_edge_cut_trims(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(0, 1)]), [iv(1, 4)])
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(3, 4)]), [iv(0, 3)])

    def test_multiple_cuts(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 5), iv(9, 12)]),
            [iv(0, 1), iv(2, 4), iv(5, 9)],
        )

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_empty_without_window(self) -> None:
        self.assertEqual(find_gaps([]), [])

    def test_single_interval_has_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)]), [])

    def test_gaps_between_pieces(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(3, 4), iv(6, 7)]), [iv(1, 3), iv(4, 6)])

    def test_touching_pieces_have_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(1, 2)]), [])

    def test_window_empty_coverage_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), [iv(0, 5)])

    def test_window_clips_coverage(self) -> None:
        self.assertEqual(find_gaps([iv(-2, 1), iv(4, 9)], iv(0, 6)), [iv(1, 4)])

    def test_window_fully_covered(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 5)), [])

    def test_window_must_be_interval(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], (at(0), at(1)))  # type: ignore[arg-type]

    def test_window_none_means_not_given(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(2, 3)], None), [iv(1, 2)])

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1), "x"])  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(5, 7)]), timedelta(hours=3))

    def test_microsecond_precision(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([[at(0), at(1)]])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
