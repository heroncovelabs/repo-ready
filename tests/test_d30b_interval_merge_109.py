import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_109 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
EST = timezone(timedelta(hours=-5))


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


class TestInterval(unittest.TestCase):
    def test_basic_fields_and_duration(self) -> None:
        item = iv(1, 3)
        self.assertEqual(item.start, ts(1))
        self.assertEqual(item.end, ts(3))
        self.assertEqual(item.duration, timedelta(hours=2))

    def test_zero_offset_tzinfo_is_stored_as_utc(self) -> None:
        zero = timezone(timedelta(0), "Z")
        item = Interval(datetime(2024, 1, 1, 1, tzinfo=zero), ts(2))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item, iv(1, 2))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(1), ts(1))
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, 1), ts(2))
        with self.assertRaises(ValueError):
            Interval(ts(1), datetime(2024, 1, 1, 2))

    def test_rejects_non_utc_offset(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, 1, tzinfo=EST), ts(7))

    def test_rejects_wrong_types(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, [ts(1)]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, ts(2))
                with self.assertRaises(TypeError):
                    Interval(ts(1), bad)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = ts(0)  # type: ignore[misc]


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 4), iv(2, 3)]), (iv(1, 4),))
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 5)]), (iv(1, 5),))

    def test_touching_merges(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_disjoint_kept_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)]),
            (iv(1, 2), iv(3, 4), iv(5, 6)),
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        a = [iv(1, 3), iv(2, 6), iv(8, 9)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))

    def test_accepts_tuple_input(self) -> None:
        self.assertEqual(merge_intervals((iv(1, 2), iv(2, 3))), (iv(1, 3),))

    def test_rejects_non_sequence_input(self) -> None:
        for bad in (None, iv(1, 2), "abc", 3, {iv(1, 2)}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)

    def test_rejects_non_interval_items(self) -> None:
        for bad in ([(ts(1), ts(2))], [None], [[ts(1), ts(2)]], [iv(1, 2), 5]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)


class TestIntersect(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 4)], [iv(3, 6)]), (iv(3, 4),))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_multiple_pieces(self) -> None:
        left = [iv(1, 5), iv(7, 9)]
        right = [iv(2, 3), iv(4, 8)]
        self.assertEqual(
            intersect_intervals(left, right),
            (iv(2, 3), iv(4, 5), iv(7, 8)),
        )

    def test_unsorted_and_overlapping_inputs(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(5, 7), iv(1, 3), iv(2, 6)], [iv(0, 10)]),
            (iv(1, 7),),
        )

    def test_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [("a", "b")])


class TestSubtract(unittest.TestCase):
    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())

    def test_empty_remove(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], []), (iv(1, 3),))

    def test_remove_middle_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(2, 3)]), (iv(1, 2), iv(3, 5)))

    def test_remove_covers_entirely(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 5)]), ())

    def test_remove_touching_leaves_base_intact(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(2, 3)]), (iv(1, 2),))
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 2)]), (iv(2, 3),))

    def test_remove_prefix_and_suffix(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(0, 2)]), (iv(2, 5),))
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(4, 9)]), (iv(1, 4),))

    def test_multiple_base_and_remove(self) -> None:
        base = [iv(1, 4), iv(6, 10)]
        remove = [iv(2, 3), iv(5, 7), iv(9, 12)]
        self.assertEqual(
            subtract_intervals(base, remove),
            (iv(1, 2), iv(3, 4), iv(7, 9)),
        )

    def test_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], [None])
        with self.assertRaises(TypeError):
            subtract_intervals(5, [iv(1, 2)])


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_no_window(self) -> None:
        self.assertEqual(find_gaps([]), ())

    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(4, 5), iv(5, 6), iv(8, 9)]),
            (iv(2, 4), iv(6, 8)),
        )

    def test_no_gaps_when_contiguous(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2), iv(2, 3)]), ())

    def test_window_reports_leading_trailing_and_inner(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3), iv(5, 6)], iv(0, 8)),
            (iv(0, 2), iv(3, 5), iv(6, 8)),
        )

    def test_window_with_no_intervals_is_one_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 4)), (iv(0, 4),))

    def test_window_fully_covered(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 5)), ())

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], (ts(0), ts(3)))
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], "window")


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(
            total_duration([iv(1, 3), iv(2, 5), iv(7, 8)]),
            timedelta(hours=5),
        )

    def test_touching_counted_fully(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(2, 3)]), timedelta(hours=2))

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(1, 2), None])


if __name__ == "__main__":
    unittest.main()
