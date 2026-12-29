import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_189 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2024, 1, 1, tzinfo=UTC)


def at(hours: float) -> datetime:
    return BASE + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(at(a), at(b))


def spans(intervals):
    return [(i.start, i.end) for i in intervals]


class TestInterval(unittest.TestCase):
    def test_basic_fields_and_duration(self) -> None:
        i = iv(1, 3)
        self.assertEqual(i.duration, timedelta(hours=2))
        self.assertFalse(i.is_empty)

    def test_empty_interval_allowed(self) -> None:
        i = iv(2, 2)
        self.assertTrue(i.is_empty)
        self.assertEqual(i.duration, timedelta(0))

    def test_normalises_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        i = Interval(datetime(2024, 1, 1, 12, tzinfo=plus_two), at(11))
        self.assertEqual(i.start, at(10))
        self.assertEqual(i.start.utcoffset(), timedelta(0))
        self.assertEqual(i.end, at(11))

    def test_is_frozen(self) -> None:
        i = iv(0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            i.start = at(5)  # type: ignore[misc]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, BASE.date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_out_of_range_after_utc_conversion_is_value_error(self) -> None:
        far_east = timezone(timedelta(hours=5))
        with self.assertRaises(ValueError):
            Interval(datetime.min.replace(tzinfo=far_east), at(1))

    def test_rejects_reversed_bounds(self) -> None:
        with self.assertRaises(ValueError):
            iv(3, 1)


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(0, 2), iv(1, 3)])), [(at(0), at(3))])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(0, 1), iv(1, 2)])), [(at(0), at(2))])

    def test_gap_keeps_separate(self) -> None:
        self.assertEqual(
            spans(merge_intervals([iv(0, 1), iv(2, 3)])),
            [(at(0), at(1)), (at(2), at(3))],
        )

    def test_contained_interval(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(0, 10), iv(2, 3)])), [(at(0), at(10))])

    def test_empty_intervals_dropped(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 5), iv(1, 2)]), (iv(1, 2),))
        self.assertEqual(merge_intervals([iv(5, 5)]), ())

    def test_order_independent(self) -> None:
        a = [iv(4, 5), iv(0, 2), iv(1, 3)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(i for i in [iv(0, 1)]), (iv(0, 1),))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(merge_intervals([iv(0, 1)]), tuple)

    def test_rejects_wrong_item_type(self) -> None:
        for bad in ([(at(0), at(1))], [[1, 2]], ["x"], [None]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)

    def test_rejects_non_iterable(self) -> None:
        for bad in (None, 5, "abc", b"ab", iv(0, 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())

    def test_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 3)], [iv(2, 5)]), (iv(2, 3),))

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 2), iv(4, 8)]
        b = [iv(1, 5), iv(7, 9)]
        self.assertEqual(
            intersect_intervals(a, b),
            (iv(1, 2), iv(4, 5), iv(7, 8)),
        )

    def test_symmetric(self) -> None:
        a = [iv(0, 2), iv(4, 8)]
        b = [iv(1, 5), iv(7, 9)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_empty_interval_contributes_nothing(self) -> None:
        self.assertEqual(intersect_intervals([iv(2, 2)], [iv(0, 5)]), ())

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [1])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())

    def test_empty_removed(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], []), (iv(0, 2),))

    def test_remove_middle_splits(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 4)]),
            (iv(0, 3), iv(4, 10)),
        )

    def test_remove_covering_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 5)]), ())

    def test_remove_touching_leaves_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 3)]), (iv(0, 2),))
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2)]), (iv(2, 4),))

    def test_multiple_removals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(1, 2), iv(3, 4), iv(9, 12)]),
            (iv(0, 1), iv(2, 3), iv(4, 9)),
        )

    def test_overlapping_removals_and_bases(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 4), iv(3, 8)], [iv(2, 5)]),
            (iv(0, 2), iv(5, 8)),
        )

    def test_removal_outside_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 1)], [iv(5, 6)]), (iv(0, 1),))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_intervals([None], [iv(0, 1)])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_no_window(self) -> None:
        self.assertEqual(find_gaps([]), ())

    def test_no_intervals_with_window_is_all_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_gaps_between_spans(self) -> None:
        self.assertEqual(
            find_gaps([iv(0, 1), iv(2, 3), iv(5, 6)]),
            (iv(1, 2), iv(3, 5)),
        )

    def test_touching_leaves_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(1, 2)]), ())

    def test_window_clips_gaps(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3)], iv(0, 10)),
            (iv(0, 2), iv(3, 10)),
        )

    def test_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 4)), ())

    def test_empty_window(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)], iv(5, 5)), ())

    def test_empty_intervals_do_not_create_span(self) -> None:
        self.assertEqual(find_gaps([iv(3, 3)]), ())

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(2, 4)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_empty_intervals_zero(self) -> None:
        self.assertEqual(total_duration([iv(1, 1)]), timedelta(0))

    def test_sub_second_precision_exact(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(microseconds=1), BASE + timedelta(microseconds=3))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([1.5])  # type: ignore[list-item]


class TestPartitionIdentity(unittest.TestCase):
    def test_base_equals_intersection_plus_difference(self) -> None:
        base = [iv(0, 6), iv(8, 9)]
        other = [iv(2, 4), iv(5, 8.5)]
        inter = intersect_intervals(base, other)
        diff = subtract_intervals(base, other)
        self.assertEqual(
            total_duration(base),
            total_duration(inter) + total_duration(diff),
        )


if __name__ == "__main__":
    unittest.main()
