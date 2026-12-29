import dataclasses
import unittest
from datetime import datetime, timedelta, timezone, tzinfo

from repo_ready.d29a_interval_merge_139 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def at(hour: int, minute: int = 0) -> datetime:
    return T0 + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


class _NoOffset(tzinfo):
    """A tzinfo whose utcoffset() is None, i.e. effectively naive."""

    def utcoffset(self, dt):  # type: ignore[override]
        return None

    def dst(self, dt):  # type: ignore[override]
        return None


class TestInterval(unittest.TestCase):
    def test_accepts_aware_datetimes_and_normalises_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), datetime(2026, 1, 1, 5, tzinfo=UTC))
        self.assertEqual(item.start, datetime(2026, 1, 1, 1, tzinfo=UTC))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, timedelta(hours=4))

    def test_accepts_iso_strings_with_offset_and_z(self) -> None:
        item = Interval("2026-01-01T00:00:00Z", "2026-01-01T03:00:00+01:00")
        self.assertEqual(item.start, T0)
        self.assertEqual(item.end, at(2))

    def test_iso_string_equal_instant_is_empty_and_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval("2026-01-01T00:00:00Z", "2026-01-01T02:00:00+02:00")

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_rejects_naive_datetime_with_no_offset_tzinfo(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, tzinfo=_NoOffset()), at(1))

    def test_rejects_naive_iso_string(self) -> None:
        with self.assertRaises(ValueError):
            Interval("2026-01-01T00:00:00", at(1))

    def test_rejects_unparsable_string(self) -> None:
        with self.assertRaises(ValueError):
            Interval("not-a-time", at(1))

    def test_rejects_date_object(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2026, 1, 1), at(1))

    def test_rejects_non_timestamp_types(self) -> None:
        for bad in (None, 0, 1.5, b"2026-01-01T00:00:00Z", [], object()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_rejects_timestamp_outside_utc_range(self) -> None:
        far_east = timezone(timedelta(hours=-23))
        edge = datetime.max.replace(tzinfo=far_east)
        with self.assertRaises(ValueError):
            Interval(edge, at(1))

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.start = at(5)  # type: ignore[misc]

    def test_orders_by_start_then_end(self) -> None:
        self.assertLess(iv(0, 5), iv(1, 2))
        self.assertLess(iv(0, 1), iv(0, 2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single_interval_is_returned(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_intervals_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5)]), (iv(0, 5),))

    def test_touching_intervals_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 2), iv(2, 4)]), (iv(0, 4),))

    def test_nested_interval_does_not_shrink_outer(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), (iv(0, 10),))

    def test_disjoint_intervals_stay_separate_and_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(0, 1), iv(2, 3)]),
            (iv(0, 1), iv(2, 3), iv(5, 6)),
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_order_of_input_does_not_matter(self) -> None:
        items = [iv(0, 2), iv(1, 4), iv(6, 7), iv(4, 5)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))
        self.assertEqual(merge_intervals(items), (iv(0, 5), iv(6, 7)))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(i, i + 1) for i in range(3)), (iv(0, 3),))

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string_and_mapping_collections(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("2026-01-01/2026-01-02")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals({"start": T0})  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(42)  # type: ignore[arg-type]

    def test_rejects_malformed_record_in_list(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), ("2026-01-01", "2026-01-02")])  # type: ignore[list-item]

    def test_rejects_list_inside_list_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap_is_returned(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 4)], [iv(2, 6)]), (iv(2, 4),))

    def test_touching_intervals_have_no_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), ())

    def test_empty_either_side_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_multiple_pieces(self) -> None:
        first = [iv(0, 3), iv(5, 9)]
        second = [iv(2, 6), iv(8, 10)]
        self.assertEqual(
            intersect_intervals(first, second),
            (iv(2, 3), iv(5, 6), iv(8, 9)),
        )

    def test_is_symmetric(self) -> None:
        first = [iv(0, 3), iv(5, 9)]
        second = [iv(2, 6), iv(8, 10)]
        self.assertEqual(intersect_intervals(first, second), intersect_intervals(second, first))

    def test_self_intersection_is_merged_union(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2), iv(1, 3)], [iv(0, 3)]), (iv(0, 3),))

    def test_rejects_none_and_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [None])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_no_subtrahend_returns_merged_minuend(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2), iv(1, 3)], []), (iv(0, 3),))

    def test_full_cover_leaves_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 5)]), ())

    def test_disjoint_subtrahend_changes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(5, 6)]), (iv(0, 2),))

    def test_touching_subtrahend_changes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))

    def test_middle_cut_splits_interval(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10)))

    def test_prefix_and_suffix_cuts(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 2)]), (iv(2, 10),))
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(8, 12)]), (iv(0, 8),))

    def test_many_cuts(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 5), iv(7, 8)])
        self.assertEqual(result, (iv(0, 1), iv(2, 4), iv(5, 7), iv(8, 10)))

    def test_empty_minuend_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())

    def test_rejects_bad_subtrahend(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [42])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_gaps_between_merged_intervals(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(3, 4), iv(6, 7)]), (iv(1, 3), iv(4, 6)))

    def test_overlapping_input_has_no_false_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(2, 5)]), ())

    def test_touching_input_has_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)]), ())

    def test_single_or_empty_has_no_gap_without_window(self) -> None:
        self.assertEqual(find_gaps([]), ())
        self.assertEqual(find_gaps([iv(0, 1)]), ())

    def test_window_reports_leading_trailing_and_inner_gaps(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8)),
            (iv(0, 2), iv(3, 5), iv(6, 8)),
        )

    def test_window_with_empty_collection_is_one_gap(self) -> None:
        self.assertEqual(find_gaps([], window=iv(0, 4)), (iv(0, 4),))

    def test_window_fully_covered_has_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(2, 4)), ())

    def test_intervals_outside_window_are_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], window=iv(0, 4)), (iv(0, 4),))

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], window=(at(0), at(1)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], window="2026-01-01/2026-01-02")  # type: ignore[arg-type]

    def test_rejects_none_collection(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(None)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint_intervals(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlap_is_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_is_not_double_counted(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 4)]), timedelta(hours=4))

    def test_sub_second_precision_is_exact(self) -> None:
        a = Interval(T0, T0 + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_bad_collection(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            total_duration([(0, 1)])  # type: ignore[list-item]


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_match(self) -> None:
        items = [iv(4, 6), iv(0, 2), iv(1, 3)]
        self.assertEqual(merge_intervals(items), merge_intervals(items))
        self.assertIsInstance(merge_intervals(items), tuple)


if __name__ == "__main__":
    unittest.main()
