import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_239 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def at(hours: float) -> datetime:
    return BASE + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(at(a), at(b))


def spans(items: list[Interval]) -> list[tuple[float, float]]:
    return [
        ((x.start - BASE).total_seconds() / 3600, (x.end - BASE).total_seconds() / 3600)
        for x in items
    ]


class TestInterval(unittest.TestCase):
    def test_bounds_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        a = Interval(datetime(2026, 1, 1, 2, tzinfo=plus_two), datetime(2026, 1, 1, 3, tzinfo=plus_two))
        self.assertEqual(a, iv(0, 1))
        self.assertEqual(a.start.utcoffset(), timedelta(0))

    def test_duration(self) -> None:
        self.assertEqual(iv(0, 1.5).duration, timedelta(minutes=90))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            iv(1, 1)

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            iv(2, 1)

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2026, 1, 1, 1))

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00+00:00", at(1))  # type: ignore[arg-type]

    def test_rejects_non_datetime_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), 3600)  # type: ignore[arg-type]

    def test_rejects_none_bound(self) -> None:
        with self.assertRaises(TypeError):
            Interval(None, at(1))  # type: ignore[arg-type]

    def test_rejects_date_instead_of_datetime(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2026, 1, 1), at(1))  # type: ignore[arg-type]

    def test_out_of_range_utc_conversion_is_value_error(self) -> None:
        far = datetime.min.replace(tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaises(ValueError):
            Interval(far, at(1))

    def test_is_frozen(self) -> None:
        a = iv(0, 1)
        with self.assertRaises(AttributeError):
            a.start = at(2)  # type: ignore[misc]


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(0, 2), iv(1, 3)])), [(0, 3)])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(0, 1), iv(1, 2)])), [(0, 2)])

    def test_gap_keeps_intervals_separate(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(0, 1), iv(2, 3)])), [(0, 1), (2, 3)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(0, 10), iv(2, 3)])), [(0, 10)])

    def test_unsorted_input_is_sorted(self) -> None:
        result = merge_intervals([iv(5, 6), iv(0, 1), iv(3, 4)])
        self.assertEqual(spans(result), [(0, 1), (3, 4), (5, 6)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), [iv(0, 1)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(spans(merge_intervals(x for x in [iv(0, 1), iv(1, 2)])), [(0, 2)])

    def test_mixed_offsets_merge_by_instant(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        a = Interval(datetime(2026, 1, 1, 1, tzinfo=plus_one), datetime(2026, 1, 1, 2, tzinfo=plus_one))
        self.assertEqual(merge_intervals([a, iv(0, 1)]), [iv(0, 1)])

    def test_result_is_deterministic(self) -> None:
        items = [iv(4, 5), iv(0, 2), iv(1, 3), iv(6, 7)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))

    def test_rejects_non_interval_item(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), (at(1), at(2))])  # type: ignore[list-item]

    def test_rejects_list_item_without_hashing_error(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]

    def test_rejects_none_item(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([None])  # type: ignore[list-item]

    def test_rejects_none_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_single_interval_not_in_list(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(42)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), [])
        self.assertEqual(intersect_intervals([iv(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 3)], [iv(2, 5)])), [(2, 3)])

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), [])

    def test_disjoint_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(2, 3)]), [])

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(2, 4), (6, 7), (9, 10)])

    def test_contained(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 10)], [iv(3, 4)])), [(3, 4)])

    def test_is_symmetric(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_first(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([("x", "y")], [iv(0, 1)])  # type: ignore[list-item]

    def test_rejects_bad_second(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], None)  # type: ignore[arg-type]


class TestSubtract(unittest.TestCase):
    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), [])

    def test_empty_subtrahend_returns_merged_minuend(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 1), iv(1, 2)], [])), [(0, 2)])

    def test_disjoint_subtrahend_leaves_minuend(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 1)], [iv(5, 6)])), [(0, 1)])

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 3)]), [])

    def test_exact_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(1, 2)]), [])

    def test_hole_splits_interval(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(3, 4)])), [(0, 3), (4, 10)])

    def test_trim_start_and_end(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 4)], [iv(0, 1)])), [(1, 4)])
        self.assertEqual(spans(subtract_intervals([iv(0, 4)], [iv(3, 9)])), [(0, 3)])

    def test_touching_subtrahend_does_not_remove(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 1)], [iv(1, 2)])), [(0, 1)])

    def test_multiple_holes(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 5), iv(8, 9)])
        self.assertEqual(spans(result), [(0, 1), (2, 4), (5, 8), (9, 10)])

    def test_subtrahend_spanning_several_minuend_pieces(self) -> None:
        result = subtract_intervals([iv(0, 2), iv(3, 5)], [iv(1, 4)])
        self.assertEqual(spans(result), [(0, 1), (4, 5)])

    def test_rejects_bad_subtrahend(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [1, 2])  # type: ignore[list-item]

    def test_rejects_bad_minuend(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals(5, [iv(0, 1)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_no_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])

    def test_single_block_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(1, 2)]), [])

    def test_gaps_between_merged_blocks(self) -> None:
        self.assertEqual(spans(find_gaps([iv(0, 1), iv(3, 4), iv(2.5, 2.75)])), [(1, 2.5), (2.75, 3)])

    def test_window_with_no_intervals_is_entire_gap(self) -> None:
        self.assertEqual(spans(find_gaps([], iv(0, 5))), [(0, 5)])

    def test_window_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 5)), [])

    def test_window_partial_gaps(self) -> None:
        self.assertEqual(spans(find_gaps([iv(1, 2), iv(4, 6)], iv(0, 8))), [(0, 1), (2, 4), (6, 8)])

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(spans(find_gaps([iv(10, 11)], iv(0, 5))), [(0, 5)])

    def test_window_must_be_interval_or_none(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], (at(0), at(1)))  # type: ignore[arg-type]

    def test_window_empty_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], [])  # type: ignore[arg-type]

    def test_rejects_bad_intervals(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None])  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(1, 3)]), timedelta(hours=3))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(2, 2.5)]), timedelta(minutes=90))

    def test_microsecond_exact(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(microseconds=1), BASE + timedelta(microseconds=3))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_bad_item(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([3600])  # type: ignore[list-item]


class TestConsistency(unittest.TestCase):
    def test_partition_identity(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        inter = intersect_intervals(a, b)
        diff = subtract_intervals(a, b)
        self.assertEqual(
            total_duration(a),
            total_duration(inter) + total_duration(diff),
        )
        self.assertEqual(intersect_intervals(inter, diff), [])


if __name__ == "__main__":
    unittest.main()
