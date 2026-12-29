import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_169 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))


def ts(hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, second, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    """Interval between whole hours on 2024-01-01 UTC."""
    return Interval(ts(a), ts(b))


class TestIntervalConstruction(unittest.TestCase):
    def test_normalises_to_utc(self) -> None:
        local = datetime(2024, 1, 1, 12, 0, tzinfo=PLUS_TWO)
        interval = Interval(local, ts(12, 30))
        self.assertEqual(interval.start, ts(10))
        self.assertEqual(interval.start.utcoffset(), timedelta(0))
        self.assertEqual(interval.duration, timedelta(hours=2, minutes=30))

    def test_rejects_naive_datetime(self) -> None:
        naive = datetime(2024, 1, 1, 10)
        with self.assertRaises(ValueError):
            Interval(naive, ts(11))
        with self.assertRaises(ValueError):
            Interval(ts(10), naive)

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ("2024-01-01T10:00:00Z", 1704103200, None, 1.0, ts(10).date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, ts(11))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(ts(10), bad)  # type: ignore[arg-type]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(10), ts(10))
        with self.assertRaises(ValueError):
            Interval(ts(11), ts(10))

    def test_rejects_out_of_range_conversion(self) -> None:
        extreme = datetime.min.replace(tzinfo=PLUS_TWO)
        with self.assertRaises(ValueError):
            Interval(extreme, ts(10))

    def test_is_frozen(self) -> None:
        interval = iv(1, 2)
        with self.assertRaises(Exception):
            interval.start = ts(0)  # type: ignore[misc]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 5)]), (iv(1, 5),))

    def test_touching_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(3, 4)]), (iv(1, 10),))

    def test_gap_keeps_intervals_separate(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(1, 2)]),
            (iv(1, 2), iv(5, 6)),
        )

    def test_order_independent_and_deterministic(self) -> None:
        items = [iv(4, 6), iv(1, 2), iv(2, 3), iv(5, 8), iv(10, 11)]
        expected = (iv(1, 3), iv(4, 8), iv(10, 11))
        self.assertEqual(merge_intervals(items), expected)
        self.assertEqual(merge_intervals(reversed(items)), expected)

    def test_microsecond_boundary(self) -> None:
        a = Interval(ts(1), ts(1, 0, 0) + timedelta(microseconds=1))
        b = Interval(ts(1) + timedelta(microseconds=1), ts(2))
        self.assertEqual(merge_intervals([a, b]), (Interval(ts(1), ts(2)),))

    def test_mixed_timezones_compare_by_instant(self) -> None:
        local = Interval(datetime(2024, 1, 1, 3, tzinfo=PLUS_TWO), ts(2))
        self.assertEqual(merge_intervals([iv(1, 2), local]), (iv(1, 2),))

    def test_rejects_non_iterable_and_wrong_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(iv(1, 2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals([(ts(1), ts(2))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), [ts(3), ts(4)]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([[ts(1)]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 4)], [iv(3, 6)]), (iv(3, 4),))

    def test_touching_is_empty_half_open(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals([iv(0, 5), iv(7, 10)], [iv(3, 8)])
        self.assertEqual(result, (iv(3, 5), iv(7, 8)))

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 3)]), (iv(2, 3),))

    def test_rejects_bad_collections(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [object()])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([iv(1, 2)], []), (iv(1, 2),))

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), ())

    def test_exact_match_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(1, 2)]), ())

    def test_middle_cut_splits(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]),
            (iv(0, 3), iv(5, 10)),
        )

    def test_edge_trim(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(0, 1)]), (iv(1, 4),))
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(3, 9)]), (iv(0, 3),))

    def test_touching_removal_changes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(2, 3)]), (iv(1, 2),))
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 1)]), (iv(1, 2),))

    def test_multiple_removals_and_bases(self) -> None:
        base = [iv(0, 4), iv(6, 10)]
        remove = [iv(1, 2), iv(3, 7), iv(9, 20)]
        self.assertEqual(
            subtract_intervals(base, remove),
            (iv(0, 1), iv(2, 3), iv(7, 9)),
        )

    def test_overlapping_inputs_are_normalised_first(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 2), iv(1, 5)], [iv(3, 4)]),
            (iv(0, 3), iv(4, 5)),
        )

    def test_rejects_bad_collections(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_intervals(iv(1, 2), [iv(1, 2)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_gives_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 6)], iv(1, 5)), ())

    def test_reports_exact_gaps(self) -> None:
        covering = [iv(1, 2), iv(3, 4), iv(4, 5)]
        self.assertEqual(
            find_gaps(covering, iv(0, 6)),
            (iv(0, 1), iv(2, 3), iv(5, 6)),
        )

    def test_gap_boundaries_are_half_open(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2)], iv(1, 2)), ())
        self.assertEqual(find_gaps([iv(0, 1)], iv(1, 2)), (iv(1, 2),))

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], (ts(0), ts(5)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], None)  # type: ignore[arg-type]

    def test_rejects_bad_covering_items(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([ts(1)], iv(0, 5))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(5, 7)]), timedelta(hours=3))

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 3)]), timedelta(hours=3))

    def test_microsecond_precision(self) -> None:
        a = Interval(ts(0), ts(0) + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_bad_collection(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            total_duration([1, 2])  # type: ignore[list-item]


class TestConsistency(unittest.TestCase):
    def test_partition_identity(self) -> None:
        """Covered + gaps over a window equals the window's duration."""
        covering = [iv(1, 3), iv(2, 5), iv(8, 9)]
        window = iv(0, 10)
        covered = intersect_intervals(covering, [window])
        gaps = find_gaps(covering, window)
        self.assertEqual(total_duration(covered) + total_duration(gaps), window.duration)


if __name__ == "__main__":
    unittest.main()
