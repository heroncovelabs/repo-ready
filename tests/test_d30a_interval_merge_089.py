import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_089 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(at(a), at(b))


class TestInterval(unittest.TestCase):
    def test_normalises_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        a = Interval(datetime(2024, 1, 1, 2, 0, tzinfo=plus_two), at(3))
        self.assertEqual(a, iv(0, 3))
        self.assertEqual(a.start.utcoffset(), timedelta(0))

    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3.5).duration, timedelta(hours=2.5))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in (None, 0, "2024-01-01", 1.5, T0.date()):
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

    def test_offset_overflow_is_value_error(self) -> None:
        far = datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaises(ValueError):
            Interval(far, datetime(9999, 1, 1, tzinfo=UTC))

    def test_is_frozen(self) -> None:
        a = iv(0, 1)
        with self.assertRaises(AttributeError):
            a.start = at(5)  # type: ignore[misc]


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(iter(())), [])
        self.assertEqual(total_duration([]), timedelta(0))

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 2), iv(1, 3)]), [iv(0, 3)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), [iv(0, 10)])

    def test_adjacent_intervals_coalesce(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(1, 2)]), [iv(0, 2)])

    def test_gap_is_preserved(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(2, 3)]), [iv(0, 1), iv(2, 3)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), [iv(0, 1)])

    def test_output_sorted_regardless_of_input_order(self) -> None:
        a = merge_intervals([iv(5, 6), iv(0, 1), iv(3, 4)])
        b = merge_intervals([iv(3, 4), iv(5, 6), iv(0, 1)])
        self.assertEqual(a, b)
        self.assertEqual(a, [iv(0, 1), iv(3, 4), iv(5, 6)])

    def test_input_not_mutated(self) -> None:
        items = [iv(2, 3), iv(0, 1)]
        merge_intervals(items)
        self.assertEqual(items, [iv(2, 3), iv(0, 1)])

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")  # type: ignore[arg-type]

    def test_rejects_non_interval_element(self) -> None:
        for bad in (None, (at(0), at(1)), [at(0), at(1)], ["x"], 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(0, 1), bad])  # type: ignore[list-item]

    def test_rejects_list_element_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[iv(0, 1)]])  # type: ignore[list-item]


class TestIntersect(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), [])
        self.assertEqual(intersect_intervals([iv(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 3)], [iv(2, 5)]), [iv(2, 3)])

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), [])

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 2), iv(4, 8)]
        right = [iv(1, 5), iv(7, 9)]
        self.assertEqual(
            intersect_intervals(left, right), [iv(1, 2), iv(4, 5), iv(7, 8)]
        )

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_no_removals(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], []), [iv(0, 2)])

    def test_remove_from_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 2)]), [])

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 3)]), [])

    def test_middle_split(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 4)]), [iv(0, 3), iv(4, 10)]
        )

    def test_edge_trim(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 2)]), [iv(2, 10)])
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(8, 10)]), [iv(0, 8)])

    def test_touching_removal_is_noop(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 3)]), [iv(0, 2)])

    def test_multiple_cuts(self) -> None:
        base = [iv(0, 10), iv(12, 20)]
        cuts = [iv(1, 2), iv(5, 6), iv(15, 25)]
        self.assertEqual(
            subtract_intervals(base, cuts),
            [iv(0, 1), iv(2, 5), iv(6, 10), iv(12, 15)],
        )

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestGaps(unittest.TestCase):
    def test_window_with_no_intervals_is_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 4)), [iv(0, 4)])

    def test_reports_exact_gaps(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(3, 4)], iv(0, 5)),
            [iv(0, 1), iv(2, 3), iv(4, 5)],
        )

    def test_fully_covered_window(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)], iv(1, 2)), [])

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(-5, -1), iv(9, 10)], iv(0, 4)), [iv(0, 4)])

    def test_rejects_non_interval_window(self) -> None:
        for bad in (None, (at(0), at(1)), "x"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    find_gaps([], bad)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(1, 3)]), timedelta(hours=3))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(5, 7)]), timedelta(hours=3))

    def test_fractional_hours(self) -> None:
        self.assertEqual(total_duration([iv(0, 0.25)]), timedelta(minutes=15))

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(42)  # type: ignore[arg-type]


class TestInvariants(unittest.TestCase):
    def test_gaps_plus_intersection_equal_window(self) -> None:
        items = [iv(0, 3), iv(5, 6), iv(2, 4)]
        window = iv(-1, 7)
        covered = total_duration(intersect_intervals(items, [window]))
        gaps = total_duration(find_gaps(items, window))
        self.assertEqual(covered + gaps, window.duration)

    def test_subtract_then_intersect_is_empty(self) -> None:
        a = [iv(0, 10)]
        b = [iv(2, 4), iv(6, 8)]
        self.assertEqual(intersect_intervals(subtract_intervals(a, b), b), [])


if __name__ == "__main__":
    unittest.main()
