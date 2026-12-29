import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_029 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def at(hour: int, minute: int = 0) -> datetime:
    return T0 + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


class TestInterval(unittest.TestCase):
    def test_duration_and_empty(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))
        self.assertTrue(iv(2, 2).is_empty)
        self.assertFalse(iv(2, 3).is_empty)

    def test_rejects_end_before_start(self) -> None:
        with self.assertRaises(ValueError):
            iv(3, 1)

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1))

    def test_rejects_non_utc_offset(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, tzinfo=plus_one), at(1))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in (None, 0, "2024-01-01", 1.5, T0.date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(AttributeError):
            item.start = at(2)  # type: ignore[misc]


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5), iv(1, 2)]), (iv(0, 5),))

    def test_touching_intervals_join(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_disjoint_stay_separate_and_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(0, 1), iv(2, 3)]),
            (iv(0, 1), iv(2, 3), iv(5, 6)),
        )

    def test_empty_intervals_dropped(self) -> None:
        self.assertEqual(merge_intervals([iv(2, 2), iv(0, 1)]), (iv(0, 1),))
        self.assertEqual(merge_intervals([iv(2, 2)]), ())

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_order_independent(self) -> None:
        a = [iv(0, 2), iv(4, 6), iv(1, 3)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(x for x in [iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_rejects_non_interval_items(self) -> None:
        for bad in ((at(0), at(1)), [1, 2], [None], [[iv(0, 1)]]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)

    def test_rejects_string_and_single_interval_container(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_list_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[1, 2]])


class TestIntersect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 3)], [iv(2, 5)]), (iv(2, 3),))

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_multiple_pieces(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(0, 4), iv(6, 8)], [iv(2, 7)]),
            (iv(2, 4), iv(6, 7)),
        )

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(3, 4)]), (iv(3, 4),))

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestSubtract(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())
        self.assertEqual(subtract_intervals([iv(0, 1)], []), (iv(0, 1),))

    def test_middle_cut_splits(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10))
        )

    def test_full_cover_removes(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), ())

    def test_touching_cut_leaves_piece(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))

    def test_edge_trim(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 5)], [iv(0, 2)]), (iv(2, 5),))
        self.assertEqual(subtract_intervals([iv(0, 5)], [iv(4, 9)]), (iv(0, 4),))

    def test_multiple_cuts_and_pieces(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 4), iv(6, 10)], [iv(1, 2), iv(3, 7), iv(9, 12)]),
            (iv(0, 1), iv(2, 3), iv(7, 9)),
        )

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [1])
        with self.assertRaises(TypeError):
            subtract_intervals(iv(0, 1), [])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], at(0), at(5)), (iv(0, 5),))

    def test_empty_window(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)], at(2), at(2)), ())

    def test_fully_covered_window(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], at(2), at(5)), ())

    def test_exact_gaps_between_intervals(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(4, 5)], at(0), at(6)),
            (iv(0, 1), iv(2, 4), iv(5, 6)),
        )

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], at(0), at(4)), ())

    def test_interval_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], at(0), at(5)), (iv(0, 5),))

    def test_rejects_inverted_window(self) -> None:
        with self.assertRaises(ValueError):
            find_gaps([], at(5), at(0))

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], "x", at(1))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_gaps([], datetime(2024, 1, 1), at(1))
        with self.assertRaises(TypeError):
            find_gaps([], at(0), None)  # type: ignore[arg-type]

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([(at(0), at(1))], at(0), at(2))


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(
            total_duration([iv(0, 1), iv(3, 4), iv(10, 10)]), timedelta(hours=2)
        )

    def test_minute_precision(self) -> None:
        self.assertEqual(
            total_duration([Interval(at(0, 0), at(0, 30))]), timedelta(minutes=30)
        )

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([None])  # type: ignore[list-item]


class TestConsistency(unittest.TestCase):
    def test_partition_identity(self) -> None:
        a = [iv(0, 5), iv(8, 9)]
        b = [iv(3, 6), iv(7, 12)]
        window = (at(0), at(12))
        inter = intersect_intervals(a, b)
        only_a = subtract_intervals(a, b)
        self.assertEqual(
            total_duration(merge_intervals(a)),
            total_duration(inter) + total_duration(only_a),
        )
        covered = total_duration(merge_intervals(a + b))
        gaps = find_gaps(a + b, *window)
        self.assertEqual(total_duration(gaps) + covered, timedelta(hours=12))


if __name__ == "__main__":
    unittest.main()
