import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_209 import (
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
    def test_normalises_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 2, tzinfo=plus_two), at(1))
        self.assertEqual(item.start, at(0))
        self.assertIsNotNone(item.start.utcoffset())
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, timedelta(hours=1))

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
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

    def test_rejects_non_datetime_endpoints(self) -> None:
        for bad in (None, 0, 1.5, "2024-01-01T00:00:00Z", [at(0)]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_rejects_out_of_range_utc_conversion(self) -> None:
        far = timezone(timedelta(hours=1))
        low = datetime.min.replace(tzinfo=far)
        with self.assertRaises(ValueError):
            Interval(low, at(1))


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())
        self.assertEqual(merge_intervals(iter([])), ())

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1)]), (iv(0, 1),))

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(1, 2), iv(2, 5)]), (iv(0, 5),))

    def test_touching_intervals_coalesce(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_disjoint_stay_separate_and_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(0, 1), iv(2, 3)]),
            (iv(0, 1), iv(2, 3), iv(5, 6)),
        )

    def test_order_independent(self) -> None:
        items = [iv(0, 2), iv(4, 6), iv(1, 3), iv(7, 8)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_mixed_timezones_merge_by_instant(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        shifted = Interval(datetime(2024, 1, 1, 2, tzinfo=plus_one), datetime(2024, 1, 1, 3, tzinfo=plus_one))
        self.assertEqual(merge_intervals([iv(0, 1), shifted]), (iv(0, 2),))

    def test_rejects_non_interval_records(self) -> None:
        for bad in ([(at(0), at(1))], [None], [iv(0, 1), "x"], [[at(0), at(1)]]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)  # type: ignore[arg-type]

    def test_rejects_non_iterable_container(self) -> None:
        for bad in (None, 5, iv(0, 1), "ab", b"ab"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)  # type: ignore[arg-type]

    def test_rejects_list_inside_container_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[iv(0, 1)]])  # type: ignore[list-item]


class TestIntersect(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 4)], [iv(2, 6)]), (iv(2, 4),))

    def test_touching_yields_nothing(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), ())

    def test_multiple_pieces(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(0, 3), iv(5, 9)], [iv(2, 6), iv(8, 10)]),
            (iv(2, 3), iv(5, 6), iv(8, 9)),
        )

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(3, 4)]), (iv(3, 4),))

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [(at(0), at(1))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestSubtract(unittest.TestCase):
    def test_no_subtrahend(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], []), (iv(0, 2),))

    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 2)]), ())

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 3)]), ())

    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10)))

    def test_trims_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(-2, 1), iv(3, 9)]), (iv(1, 3),))

    def test_touching_hole_removes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))

    def test_multiple_holes_and_minuend_pieces(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 4), iv(6, 10)], [iv(1, 2), iv(3, 7), iv(9, 12)]),
            (iv(0, 1), iv(2, 3), iv(7, 9)),
        )

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], ["bad"])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_reports_exact_gaps(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(3, 4)], iv(0, 5)),
            (iv(0, 1), iv(2, 3), iv(4, 5)),
        )

    def test_full_coverage_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(3, 6)], iv(1, 5)), ())

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 5)), (iv(0, 5),))

    def test_rejects_bad_window(self) -> None:
        for bad in (None, (at(0), at(1)), "window"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    find_gaps([], bad)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5), iv(7, 8)]), timedelta(hours=6))

    def test_touching_counted_fully(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_sub_second_precision_exact(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
