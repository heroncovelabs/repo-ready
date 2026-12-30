import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_149 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))


def t(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(t(a), t(b))


class TestInterval(unittest.TestCase):
    def test_normalises_to_utc(self) -> None:
        x = Interval(datetime(2024, 1, 1, 12, tzinfo=PLUS_TWO), t(11))
        self.assertEqual(x.start, t(10))
        self.assertEqual(x.start.utcoffset(), timedelta(0))
        self.assertEqual(x.duration, timedelta(hours=1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), t(1))

    def test_rejects_non_datetime(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, t(1))
                with self.assertRaises(TypeError):
                    Interval(t(0), bad)

    def test_rejects_zero_length_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(t(1), t(1))
        with self.assertRaises(ValueError):
            Interval(t(2), t(1))

    def test_rejects_utc_conversion_overflow(self) -> None:
        low = datetime.min.replace(tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaises(ValueError):
            Interval(low, t(1))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = t(0)  # type: ignore[misc]


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_merged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 5)]), (iv(1, 5),))

    def test_contained_merged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3)]), (iv(1, 10),))

    def test_touching_merged_half_open(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_gap_kept(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(3, 4)]), (iv(1, 2), iv(3, 4)))

    def test_order_independent(self) -> None:
        a = merge_intervals([iv(5, 6), iv(1, 2), iv(2, 3)])
        b = merge_intervals([iv(1, 2), iv(2, 3), iv(5, 6)])
        self.assertEqual(a, b)
        self.assertEqual(a, (iv(1, 3), iv(5, 6)))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_mixed_timezones_equal(self) -> None:
        a = Interval(datetime(2024, 1, 1, 12, tzinfo=PLUS_TWO), t(11))
        self.assertEqual(merge_intervals([a, iv(10, 11)]), (iv(10, 11),))

    def test_rejects_non_sequence(self) -> None:
        for bad in (None, iv(1, 2), "abc", {iv(1, 2)}, (x for x in [iv(1, 2)])):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)  # type: ignore[arg-type]

    def test_rejects_non_interval_records(self) -> None:
        for bad in ((t(1), t(2)), [t(1), t(2)], None, "x", [[t(1), t(2)]]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(1, 2), bad])  # type: ignore[list-item]


class TestIntersect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 5)], [iv(3, 8)]), (iv(3, 5),))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_multiple_pieces(self) -> None:
        a = [iv(1, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(
            intersect_intervals(a, b), (iv(2, 4), iv(6, 7), iv(9, 10))
        )

    def test_symmetric(self) -> None:
        a = [iv(1, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [iv(1, 2), "x"])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())

    def test_empty_remove(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 4)], []), (iv(1, 4),))

    def test_disjoint_remove_no_effect(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(5, 6)]), (iv(1, 2),))

    def test_touching_remove_no_effect(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(2, 3)]), (iv(1, 2),))
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 2)]), (iv(2, 3),))

    def test_remove_covers_all(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), ())

    def test_split_in_middle(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 10)], [iv(3, 5)]), (iv(1, 3), iv(5, 10)))

    def test_trim_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(0, 2)]), (iv(2, 5),))
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(4, 9)]), (iv(1, 4),))

    def test_multiple_removes_and_bases(self) -> None:
        base = [iv(1, 5), iv(7, 12)]
        remove = [iv(2, 3), iv(4, 8), iv(10, 11)]
        self.assertEqual(
            subtract_intervals(base, remove),
            (iv(1, 2), iv(3, 4), iv(8, 10), iv(11, 12)),
        )

    def test_overlapping_removes_merged_first(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(1, 3), iv(2, 4), iv(6, 7)]),
            (iv(0, 1), iv(4, 6), iv(7, 10)),
        )

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], "no")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_intervals([t(1)], [iv(1, 2)])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(1, 5)), (iv(1, 5),))

    def test_full_coverage_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(1, 5)), ())

    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3), iv(4, 5)], iv(0, 6)),
            (iv(0, 2), iv(3, 4), iv(5, 6)),
        )

    def test_boundary_touch_yields_exact_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2)], iv(1, 2)), ())
        self.assertEqual(find_gaps([iv(2, 3)], iv(1, 4)), (iv(1, 2), iv(3, 4)))

    def test_rejects_bad_window(self) -> None:
        for bad in (None, (t(1), t(2)), "x"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    find_gaps([], bad)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_non_overlapping(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(3, 5)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 4), iv(2, 6)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(2, 3)]), timedelta(hours=2))

    def test_exact_microseconds(self) -> None:
        a = Interval(datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, 0, 0, 0, 1, tzinfo=UTC))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            total_duration([[t(1), t(2)]])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
