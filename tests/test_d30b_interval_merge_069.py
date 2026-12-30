import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_069 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS2 = timezone(timedelta(hours=2))


def t(hour: int) -> datetime:
    return datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=hour)


def iv(a: int, b: int) -> Interval:
    return Interval(t(a), t(b))


class TestIntervalConstruction(unittest.TestCase):
    def test_valid_interval_and_duration(self) -> None:
        i = iv(1, 3)
        self.assertEqual(i.duration, timedelta(hours=2))

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = t(0)  # type: ignore[misc]

    def test_normalises_to_utc(self) -> None:
        a = Interval(datetime(2024, 1, 1, 12, tzinfo=PLUS2), t(11))
        self.assertEqual(a.start.utcoffset(), timedelta(0))
        self.assertEqual(a.start, t(10))
        self.assertEqual(a, Interval(t(10), t(11)))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, 1), t(2))
        with self.assertRaises(ValueError):
            Interval(t(1), datetime(2024, 1, 1, 2))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(t(1), t(1))
        with self.assertRaises(ValueError):
            Interval(t(2), t(1))

    def test_rejects_wrong_types(self) -> None:
        for bad in (None, "2024-01-01", 0, 1.5, [t(1)]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, t(2))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(t(1), bad)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_and_touching_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 5)]), (iv(1, 5),))
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_contained(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3)]), (iv(1, 10),))

    def test_disjoint_kept_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)]),
            (iv(1, 2), iv(3, 4), iv(5, 6)),
        )

    def test_order_independent(self) -> None:
        items = [iv(1, 3), iv(2, 5), iv(7, 8), iv(8, 9)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(x for x in [iv(1, 2), iv(2, 4)]), (iv(1, 4),))

    def test_rejects_non_interval_items(self) -> None:
        for bad in ([iv(1, 2), (t(3), t(4))], [iv(1, 2), None], [[t(1), t(2)]]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        for bad in (None, 5, "abc", b"ab", iv(1, 2)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())

    def test_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 5)], [iv(3, 8)]), (iv(3, 5),))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(
            intersect_intervals(a, b), (iv(2, 4), iv(6, 7), iv(9, 10))
        )

    def test_symmetric(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_empty_removed_returns_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 4)], []), (iv(1, 4),))

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 4)]), ())

    def test_full_cover(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), ())

    def test_middle_split(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 10)], [iv(3, 5)]), (iv(1, 3), iv(5, 10))
        )

    def test_touching_removed_no_change(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(3, 5)]), (iv(1, 3),))
        self.assertEqual(subtract_intervals([iv(3, 5)], [iv(1, 3)]), (iv(3, 5),))

    def test_trim_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(0, 2)]), (iv(2, 5),))
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(4, 9)]), (iv(1, 4),))

    def test_multiple_removed_across_base(self) -> None:
        base = [iv(0, 10), iv(12, 20)]
        removed = [iv(1, 2), iv(4, 5), iv(9, 13), iv(18, 30)]
        self.assertEqual(
            subtract_intervals(base, removed),
            (iv(0, 1), iv(2, 4), iv(5, 9), iv(13, 18)),
        )

    def test_removed_spanning_several_base(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 2), iv(3, 5)], [iv(1, 4)]),
            (iv(0, 1), iv(4, 5)),
        )

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([None], [iv(1, 2)])  # type: ignore[list-item]


class TestGaps(unittest.TestCase):
    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(1, 5)), (iv(1, 5),))

    def test_full_coverage_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(1, 5)), ())

    def test_interior_gaps(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(3, 4)], iv(0, 6)),
            (iv(0, 1), iv(2, 3), iv(4, 6)),
        )

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2), iv(2, 3)], iv(1, 3)), ())

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (t(1), t(2)))  # type: ignore[arg-type]

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None], iv(1, 2))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(1, 3)]), timedelta(hours=3))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(
            total_duration([iv(0, 1), iv(5, 7)]), timedelta(hours=3)
        )

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(0, 1), "x"])  # type: ignore[list-item]


class TestDeterminism(unittest.TestCase):
    def test_repeat_calls_identical(self) -> None:
        items = [iv(5, 9), iv(0, 2), iv(1, 3)]
        self.assertEqual(merge_intervals(items), merge_intervals(items))
        self.assertEqual(
            subtract_intervals(items, [iv(1, 6)]), subtract_intervals(items, [iv(1, 6)])
        )


if __name__ == "__main__":
    unittest.main()
