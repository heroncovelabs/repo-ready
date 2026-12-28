import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_009 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2024, 1, 1, tzinfo=UTC)


def t(hour: int, minute: int = 0) -> datetime:
    return BASE + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(t(a), t(b))


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_rejects_empty_and_inverted(self) -> None:
        with self.assertRaises(ValueError):
            Interval(t(1), t(1))
        with self.assertRaises(ValueError):
            Interval(t(2), t(1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), t(1))
        with self.assertRaises(ValueError):
            Interval(t(0), datetime(2024, 1, 1, 5))

    def test_rejects_non_utc_offset(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, tzinfo=plus_two), t(5))
        with self.assertRaises(ValueError):
            Interval(t(0), datetime(2024, 1, 1, 5, tzinfo=plus_two))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, t(0).date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, t(5))
                with self.assertRaises(TypeError):
                    Interval(t(0), bad)

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(AttributeError):
            item.start = t(2)  # type: ignore[misc]


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(iter(())), ())

    def test_single(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 5), iv(2, 3), iv(4, 8)]), (iv(0, 8),))

    def test_adjacent_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_disjoint_stay_separate_and_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(0, 1), iv(2, 3)]),
            (iv(0, 1), iv(2, 3), iv(5, 6)),
        )

    def test_order_independent(self) -> None:
        items = [iv(0, 2), iv(1, 4), iv(6, 7), iv(4, 5)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_minute_precision_boundary(self) -> None:
        a = Interval(t(0), t(0, 30))
        b = Interval(t(0, 30), t(1))
        self.assertEqual(merge_intervals([a, b]), (Interval(t(0), t(1)),))

    def test_rejects_non_interval_elements(self) -> None:
        for bad in ([(t(0), t(1))], [["x"]], ["abc"], [None], [t(0)]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)

    def test_rejects_non_iterable_and_string_input(self) -> None:
        for bad in (None, 5, "abc", b"ab"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)


class TestIntersect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 3)], [iv(2, 5)]), (iv(2, 3),))

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 4)]), (iv(2, 4),))

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals([iv(0, 4), iv(6, 9)], [iv(2, 7)])
        self.assertEqual(result, (iv(2, 4), iv(6, 7)))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [None])
        with self.assertRaises(TypeError):
            intersect_intervals("ab", [iv(0, 1)])


class TestSubtract(unittest.TestCase):
    def test_no_subtrahend(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], []), (iv(0, 4),))

    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 4)]), ())

    def test_full_cover(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 5)]), ())

    def test_hole_in_middle(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10))
        )

    def test_touching_subtrahend_leaves_original(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2)]), (iv(2, 4),))

    def test_multiple_holes(self) -> None:
        result = subtract_intervals([iv(0, 10), iv(12, 14)], [iv(1, 2), iv(4, 6), iv(13, 20)])
        self.assertEqual(result, (iv(0, 1), iv(2, 4), iv(6, 10), iv(12, 13)))

    def test_subtrahend_overlapping_each_other(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(1, 4), iv(3, 6)]),
            (iv(0, 1), iv(6, 10)),
        )

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [1])
        with self.assertRaises(TypeError):
            subtract_intervals(None, [iv(0, 1)])


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(3, 6)], iv(1, 5)), ())

    def test_gaps_reported_exactly(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(4, 5)], iv(0, 6)),
            (iv(0, 1), iv(2, 4), iv(5, 6)),
        )

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 5)), (iv(0, 5),))

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (t(0), t(1)))
        with self.assertRaises(TypeError):
            find_gaps([], None)


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 4)]), timedelta(hours=2))

    def test_sub_second_precision(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([None])


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_identical(self) -> None:
        items = [iv(5, 9), iv(0, 2), iv(1, 3)]
        self.assertEqual(merge_intervals(items), merge_intervals(items))
        self.assertEqual(
            subtract_intervals(items, [iv(2, 6)]), subtract_intervals(items, [iv(2, 6)])
        )


if __name__ == "__main__":
    unittest.main()
