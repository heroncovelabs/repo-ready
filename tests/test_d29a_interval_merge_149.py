import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_149 import (
    Interval,
    gaps_within,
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


class TestInterval(unittest.TestCase):
    def test_converts_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        i = Interval(datetime(2024, 1, 1, 2, tzinfo=plus_two), at(1))
        self.assertEqual(i.start, at(0))
        self.assertEqual(i.start.utcoffset(), timedelta(0))

    def test_duration_and_empty(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))
        self.assertTrue(iv(2, 2).is_empty)
        self.assertFalse(iv(2, 3).is_empty)

    def test_zero_length_is_valid(self) -> None:
        self.assertEqual(iv(5, 5).duration, timedelta(0))

    def test_rejects_utc_conversion_overflow(self) -> None:
        far = timezone(timedelta(hours=5))
        with self.assertRaises(ValueError):
            Interval(datetime(1, 1, 1, tzinfo=far), at(0))

    def test_rejects_end_before_start(self) -> None:
        with self.assertRaises(ValueError):
            iv(3, 2)

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1))

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2024-01-01", at(1))

    def test_rejects_non_datetime_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), 1700000000)

    def test_rejects_none_bounds(self) -> None:
        with self.assertRaises(TypeError):
            Interval(None, at(1))
        with self.assertRaises(TypeError):
            Interval(at(0), None)

    def test_is_frozen(self) -> None:
        i = iv(0, 1)
        with self.assertRaises(AttributeError):
            i.start = at(5)  # type: ignore[misc]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5)]), (iv(0, 5),))

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), (iv(0, 10),))

    def test_touching_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 5), iv(5, 9)]), (iv(0, 9),))

    def test_disjoint_stay_separate_and_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(6, 7), iv(0, 1), iv(3, 4)]),
            (iv(0, 1), iv(3, 4), iv(6, 7)),
        )

    def test_empty_intervals_dropped(self) -> None:
        self.assertEqual(merge_intervals([iv(2, 2), iv(0, 1)]), (iv(0, 1),))
        self.assertEqual(merge_intervals([iv(2, 2)]), ())

    def test_deterministic_regardless_of_order(self) -> None:
        items = [iv(4, 6), iv(0, 2), iv(1, 3), iv(8, 9)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(i, i + 1) for i in range(3)), (iv(0, 3),))

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)

    def test_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")

    def test_rejects_single_interval_not_in_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))

    def test_rejects_tuple_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(at(0), at(1))])

    def test_rejects_list_record_without_crashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), None])

    def test_rejects_invalid_record_even_if_empty(self) -> None:
        # A malformed record must fail even though an empty interval would not change the result.
        with self.assertRaises(TypeError):
            merge_intervals([iv(2, 2), 0])


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 5)], [iv(3, 9)]), (iv(3, 5),))

    def test_multiple_pieces(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(0, 4), iv(6, 10)], [iv(2, 7)]),
            (iv(2, 4), iv(6, 7)),
        )

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 5)], [iv(5, 9)]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_identical_inputs(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(0, 2)]), (iv(0, 2),))

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(0, 2), iv(1, 4)], [iv(3, 5)]), (iv(3, 4),)
        )

    def test_rejects_wrong_type_in_second(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [(at(0), at(1))])

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], None)


class TestSubtractIntervals(unittest.TestCase):
    def test_no_overlap_returns_minuend(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(5, 6)]), (iv(0, 2),))

    def test_full_cover_returns_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 5)]), ())

    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 4)]), (iv(0, 3), iv(4, 10))
        )

    def test_trims_start_and_end(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(-5, 2), iv(8, 20)]),
            (iv(2, 8),),
        )

    def test_touching_cut_leaves_original(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 5)], [iv(5, 9)]), (iv(0, 5),))

    def test_multiple_minuend_pieces(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 3), iv(5, 8)], [iv(2, 6)]),
            (iv(0, 2), iv(6, 8)),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())
        self.assertEqual(subtract_intervals([iv(0, 1)], []), (iv(0, 1),))

    def test_subtracting_self_gives_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(0, 4)]), ())

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], ["x"])
        with self.assertRaises(TypeError):
            subtract_intervals(5, [iv(0, 1)])


class TestGapsWithin(unittest.TestCase):
    def test_reports_exact_gaps(self) -> None:
        self.assertEqual(
            gaps_within(iv(0, 10), [iv(1, 3), iv(5, 6)]),
            (iv(0, 1), iv(3, 5), iv(6, 10)),
        )

    def test_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(gaps_within(iv(0, 4), []), (iv(0, 4),))

    def test_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(gaps_within(iv(2, 4), [iv(0, 5)]), ())

    def test_touching_intervals_have_no_gap(self) -> None:
        self.assertEqual(gaps_within(iv(0, 4), [iv(0, 2), iv(2, 4)]), ())

    def test_empty_window(self) -> None:
        self.assertEqual(gaps_within(iv(3, 3), [iv(0, 1)]), ())

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            gaps_within((at(0), at(1)), [])

    def test_rejects_none_window(self) -> None:
        with self.assertRaises(TypeError):
            gaps_within(None, [])

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            gaps_within(iv(0, 1), [None])


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 5)]), timedelta(hours=5))

    def test_microsecond_precision(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(microseconds=1), BASE + timedelta(microseconds=3))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([1.5])
        with self.assertRaises(TypeError):
            total_duration(None)


if __name__ == "__main__":
    unittest.main()
