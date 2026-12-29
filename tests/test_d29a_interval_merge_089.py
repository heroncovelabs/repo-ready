import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_089 import (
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


def spans(intervals) -> list:
    return [(x.start, x.end) for x in intervals]


class TestInterval(unittest.TestCase):
    def test_basic_construction_and_duration(self) -> None:
        x = iv(1, 3)
        self.assertEqual(x.duration, timedelta(hours=2))
        self.assertEqual(x.start, at(1))
        self.assertEqual(x.end, at(3))

    def test_normalises_offset_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        x = Interval(datetime(2024, 1, 1, 2, tzinfo=plus_two), at(1))
        self.assertEqual(x.start.utcoffset(), timedelta(0))
        self.assertEqual(x.start, at(0))
        self.assertEqual(x, Interval(at(0), at(1)))

    def test_rejects_zero_length(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_rejects_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, T0.date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)

    def test_out_of_range_offset_overflow_is_value_error(self) -> None:
        # datetime.min with a positive offset cannot be expressed in UTC.
        plus = timezone(timedelta(hours=5))
        low = datetime.min.replace(tzinfo=plus)
        with self.assertRaises(ValueError):
            Interval(low, at(1))

    def test_contains_is_half_open(self) -> None:
        x = iv(1, 2)
        self.assertTrue(x.contains(at(1)))
        self.assertFalse(x.contains(at(2)))
        self.assertFalse(x.contains(at(0.5)))

    def test_contains_rejects_naive(self) -> None:
        with self.assertRaises(ValueError):
            iv(1, 2).contains(datetime(2024, 1, 1, 1))

    def test_is_frozen(self) -> None:
        x = iv(1, 2)
        with self.assertRaises(Exception):
            x.start = at(0)  # type: ignore[misc]


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(iter(())), ())

    def test_single_interval(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2)])), [(at(1), at(2))])

    def test_overlapping_merge(self) -> None:
        out = merge_intervals([iv(1, 3), iv(2, 5)])
        self.assertEqual(spans(out), [(at(1), at(5))])

    def test_touching_intervals_merge(self) -> None:
        out = merge_intervals([iv(1, 2), iv(2, 3)])
        self.assertEqual(spans(out), [(at(1), at(3))])

    def test_disjoint_stay_separate(self) -> None:
        out = merge_intervals([iv(5, 6), iv(1, 2)])
        self.assertEqual(spans(out), [(at(1), at(2)), (at(5), at(6))])

    def test_contained_interval_absorbed(self) -> None:
        out = merge_intervals([iv(0, 10), iv(2, 3), iv(4, 5)])
        self.assertEqual(spans(out), [(at(0), at(10))])

    def test_order_independent_and_deterministic(self) -> None:
        a = [iv(5, 7), iv(1, 2), iv(2, 3), iv(6, 9)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))
        self.assertEqual(spans(merge_intervals(a)), [(at(1), at(3)), (at(5), at(9))])

    def test_accepts_tuple_records(self) -> None:
        out = merge_intervals([(at(1), at(2)), iv(2, 4)])
        self.assertEqual(spans(out), [(at(1), at(4))])

    def test_mixed_offsets_merge_on_instant(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        a = Interval(datetime(2024, 1, 1, 1, tzinfo=plus_one), at(2))  # 00:00Z
        out = merge_intervals([a, iv(1, 3)])
        self.assertEqual(spans(out), [(at(0), at(3))])

    def test_rejects_string_container(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(5)
        with self.assertRaises(TypeError):
            merge_intervals(None)

    def test_rejects_malformed_record_type(self) -> None:
        for bad in ([at(1), at(2)], "ab", None, 3, (at(1),), {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    merge_intervals([iv(0, 1), bad])

    def test_rejects_tuple_with_wrong_arity(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(at(1), at(2), at(3))])

    def test_rejects_tuple_with_bad_bounds(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([("2024", at(2))])
        with self.assertRaises(ValueError):
            merge_intervals([(at(2), at(1))])
        with self.assertRaises(ValueError):
            merge_intervals([(at(1), at(1))])

    def test_rejects_list_record_even_if_valid_shape(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(1), at(2)]])

    def test_list_containing_list_does_not_hash(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[[1, 2]]])


class TestIntersect(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_simple_overlap(self) -> None:
        out = intersect_intervals([iv(1, 4)], [iv(3, 6)])
        self.assertEqual(spans(out), [(at(3), at(4))])

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 10)]
        out = intersect_intervals(left, right)
        self.assertEqual(spans(out), [(at(2), at(3)), (at(5), at(6)), (at(8), at(9))])

    def test_identical_inputs(self) -> None:
        a = [iv(1, 2), iv(4, 5)]
        self.assertEqual(spans(intersect_intervals(a, a)), spans(merge_intervals(a)))

    def test_unsorted_inputs_are_canonicalised(self) -> None:
        out = intersect_intervals([iv(5, 9), iv(0, 3)], [iv(2, 6)])
        self.assertEqual(spans(out), [(at(2), at(3)), (at(5), at(6))])

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [42])
        with self.assertRaises(TypeError):
            intersect_intervals("ab", [iv(1, 2)])


class TestSubtract(unittest.TestCase):
    def test_subtract_nothing(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 3)], [])), [(at(1), at(3))])

    def test_subtract_from_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 3)]), ())

    def test_subtract_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(0, 4)]), ())

    def test_subtract_middle_splits(self) -> None:
        out = subtract_intervals([iv(0, 10)], [iv(3, 5)])
        self.assertEqual(spans(out), [(at(0), at(3)), (at(5), at(10))])

    def test_subtract_prefix_and_suffix(self) -> None:
        out = subtract_intervals([iv(0, 10)], [iv(0, 2), iv(8, 12)])
        self.assertEqual(spans(out), [(at(2), at(8))])

    def test_touching_subtrahend_leaves_minuend(self) -> None:
        out = subtract_intervals([iv(1, 3)], [iv(3, 5), iv(-1, 1)])
        self.assertEqual(spans(out), [(at(1), at(3))])

    def test_multiple_subtrahends_with_gaps(self) -> None:
        out = subtract_intervals([iv(0, 10), iv(12, 14)], [iv(1, 2), iv(4, 5), iv(13, 20)])
        self.assertEqual(
            spans(out),
            [(at(0), at(1)), (at(2), at(4)), (at(5), at(10)), (at(12), at(13))],
        )

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], [None])
        with self.assertRaises(TypeError):
            subtract_intervals(7, [iv(1, 2)])


class TestFindGaps(unittest.TestCase):
    def test_empty_input_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), ())

    def test_single_interval_has_no_inner_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2)]), ())

    def test_gaps_between_merged_intervals(self) -> None:
        out = find_gaps([iv(0, 1), iv(2, 3), iv(2.5, 4), iv(6, 7)])
        self.assertEqual(spans(out), [(at(1), at(2)), (at(4), at(6))])

    def test_touching_intervals_have_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(1, 2)]), ())

    def test_window_reports_leading_and_trailing(self) -> None:
        out = find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8))
        self.assertEqual(
            spans(out),
            [(at(0), at(2)), (at(3), at(5)), (at(6), at(8))],
        )

    def test_window_fully_covered(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(2, 5)), ())

    def test_window_with_no_records_is_whole_window(self) -> None:
        self.assertEqual(spans(find_gaps([], window=(at(1), at(4)))), [(at(1), at(4))])

    def test_window_none_means_not_given(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(2, 3)], window=None), find_gaps([iv(0, 1), iv(2, 3)]))

    def test_rejects_bad_window(self) -> None:
        for bad in ("x", 3, [at(0), at(1)], (at(1),)):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    find_gaps([iv(0, 1)], window=bad)
        with self.assertRaises(ValueError):
            find_gaps([iv(0, 1)], window=(at(3), at(1)))


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(2, 4)]), timedelta(hours=3))

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_microsecond_exactness(self) -> None:
        a = Interval(T0, T0 + timedelta(microseconds=1))
        b = Interval(T0 + timedelta(microseconds=2), T0 + timedelta(microseconds=5))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=4))

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([None])
        with self.assertRaises(TypeError):
            total_duration(3)


if __name__ == "__main__":
    unittest.main()
