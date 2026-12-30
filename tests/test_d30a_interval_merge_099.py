import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_099 import (
    Interval,
    as_interval,
    gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def dt(hour: int, minute: int = 0, day: int = 1) -> datetime:
    return datetime(2026, 1, day, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    """Interval from whole hours on 2026-01-01."""
    return Interval(dt(a), dt(b))


def spans(parts) -> list[tuple[int, int]]:
    return [(p.start.hour, p.end.hour) for p in parts]


class TestInterval(unittest.TestCase):
    def test_valid_interval_keeps_bounds(self) -> None:
        i = iv(1, 3)
        self.assertEqual(i.start, dt(1))
        self.assertEqual(i.end, dt(3))
        self.assertEqual(i.duration, timedelta(hours=2))

    def test_iso_strings_are_parsed_and_normalised_to_utc(self) -> None:
        i = Interval("2026-01-01T02:00:00+02:00", "2026-01-01T05:00:00Z")
        self.assertEqual(i.start, dt(0))
        self.assertEqual(i.start.utcoffset(), timedelta(0))
        self.assertEqual(i.end, dt(5))

    def test_aware_non_utc_datetime_is_converted(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        i = Interval(datetime(2026, 1, 1, 9, tzinfo=plus_one), dt(9))
        self.assertEqual(i.start, dt(8))
        self.assertEqual(i.duration, timedelta(hours=1))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = dt(0)  # type: ignore[misc]

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(dt(1), dt(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(dt(2), dt(1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), dt(2))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(dt(1), datetime(2026, 1, 1, 2))

    def test_rejects_unparsable_string(self) -> None:
        with self.assertRaises(ValueError):
            Interval("yesterday", dt(2))

    def test_rejects_naive_string(self) -> None:
        with self.assertRaises(ValueError):
            Interval("2026-01-01T01:00:00", dt(2))

    def test_rejects_wrong_type_bound(self) -> None:
        with self.assertRaises(TypeError):
            Interval(1767225600, dt(2))  # epoch int is not a timestamp
        with self.assertRaises(TypeError):
            Interval(dt(1), None)

    def test_rejects_date_without_time(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2026, 1, 1), dt(2))

    def test_rejects_out_of_range_instant(self) -> None:
        low = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaises(ValueError):
            Interval(low, dt(2))


class TestAsInterval(unittest.TestCase):
    def test_pair_tuple_and_list_are_accepted(self) -> None:
        self.assertEqual(as_interval((dt(1), dt(2))), iv(1, 2))
        self.assertEqual(as_interval([dt(1), dt(2)]), iv(1, 2))

    def test_interval_passes_through(self) -> None:
        i = iv(1, 2)
        self.assertIs(as_interval(i), i)

    def test_wrong_pair_length_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            as_interval((dt(1),))
        with self.assertRaises(ValueError):
            as_interval((dt(1), dt(2), dt(3)))

    def test_non_record_is_type_error(self) -> None:
        for bad in (None, 5, "ab", {"start": dt(1), "end": dt(2)}, {dt(1)}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    as_interval(bad)


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())
        self.assertEqual(merge_intervals(iter([])), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_are_joined(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 4), iv(3, 6)])), [(1, 6)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 10), iv(3, 4)])), [(1, 10)])

    def test_touching_half_open_intervals_are_joined(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_disjoint_stay_separate_and_sorted(self) -> None:
        self.assertEqual(
            spans(merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)])),
            [(1, 2), (3, 4), (5, 6)],
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(1, 2)])), [(1, 2)])

    def test_accepts_pairs_and_mixed_records(self) -> None:
        self.assertEqual(
            spans(merge_intervals([(dt(1), dt(3)), iv(2, 5)])), [(1, 5)]
        )

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        a = [iv(7, 8), iv(1, 3), iv(2, 4), iv(9, 10)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))

    def test_does_not_mutate_input(self) -> None:
        data = [iv(3, 4), iv(1, 2)]
        merge_intervals(data)
        self.assertEqual(data, [iv(3, 4), iv(1, 2)])

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")

    def test_rejects_bytes_and_mapping_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(b"ab")
        with self.assertRaises(TypeError):
            merge_intervals({"a": iv(1, 2)})

    def test_rejects_none_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)

    def test_rejects_non_iterable_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(42)

    def test_rejects_malformed_record_anywhere_in_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), None])
        with self.assertRaises(ValueError):
            merge_intervals([iv(1, 2), (dt(1),)])
        with self.assertRaises(ValueError):
            merge_intervals([iv(1, 2), (dt(5), dt(4))])

    def test_rejects_nested_list_record_cleanly(self) -> None:
        # A record whose bounds are lists must fail with TypeError, not hash or compare them.
        with self.assertRaises(TypeError):
            merge_intervals([[[1, 2], [3]]])


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 5)], [iv(3, 8)])), [(3, 5)])

    def test_no_overlap_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(3, 4)]), ())

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_empty_operand_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_multiple_pieces(self) -> None:
        a = [iv(1, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(2, 4), (6, 7), (9, 10)])

    def test_is_symmetric(self) -> None:
        a = [iv(1, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(
            spans(intersect_intervals([iv(1, 3), iv(2, 5)], [iv(0, 9)])), [(1, 5)]
        )

    def test_contained_operand(self) -> None:
        self.assertEqual(
            spans(intersect_intervals([iv(0, 10)], [iv(2, 3), iv(4, 5)])),
            [(2, 3), (4, 5)],
        )

    def test_rejects_bad_first_operand(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])

    def test_rejects_bad_second_operand_record(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [5])
        with self.assertRaises(ValueError):
            intersect_intervals([iv(1, 2)], [(dt(3), dt(3))])


class TestSubtractIntervals(unittest.TestCase):
    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(
            spans(subtract_intervals([iv(1, 10)], [iv(3, 5)])), [(1, 3), (5, 10)]
        )

    def test_subtract_from_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())

    def test_subtract_nothing(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 3)], [])), [(1, 3)])

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(1, 5)]), ())

    def test_exact_match_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(2, 4)]), ())

    def test_touching_subtrahend_leaves_original(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 3)], [iv(3, 5)])), [(1, 3)])
        self.assertEqual(spans(subtract_intervals([iv(3, 5)], [iv(1, 3)])), [(3, 5)])

    def test_trims_start_and_end(self) -> None:
        self.assertEqual(
            spans(subtract_intervals([iv(1, 5)], [iv(0, 2), iv(4, 9)])), [(2, 4)]
        )

    def test_multiple_minuend_parts_and_holes(self) -> None:
        a = [iv(0, 4), iv(6, 9)]
        b = [iv(1, 2), iv(3, 7)]
        self.assertEqual(spans(subtract_intervals(a, b)), [(0, 1), (2, 3), (7, 9)])

    def test_result_plus_intersection_equals_minuend_duration(self) -> None:
        a = [iv(0, 10), iv(12, 20)]
        b = [iv(5, 13), iv(18, 23)]
        left = total_duration(subtract_intervals(a, b))
        common = total_duration(intersect_intervals(a, b))
        self.assertEqual(left + common, total_duration(a))

    def test_rejects_bad_minuend(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals("ab", [iv(1, 2)])

    def test_rejects_bad_subtrahend_record(self) -> None:
        with self.assertRaises(ValueError):
            subtract_intervals([iv(1, 2)], [(dt(2), dt(1))])


class TestGaps(unittest.TestCase):
    def test_empty_input_without_window(self) -> None:
        self.assertEqual(gaps([]), ())

    def test_empty_input_with_window_is_whole_window(self) -> None:
        self.assertEqual(spans(gaps([], iv(1, 4))), [(1, 4)])

    def test_single_interval_has_no_internal_gap(self) -> None:
        self.assertEqual(gaps([iv(1, 2)]), ())

    def test_gaps_between_consecutive_parts(self) -> None:
        self.assertEqual(
            spans(gaps([iv(1, 2), iv(4, 5), iv(9, 10)])), [(2, 4), (5, 9)]
        )

    def test_overlaps_do_not_create_gaps(self) -> None:
        self.assertEqual(spans(gaps([iv(1, 3), iv(2, 5), iv(8, 9)])), [(5, 8)])

    def test_touching_intervals_have_no_gap(self) -> None:
        self.assertEqual(gaps([iv(1, 2), iv(2, 3)]), ())

    def test_gap_bounds_are_exact_to_the_microsecond(self) -> None:
        a = Interval(dt(1), datetime(2026, 1, 1, 2, 0, 0, 1, tzinfo=UTC))
        b = Interval(datetime(2026, 1, 1, 2, 0, 0, 500, tzinfo=UTC), dt(3))
        (gap,) = gaps([a, b])
        self.assertEqual(gap.start, a.end)
        self.assertEqual(gap.end, b.start)
        self.assertEqual(gap.duration, timedelta(microseconds=499))

    def test_window_reports_leading_internal_and_trailing_gaps(self) -> None:
        self.assertEqual(
            spans(gaps([iv(2, 3), iv(5, 6)], iv(0, 8))),
            [(0, 2), (3, 5), (6, 8)],
        )

    def test_window_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(gaps([iv(0, 8)], iv(2, 4)), ())

    def test_intervals_outside_window_do_not_leak(self) -> None:
        self.assertEqual(spans(gaps([iv(0, 1), iv(9, 10)], iv(2, 4))), [(2, 4)])

    def test_window_none_means_no_window(self) -> None:
        self.assertEqual(gaps([iv(1, 2), iv(3, 4)], None), gaps([iv(1, 2), iv(3, 4)]))

    def test_window_as_pair(self) -> None:
        self.assertEqual(spans(gaps([iv(2, 3)], (dt(0), dt(4)))), [(0, 2), (3, 4)])

    def test_rejects_empty_string_window_instead_of_treating_as_none(self) -> None:
        with self.assertRaises(TypeError):
            gaps([iv(1, 2)], "")

    def test_rejects_wrong_type_window(self) -> None:
        for bad in (0, False, {}, b""):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    gaps([iv(1, 2)], bad)

    def test_rejects_empty_list_window_as_wrong_length(self) -> None:
        with self.assertRaises(ValueError):
            gaps([iv(1, 2)], [])

    def test_rejects_reversed_window(self) -> None:
        with self.assertRaises(ValueError):
            gaps([iv(1, 2)], (dt(5), dt(4)))

    def test_rejects_malformed_interval_input(self) -> None:
        with self.assertRaises(TypeError):
            gaps(None)


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(5, 8)]), timedelta(hours=4))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 5), iv(3, 8)]), timedelta(hours=8))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_microsecond_precision(self) -> None:
        a = Interval(dt(0), datetime(2026, 1, 1, 0, 0, 0, 3, tzinfo=UTC))
        self.assertEqual(total_duration([a]), timedelta(microseconds=3))

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(1, 2), 3])
        with self.assertRaises(TypeError):
            total_duration(["2026-01-01T00:00:00"])


if __name__ == "__main__":
    unittest.main()
