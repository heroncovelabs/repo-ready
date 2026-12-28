import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_239 import (
    Interval,
    gaps,
    intersect_intervals,
    make_interval,
    merge_intervals,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(ts(start_hour), ts(end_hour))


def spans(intervals) -> list[tuple[int, int]]:
    return [(i.start.hour * 60 + i.start.minute, i.end.hour * 60 + i.end.minute) for i in intervals]


class TestParseTimestamp(unittest.TestCase):
    def test_z_suffix_and_zero_offset(self) -> None:
        expected = datetime(2026, 3, 1, 12, 30, tzinfo=UTC)
        self.assertEqual(parse_timestamp("2026-03-01T12:30:00Z"), expected)
        self.assertEqual(parse_timestamp("2026-03-01T12:30:00+00:00"), expected)

    def test_result_is_utc(self) -> None:
        result = parse_timestamp("2026-03-01T12:30:00+00:00")
        self.assertEqual(result.utcoffset(), timedelta(0))

    def test_datetime_passthrough(self) -> None:
        value = datetime(2026, 3, 1, tzinfo=UTC)
        self.assertEqual(parse_timestamp(value), value)

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            parse_timestamp(datetime(2026, 3, 1))

    def test_rejects_non_utc_offset(self) -> None:
        with self.assertRaises(ValueError):
            parse_timestamp("2026-03-01T12:30:00+02:00")

    def test_rejects_malformed_string(self) -> None:
        for bad in ("", "yesterday", "2026-13-01T00:00:00Z", "2026-03-01"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_timestamp(1735689600)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_make_interval_from_strings(self) -> None:
        built = make_interval("2026-01-01T01:00:00Z", "2026-01-01T03:00:00Z")
        self.assertEqual(built, iv(1, 3))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(5), ts(5))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(6), ts(5))

    def test_rejects_naive_boundary(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), ts(2))

    def test_rejects_non_utc_boundary(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1, tzinfo=plus_two), ts(5))

    def test_rejects_non_datetime_boundary(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01", ts(2))  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = ts(0)  # type: ignore[misc]


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_and_contained(self) -> None:
        result = merge_intervals([iv(1, 4), iv(2, 3), iv(3, 6)])
        self.assertEqual(result, (iv(1, 6),))

    def test_touching_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_disjoint_sorted_output(self) -> None:
        result = merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)])
        self.assertEqual(result, (iv(1, 2), iv(3, 4), iv(5, 6)))

    def test_input_order_does_not_matter(self) -> None:
        items = [iv(1, 3), iv(2, 5), iv(7, 8)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))

    def test_accepts_generator(self) -> None:
        result = merge_intervals(i for i in [iv(1, 2), iv(2, 4)])
        self.assertEqual(result, (iv(1, 4),))

    def test_inputs_not_mutated(self) -> None:
        items = [iv(3, 4), iv(1, 2)]
        merge_intervals(items)
        self.assertEqual(items, [iv(3, 4), iv(1, 2)])

    def test_rejects_non_interval_member(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), (ts(3), ts(4))])  # type: ignore[list-item]


class TestIntersect(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())

    def test_overlap_basic(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 5)], [iv(3, 8)]), (iv(3, 5),))

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals([iv(1, 4), iv(6, 9)], [iv(2, 7)])
        self.assertEqual(result, (iv(2, 4), iv(6, 7)))

    def test_contained(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 10)], [iv(4, 5)]), (iv(4, 5),))


class TestSubtract(unittest.TestCase):
    def test_no_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 4)], []), (iv(1, 4),))

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), ())

    def test_split_in_middle(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 6)], [iv(2, 3)]), (iv(1, 2), iv(3, 6)))

    def test_trim_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 4)], [iv(0, 2)]), (iv(2, 4),))
        self.assertEqual(subtract_intervals([iv(1, 4)], [iv(3, 9)]), (iv(1, 3),))

    def test_touching_cut_removes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(2, 3)]), (iv(1, 2),))

    def test_multiple_cuts(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(1, 2), iv(3, 4), iv(3, 5)])
        self.assertEqual(result, (iv(0, 1), iv(2, 3), iv(5, 10)))

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())


class TestGaps(unittest.TestCase):
    def test_empty_input_has_no_gaps(self) -> None:
        self.assertEqual(gaps([]), ())

    def test_gaps_between_pieces(self) -> None:
        self.assertEqual(gaps([iv(1, 2), iv(4, 5), iv(5, 6), iv(8, 9)]), (iv(2, 4), iv(6, 8)))

    def test_touching_leaves_no_gap(self) -> None:
        self.assertEqual(gaps([iv(1, 2), iv(2, 3)]), ())

    def test_gaps_within_window_include_edges(self) -> None:
        result = gaps([iv(2, 3), iv(5, 6)], within=iv(0, 8))
        self.assertEqual(result, (iv(0, 2), iv(3, 5), iv(6, 8)))

    def test_window_fully_covered(self) -> None:
        self.assertEqual(gaps([iv(0, 10)], within=iv(2, 5)), ())

    def test_window_with_no_coverage(self) -> None:
        self.assertEqual(gaps([], within=iv(2, 5)), (iv(2, 5),))

    def test_rejects_bad_window_type(self) -> None:
        with self.assertRaises(TypeError):
            gaps([iv(1, 2)], within=(ts(0), ts(3)))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]), timedelta(hours=4))

    def test_touching_sums(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(2, 3)]), timedelta(hours=2))


class TestMalformedAndEdgeInputs(unittest.TestCase):
    def test_fractional_seconds_are_kept(self) -> None:
        parsed = parse_timestamp("2026-01-01T00:00:00.500000Z")
        self.assertEqual(parsed.microsecond, 500000)

    def test_make_interval_rejects_reversed_strings(self) -> None:
        with self.assertRaises(ValueError):
            make_interval("2026-01-01T03:00:00Z", "2026-01-01T01:00:00Z")

    def test_intersect_rejects_non_interval_member(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], ["not an interval"])  # type: ignore[list-item]

    def test_gaps_rejects_non_interval_member(self) -> None:
        with self.assertRaises(TypeError):
            gaps([iv(1, 2), None])  # type: ignore[list-item]

    def test_window_partly_outside_coverage(self) -> None:
        result = gaps([iv(0, 3)], within=iv(2, 6))
        self.assertEqual(result, (iv(3, 6),))

    def test_coverage_entirely_outside_window(self) -> None:
        self.assertEqual(gaps([iv(7, 9)], within=iv(1, 4)), (iv(1, 4),))

    def test_subtract_one_cut_spanning_many_pieces(self) -> None:
        result = subtract_intervals([iv(1, 2), iv(3, 4), iv(5, 6)], [iv(0, 10)])
        self.assertEqual(result, ())


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_match(self) -> None:
        items = [iv(5, 9), iv(1, 3), iv(2, 6)]
        self.assertEqual(merge_intervals(items), merge_intervals(items))
        self.assertEqual(spans(merge_intervals(items)), [(60, 540)])


if __name__ == "__main__":
    unittest.main()
