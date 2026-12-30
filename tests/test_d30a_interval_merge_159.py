import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_159 import (
    Interval,
    IntervalError,
    MergeResult,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 30, hour, minute, tzinfo=timezone.utc)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(at(start_hour), at(end_hour))


class TestParseTimestamp(unittest.TestCase):
    def test_parses_whole_seconds(self) -> None:
        self.assertEqual(
            parse_timestamp("2026-12-30T08:15:30Z"),
            datetime(2026, 12, 30, 8, 15, 30, tzinfo=timezone.utc),
        )

    def test_parses_fraction_padded_to_microseconds(self) -> None:
        self.assertEqual(parse_timestamp("2026-12-30T00:00:00.5Z").microsecond, 500000)
        self.assertEqual(parse_timestamp("2026-12-30T00:00:00.000001Z").microsecond, 1)

    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(parse_timestamp("0001-01-01T00:00:00Z").year, 1)
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(parse_timestamp("2028-02-29T00:00:00Z").day, 29)

    def test_rejects_malformed_strings(self) -> None:
        bad = [
            "",
            "2026-12-30",
            "2026-12-30T08:15:30",
            "2026-12-30T08:15:30+00:00",
            "2026-12-30T08:15:30z",
            "2026-12-30 08:15:30Z",
            "2026-12-30T08:15:30Z\n",
            " 2026-12-30T08:15:30Z",
            "2026-12-30T08:15:30.Z",
            "2026-12-30T08:15:30.1234567Z",
            "2026-12-30T8:15:30Z",
            "26-12-30T08:15:30Z",
            "2026-12-30T08:15Z",
            "２０２６-12-30T08:15:30Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_out_of_range_fields(self) -> None:
        bad = [
            "0000-01-01T00:00:00Z",
            "2026-00-10T00:00:00Z",
            "2026-13-10T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-04-31T00:00:00Z",
            "2026-12-00T00:00:00Z",
            "2026-12-30T24:00:00Z",
            "2026-12-30T00:60:00Z",
            "2026-12-30T00:00:60Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 0, b"2026-12-30T00:00:00Z", at(1)):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = iv(1, 3)
        self.assertEqual(interval.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            interval.start = at(0)  # type: ignore[misc]

    def test_normalizes_zero_offset_timezone(self) -> None:
        zero = timezone(timedelta(0), "Z0")
        interval = Interval(at(1).replace(tzinfo=zero), at(2).replace(tzinfo=zero))
        self.assertIs(interval.start.tzinfo, timezone.utc)
        self.assertEqual(interval, iv(1, 2))

    def test_rejects_empty_or_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(at(1), at(1))
        with self.assertRaises(IntervalError):
            Interval(at(2), at(1))

    def test_rejects_naive_non_utc_and_wrong_types(self) -> None:
        cases = [
            (datetime(2026, 12, 30, 1), at(2)),
            (at(1), datetime(2026, 12, 30, 2)),
            (at(1), at(3).astimezone(timezone(timedelta(hours=1)))),
            ("2026-12-30T01:00:00Z", at(2)),
            (at(1).date(), at(2)),
            (at(1), 1767060000),
        ]
        for start, end in cases:
            with self.subTest(start=start, end=end), self.assertRaises(IntervalError):
                Interval(start, end)  # type: ignore[arg-type]

    def test_interval_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))


class TestParseInterval(unittest.TestCase):
    def test_parses_strings_and_datetimes(self) -> None:
        self.assertEqual(
            parse_interval({"start": "2026-12-30T01:00:00Z", "end": "2026-12-30T02:00:00Z"}),
            iv(1, 2),
        )
        self.assertEqual(parse_interval({"start": at(1), "end": "2026-12-30T02:00:00Z"}), iv(1, 2))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "start,end",
            ("2026-12-30T01:00:00Z", "2026-12-30T02:00:00Z"),
            {},
            {"start": "2026-12-30T01:00:00Z"},
            {"end": "2026-12-30T02:00:00Z"},
            {"start": "2026-12-30T01:00:00Z", "end": "2026-12-30T02:00:00Z", "note": "x"},
            {"start": "2026-12-30T01:00:00Z", "end": ""},
            {"start": None, "end": "2026-12-30T02:00:00Z"},
            {"start": True, "end": "2026-12-30T02:00:00Z"},
            {"start": "2026-12-30T02:00:00Z", "end": "2026-12-30T01:00:00Z"},
            {"start": "2026-12-30T01:00:00Z", "end": "2026-12-30T01:00:00Z"},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                parse_interval(record)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(
            merge_intervals([]),
            MergeResult(merged=(), gaps=(), covered=timedelta(0), gap_total=timedelta(0)),
        )
        self.assertEqual(find_gaps([]), ())
        self.assertEqual(total_duration([]), timedelta(0))

    def test_single_interval(self) -> None:
        result = merge_intervals([iv(1, 2)])
        self.assertEqual(result.merged, (iv(1, 2),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.covered, timedelta(hours=1))

    def test_merges_overlaps_and_reports_gaps(self) -> None:
        result = merge_intervals([iv(5, 7), iv(1, 3), iv(2, 4), iv(10, 11), iv(6, 7)])
        self.assertEqual(result.merged, (iv(1, 4), iv(5, 7), iv(10, 11)))
        self.assertEqual(result.gaps, (iv(4, 5), iv(7, 10)))
        self.assertEqual(result.covered, timedelta(hours=6))
        self.assertEqual(result.gap_total, timedelta(hours=4))

    def test_touching_intervals_merge_without_gap(self) -> None:
        result = merge_intervals([iv(1, 2), iv(2, 3)])
        self.assertEqual(result.merged, (iv(1, 3),))
        self.assertEqual(result.gaps, ())

    def test_contained_and_duplicate_intervals(self) -> None:
        result = merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10), iv(4, 5)])
        self.assertEqual(result.merged, (iv(1, 10),))
        self.assertEqual(result.covered, timedelta(hours=9))

    def test_exact_microsecond_gap(self) -> None:
        a = Interval(at(1), parse_timestamp("2026-12-30T02:00:00Z"))
        b = Interval(parse_timestamp("2026-12-30T02:00:00.000001Z"), at(3))
        result = merge_intervals([b, a])
        self.assertEqual(result.gap_total, timedelta(microseconds=1))
        self.assertEqual(len(result.merged), 2)

    def test_order_independent(self) -> None:
        items = [iv(8, 9), iv(1, 2), iv(3, 5), iv(4, 6), iv(2, 3)]
        expected = merge_intervals(items)
        self.assertEqual(merge_intervals(reversed(items)), expected)
        self.assertEqual(merge_intervals(iter(sorted(items))), expected)
        self.assertEqual(expected.merged, (iv(1, 6), iv(8, 9)))

    def test_does_not_mutate_input(self) -> None:
        items = [iv(3, 4), iv(1, 2)]
        merge_intervals(items)
        self.assertEqual(items, [iv(3, 4), iv(1, 2)])

    def test_helpers_match_merge(self) -> None:
        items = [iv(1, 2), iv(4, 6), iv(5, 8)]
        self.assertEqual(find_gaps(items), (iv(2, 4),))
        self.assertEqual(total_duration(items), timedelta(hours=5))

    def test_rejects_invalid_collections(self) -> None:
        bad = [None, "abc", {"start": at(1), "end": at(2)}, [iv(1, 2), (at(3), at(4))], [None]]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(IntervalError):
                merge_intervals(value)  # type: ignore[arg-type]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())

    def test_overlapping_sets(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9), iv(10, 11), iv(13, 14)]
        self.assertEqual(intersect_intervals(left, right), (iv(3, 5), iv(8, 9), iv(10, 11)))

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_unmerged_inputs_and_symmetry(self) -> None:
        left = [iv(4, 6), iv(1, 3), iv(2, 5)]
        right = [iv(0, 2), iv(5, 7)]
        self.assertEqual(intersect_intervals(left, right), (iv(1, 2), iv(5, 6)))
        self.assertEqual(intersect_intervals(right, left), (iv(1, 2), iv(5, 6)))

    def test_rejects_invalid_items(self) -> None:
        with self.assertRaises(IntervalError):
            intersect_intervals([iv(1, 2)], ["2026-12-30T01:00:00Z"])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_sides(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([iv(2, 3)], []), (iv(2, 3),))

    def test_cuts_holes_and_edges(self) -> None:
        result = subtract_intervals([iv(1, 10)], [iv(0, 2), iv(4, 5), iv(9, 12)])
        self.assertEqual(result, (iv(2, 4), iv(5, 9)))

    def test_full_removal_and_touching_cut(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(1, 5)]), ())
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(4, 5), iv(0, 2)]), (iv(2, 4),))

    def test_cut_spanning_multiple_bases(self) -> None:
        result = subtract_intervals([iv(1, 3), iv(5, 8), iv(10, 12)], [iv(2, 6), iv(7, 11)])
        self.assertEqual(result, (iv(1, 2), iv(6, 7), iv(11, 12)))

    def test_overlapping_inputs_are_merged_first(self) -> None:
        result = subtract_intervals([iv(1, 4), iv(3, 6)], [iv(2, 3), iv(2, 3)])
        self.assertEqual(result, (iv(1, 2), iv(3, 6)))

    def test_durations_add_up(self) -> None:
        base = [iv(0, 10), iv(12, 20)]
        cuts = [iv(3, 13), iv(15, 16)]
        kept = subtract_intervals(base, cuts)
        removed = intersect_intervals(base, cuts)
        self.assertEqual(total_duration(kept) + total_duration(removed), total_duration(base))

    def test_rejects_invalid_collections(self) -> None:
        with self.assertRaises(IntervalError):
            subtract_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            subtract_intervals([iv(1, 2)], [iv(1, 2), 5])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
