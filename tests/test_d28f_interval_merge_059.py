import unittest
from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_059 import (
    Interval,
    IntervalError,
    IntervalSummary,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_intervals,
    subtract_intervals,
    summarize_intervals,
    total_duration,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 19, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_normalised_utc(self) -> None:
        offset_zero = timezone(timedelta(0), "Z")
        item = Interval(
            datetime(2026, 12, 19, 9, tzinfo=offset_zero),
            datetime(2026, 12, 19, 10, 30, tzinfo=offset_zero),
        )
        self.assertEqual(item.duration, timedelta(hours=1, minutes=30))
        self.assertIs(item.start.tzinfo, timezone.utc)
        self.assertIs(item.end.tzinfo, timezone.utc)

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = at(0)  # type: ignore[misc]

    def test_smallest_interval_is_valid(self) -> None:
        item = Interval(at(1), at(1) + timedelta(microseconds=1))
        self.assertEqual(item.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaisesRegex(IntervalError, "start must be before end"):
            iv(1, 1)
        with self.assertRaisesRegex(IntervalError, "start must be before end"):
            iv(2, 1)

    def test_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaisesRegex(IntervalError, "timezone-aware"):
            Interval(datetime(2026, 1, 1), at(1))
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaisesRegex(IntervalError, "must be in UTC"):
            Interval(at(1), datetime(2026, 12, 19, 5, tzinfo=plus_one))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaisesRegex(IntervalError, "start must be a datetime"):
            Interval("2026-12-19T01:00:00Z", at(2))  # type: ignore[arg-type]
        with self.assertRaisesRegex(IntervalError, "end must be a datetime"):
            Interval(at(1), date(2026, 12, 20))  # type: ignore[arg-type]

    def test_interval_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))


class TestParse(unittest.TestCase):
    def test_parses_iso_strings_and_datetimes(self) -> None:
        self.assertEqual(
            parse_interval({"start": "2026-12-19T01:00:00Z", "end": "2026-12-19T02:00:00+00:00"}),
            iv(1, 2),
        )
        self.assertEqual(parse_interval({"start": at(1), "end": at(2)}), iv(1, 2))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (["start", "end"], "must be a mapping"),
            ({"start": "2026-12-19T01:00:00Z"}, "missing end"),
            ({}, "missing start, end"),
            ({"start": "yesterday", "end": "2026-12-19T02:00:00Z"}, "not an ISO 8601"),
            ({"start": "2026-12-19T01:00:00", "end": "2026-12-19T02:00:00Z"}, "timezone-aware"),
            ({"start": "2026-12-19T01:00:00+02:00", "end": "2026-12-19T02:00:00Z"}, "must be in UTC"),
            ({"start": 1, "end": 2}, "must be a datetime"),
            ({"start": None, "end": "2026-12-19T02:00:00Z"}, "must be a datetime"),
            ({"start": "2026-12-19T02:00:00Z", "end": "2026-12-19T01:00:00Z"}, "before end"),
        ]
        for record, message in cases:
            with self.subTest(record=record):
                with self.assertRaisesRegex(IntervalError, message):
                    parse_interval(record)  # type: ignore[arg-type]

    def test_parse_intervals_reports_index(self) -> None:
        records = [
            {"start": "2026-12-19T01:00:00Z", "end": "2026-12-19T02:00:00Z"},
            {"start": "2026-12-19T03:00:00Z"},
        ]
        with self.assertRaisesRegex(IntervalError, r"^record 1: record is missing end$"):
            parse_intervals(records)

    def test_parse_intervals_empty_and_order_preserved(self) -> None:
        self.assertEqual(parse_intervals([]), [])
        records = [
            {"start": "2026-12-19T05:00:00Z", "end": "2026-12-19T06:00:00Z"},
            {"start": "2026-12-19T01:00:00Z", "end": "2026-12-19T02:00:00Z"},
        ]
        self.assertEqual(parse_intervals(records), [iv(5, 6), iv(1, 2)])


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_merges_overlapping_touching_and_contained(self) -> None:
        items = [iv(8, 9), iv(1, 3), iv(2, 4), iv(4, 5), iv(10, 12), iv(10, 11)]
        self.assertEqual(merge_intervals(items), [iv(1, 5), iv(8, 9), iv(10, 12)])

    def test_keeps_separate_intervals_one_microsecond_apart(self) -> None:
        later = Interval(at(2) + timedelta(microseconds=1), at(3))
        self.assertEqual(merge_intervals([later, iv(1, 2)]), [iv(1, 2), later])

    def test_deterministic_regardless_of_order(self) -> None:
        items = [iv(5, 7), iv(1, 2), iv(6, 9), iv(2, 3), iv(1, 2)]
        expected = [iv(1, 3), iv(5, 9)]
        self.assertEqual(merge_intervals(items), expected)
        self.assertEqual(merge_intervals(reversed(items)), expected)

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(h, h + 1) for h in (3, 1, 2)), [iv(1, 4)])

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaisesRegex(IntervalError, "item 1 must be an Interval, got dict"):
            merge_intervals([iv(1, 2), {"start": at(1), "end": at(2)}])  # type: ignore[list-item]


class TestIntersect(unittest.TestCase):
    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])

    def test_overlaps(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9), iv(10, 11), iv(13, 14)]
        self.assertEqual(intersect_intervals(left, right), [iv(3, 5), iv(8, 9), iv(10, 11)])

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_is_symmetric_and_merges_inputs(self) -> None:
        left = [iv(4, 6), iv(1, 3), iv(2, 5)]
        right = [iv(0, 2), iv(5, 7)]
        self.assertEqual(intersect_intervals(left, right), [iv(1, 2), iv(5, 6)])
        self.assertEqual(intersect_intervals(right, left), [iv(1, 2), iv(5, 6)])

    def test_rejects_invalid_items(self) -> None:
        with self.assertRaises(IntervalError):
            intersect_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_empty_sides(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])
        self.assertEqual(subtract_intervals([iv(2, 3), iv(1, 2)], []), [iv(1, 3)])

    def test_splits_and_trims(self) -> None:
        base = [iv(1, 10), iv(12, 14)]
        removed = [iv(0, 2), iv(4, 5), iv(9, 13)]
        self.assertEqual(subtract_intervals(base, removed), [iv(2, 4), iv(5, 9), iv(13, 14)])

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(1, 5)]), [])
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(2, 4)]), [])

    def test_touching_cut_leaves_base_untouched(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2), iv(4, 6)]), [iv(2, 4)])

    def test_rejects_invalid_items(self) -> None:
        with self.assertRaises(IntervalError):
            subtract_intervals(["01:00-02:00"], [])  # type: ignore[list-item]


class TestGapsAndTotals(unittest.TestCase):
    def test_gaps_between_intervals(self) -> None:
        items = [iv(6, 8), iv(1, 2), iv(2, 3), iv(4, 5)]
        self.assertEqual(find_gaps(items), [iv(3, 4), iv(5, 6)])

    def test_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(find_gaps([iv(1, 2)]), [])
        self.assertEqual(find_gaps([iv(1, 2), iv(2, 3)]), [])

    def test_gaps_within_window(self) -> None:
        items = [iv(2, 3), iv(5, 6), iv(9, 11)]
        self.assertEqual(find_gaps(items, iv(1, 10)), [iv(1, 2), iv(3, 5), iv(6, 9)])
        self.assertEqual(find_gaps([], iv(1, 10)), [iv(1, 10)])
        self.assertEqual(find_gaps([iv(0, 12)], iv(1, 10)), [])

    def test_exact_microsecond_gap(self) -> None:
        later = Interval(at(2) + timedelta(microseconds=1), at(3))
        gaps = find_gaps([iv(1, 2), later])
        self.assertEqual(gaps, [Interval(at(2), at(2) + timedelta(microseconds=1))])

    def test_rejects_invalid_window(self) -> None:
        with self.assertRaisesRegex(IntervalError, "window must be an Interval"):
            find_gaps([iv(1, 2)], (at(0), at(3)))  # type: ignore[arg-type]

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))
        items = [iv(1, 3), iv(2, 4), Interval(at(6), at(6, 30))]
        self.assertEqual(total_duration(items), timedelta(hours=3, minutes=30))

    def test_summarize(self) -> None:
        items = [iv(5, 6), iv(1, 3), iv(2, 4)]
        self.assertEqual(
            summarize_intervals(items),
            IntervalSummary(
                merged=(iv(1, 4), iv(5, 6)),
                gaps=(iv(4, 5),),
                covered=timedelta(hours=4),
                uncovered=timedelta(hours=1),
            ),
        )

    def test_summarize_empty(self) -> None:
        self.assertEqual(
            summarize_intervals([]),
            IntervalSummary(merged=(), gaps=(), covered=timedelta(0), uncovered=timedelta(0)),
        )


if __name__ == "__main__":
    unittest.main()
