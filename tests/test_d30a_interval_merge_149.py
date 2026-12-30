import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_149 import (
    Interval,
    IntervalError,
    MergeReport,
    gaps,
    intersect,
    interval_from_record,
    merge,
    parse_timestamp,
    subtract,
    summarize,
    total_duration,
)

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def at(hours: float) -> datetime:
    return BASE + timedelta(hours=hours)


def iv(start: float, end: float) -> Interval:
    return Interval(at(start), at(end))


class TestParseTimestamp(unittest.TestCase):
    def test_valid_forms(self) -> None:
        self.assertEqual(parse_timestamp("2024-01-01T00:00:00Z"), BASE)
        self.assertEqual(
            parse_timestamp("2024-02-29T23:59:59.5Z"),
            datetime(2024, 2, 29, 23, 59, 59, 500000, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_timestamp("0001-01-01T00:00:00.000001Z"),
            datetime(1, 1, 1, 0, 0, 0, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )

    def test_result_is_utc(self) -> None:
        self.assertIs(parse_timestamp("2024-01-01T00:00:00Z").tzinfo, timezone.utc)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "2024-01-01",
            "2024-01-01T00:00:00",
            "2024-01-01T00:00:00Z\n",
            " 2024-01-01T00:00:00Z",
            "2024-01-01 00:00:00Z",
            "2024-01-01T00:00:00+00:00",
            "2024-01-01T00:00:00z",
            "2024-1-01T00:00:00Z",
            "2024-01-01T00:00:00.Z",
            "2024-01-01T00:00:00.1234567Z",
            "２０２４-01-01T00:00:00Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_out_of_range_fields(self) -> None:
        bad = [
            "0000-01-01T00:00:00Z",
            "2024-00-01T00:00:00Z",
            "2024-13-01T00:00:00Z",
            "2024-01-00T00:00:00Z",
            "2024-01-32T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2024-01-01T24:00:00Z",
            "2024-01-01T00:60:00Z",
            "2024-01-01T00:00:60Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 0, b"2024-01-01T00:00:00Z", BASE):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(0, 2.5).duration, timedelta(hours=2, minutes=30))

    def test_normalizes_zero_offset_timezone(self) -> None:
        other_utc = timezone(timedelta(0), "Zulu")
        item = Interval(BASE.replace(tzinfo=other_utc), at(1))
        self.assertIs(item.start.tzinfo, timezone.utc)
        self.assertEqual(item, iv(0, 1))

    def test_minimal_interval(self) -> None:
        item = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(item.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(BASE, BASE)
        with self.assertRaises(IntervalError):
            iv(2, 1)

    def test_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(datetime(2024, 1, 1), at(1))
        with self.assertRaises(IntervalError):
            Interval(BASE, datetime(2024, 1, 2))
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(IntervalError):
            Interval(datetime(2024, 1, 1, 5, tzinfo=plus_one), at(10))

    def test_rejects_non_datetime(self) -> None:
        for value in ("2024-01-01T00:00:00Z", 0, None, BASE.date(), True):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                Interval(value, at(1))  # type: ignore[arg-type]

    def test_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            iv(0, 1).start = at(5)  # type: ignore[misc]


class TestIntervalFromRecord(unittest.TestCase):
    def test_strings_and_datetimes(self) -> None:
        self.assertEqual(
            interval_from_record({"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"}),
            iv(0, 1),
        )
        self.assertEqual(interval_from_record({"start": at(0), "end": "2024-01-01T02:00:00Z"}), iv(0, 2))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            {},
            {"start": "2024-01-01T00:00:00Z"},
            {"end": "2024-01-01T00:00:00Z"},
            {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z", "note": "x"},
            {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T00:00:00Z"},
            {"start": "2024-01-01T02:00:00Z", "end": "2024-01-01T01:00:00Z"},
            {"start": "2024-01-01T00:00:00Z", "end": "not a time"},
            {"start": "", "end": "2024-01-01T01:00:00Z"},
            {"start": None, "end": "2024-01-01T01:00:00Z"},
            {"start": 0, "end": 3600},
            {"start": datetime(2024, 1, 1), "end": "2024-01-01T01:00:00Z"},
            {1: "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                interval_from_record(record)  # type: ignore[arg-type]

    def test_rejects_non_mapping(self) -> None:
        for value in (None, [], [("start", "x"), ("end", "y")], "start"):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                interval_from_record(value)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge([]), [])
        self.assertEqual(merge(iter(())), [])

    def test_overlapping_adjacent_and_disjoint(self) -> None:
        result = merge([iv(5, 6), iv(0, 2), iv(1, 3), iv(3, 4), iv(8, 9)])
        self.assertEqual(result, [iv(0, 4), iv(5, 6), iv(8, 9)])

    def test_contained_and_duplicate(self) -> None:
        self.assertEqual(merge([iv(0, 10), iv(2, 3), iv(0, 10)]), [iv(0, 10)])

    def test_order_independent(self) -> None:
        items = [iv(4, 5), iv(0, 1), iv(0.5, 2), iv(7, 8), iv(5, 6)]
        expected = merge(items)
        self.assertEqual(merge(reversed(items)), expected)
        self.assertEqual(merge(sorted(items, key=lambda item: item.end)), expected)
        self.assertEqual(expected, [iv(0, 2), iv(4, 6), iv(7, 8)])

    def test_microsecond_gap_is_preserved(self) -> None:
        tick = timedelta(microseconds=1)
        result = merge([Interval(at(0), at(1)), Interval(at(1) + tick, at(2))])
        self.assertEqual(len(result), 2)

    def test_rejects_invalid_items(self) -> None:
        for items in ([iv(0, 1), (at(1), at(2))], [None], [{"start": at(0), "end": at(1)}]):
            with self.subTest(items=items), self.assertRaises(IntervalError):
                merge(items)  # type: ignore[arg-type]

    def test_rejects_non_iterable_containers(self) -> None:
        for value in (None, iv(0, 1), "abc", b"abc", {"start": at(0), "end": at(1)}):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                merge(value)  # type: ignore[arg-type]


class TestGaps(unittest.TestCase):
    def test_empty_and_single(self) -> None:
        self.assertEqual(gaps([]), [])
        self.assertEqual(gaps([iv(0, 1)]), [])

    def test_exact_gaps(self) -> None:
        self.assertEqual(gaps([iv(6, 7), iv(0, 2), iv(1, 3), iv(3, 4)]), [iv(4, 6)])
        self.assertEqual(gaps([iv(0, 1), iv(2, 3), iv(5, 6)]), [iv(1, 2), iv(3, 5)])

    def test_microsecond_gap(self) -> None:
        tick = timedelta(microseconds=1)
        self.assertEqual(
            gaps([Interval(at(0), at(1)), Interval(at(1) + tick, at(2))]),
            [Interval(at(1), at(1) + tick)],
        )


class TestIntersect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect([], []), [])
        self.assertEqual(intersect([iv(0, 1)], []), [])
        self.assertEqual(intersect([], [iv(0, 1)]), [])

    def test_overlaps(self) -> None:
        left = [iv(0, 4), iv(6, 10)]
        right = [iv(2, 7), iv(9, 12)]
        self.assertEqual(intersect(left, right), [iv(2, 4), iv(6, 7), iv(9, 10)])
        self.assertEqual(intersect(right, left), intersect(left, right))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect([iv(0, 1)], [iv(1, 2)]), [])

    def test_unsorted_overlapping_inputs(self) -> None:
        self.assertEqual(intersect([iv(3, 5), iv(0, 4)], [iv(2, 3), iv(1, 2)]), [iv(1, 3)])

    def test_containment(self) -> None:
        self.assertEqual(intersect([iv(0, 10)], [iv(2, 3), iv(5, 6)]), [iv(2, 3), iv(5, 6)])

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(IntervalError):
            intersect([iv(0, 1)], [None])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract([], []), [])
        self.assertEqual(subtract([], [iv(0, 1)]), [])
        self.assertEqual(subtract([iv(1, 1.5)], []), [iv(1, 1.5)])

    def test_middle_cut(self) -> None:
        self.assertEqual(subtract([iv(0, 10)], [iv(2, 3), iv(5, 7)]), [iv(0, 2), iv(3, 5), iv(7, 10)])

    def test_edge_cuts(self) -> None:
        self.assertEqual(subtract([iv(0, 10)], [iv(0, 2)]), [iv(2, 10)])
        self.assertEqual(subtract([iv(0, 10)], [iv(8, 12)]), [iv(0, 8)])
        self.assertEqual(subtract([iv(0, 10)], [iv(-1, 11)]), [])
        self.assertEqual(subtract([iv(0, 10)], [iv(0, 10)]), [])

    def test_touching_cut_removes_nothing(self) -> None:
        self.assertEqual(subtract([iv(1, 2)], [iv(0, 1), iv(2, 3)]), [iv(1, 2)])

    def test_cut_spanning_multiple_bases(self) -> None:
        base = [iv(0, 2), iv(3, 5), iv(6, 8)]
        self.assertEqual(subtract(base, [iv(1, 7)]), [iv(0, 1), iv(7, 8)])

    def test_unsorted_inputs(self) -> None:
        self.assertEqual(
            subtract([iv(6, 9), iv(0, 4), iv(3, 5)], [iv(7, 8), iv(1, 2)]),
            [iv(0, 1), iv(2, 5), iv(6, 7), iv(8, 9)],
        )

    def test_subtract_and_intersect_partition_base(self) -> None:
        base = [iv(0, 4), iv(6, 10)]
        other = [iv(2, 7), iv(9, 12)]
        self.assertEqual(
            total_duration(subtract(base, other)) + total_duration(intersect(base, other)),
            total_duration(base),
        )
        self.assertEqual(merge(subtract(base, other) + intersect(base, other)), merge(base))

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(IntervalError):
            subtract([(at(0), at(1))], [])  # type: ignore[list-item]


class TestTotals(unittest.TestCase):
    def test_total_duration(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))
        self.assertEqual(total_duration([iv(0, 2), iv(1, 3), iv(5, 6)]), timedelta(hours=4))

    def test_summarize(self) -> None:
        report = summarize([iv(5, 6), iv(0, 2), iv(1, 3)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(0, 3), iv(5, 6)),
                gaps=(iv(3, 5),),
                covered=timedelta(hours=4),
                uncovered=timedelta(hours=2),
            ),
        )

    def test_summarize_empty(self) -> None:
        self.assertEqual(summarize([]), MergeReport((), (), timedelta(0), timedelta(0)))

    def test_summarize_rejects_invalid(self) -> None:
        with self.assertRaises(IntervalError):
            summarize([iv(0, 1), "2024-01-01T00:00:00Z"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
