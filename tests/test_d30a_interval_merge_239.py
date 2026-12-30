import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_239 import (
    Interval,
    MergeReport,
    gaps,
    intersect,
    merge,
    parse_interval,
    parse_intervals,
    parse_timestamp,
    subtract,
    summarize,
    total_duration,
)


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(ts(start), ts(end))


class TestInterval(unittest.TestCase):
    def test_valid_interval_and_duration(self) -> None:
        interval = iv(1, 3)
        self.assertEqual(interval.duration, timedelta(hours=2))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = ts(0)  # type: ignore[misc]

    def test_normalises_zero_offset_tzinfo(self) -> None:
        zero = timezone(timedelta(0), "zero")
        interval = Interval(
            datetime(2026, 1, 1, 1, tzinfo=zero), datetime(2026, 1, 1, 2, tzinfo=zero)
        )
        self.assertIs(interval.start.tzinfo, timezone.utc)
        self.assertEqual(interval, iv(1, 2))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(1), ts(1))
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(1))

    def test_rejects_naive_and_non_utc(self) -> None:
        naive = datetime(2026, 1, 1, 1)
        plus_one = datetime(2026, 1, 1, 3, tzinfo=timezone(timedelta(hours=1)))
        with self.assertRaises(ValueError):
            Interval(naive, ts(2))
        with self.assertRaises(ValueError):
            Interval(ts(1), naive)
        with self.assertRaises(ValueError):
            Interval(ts(1), plus_one)

    def test_rejects_non_datetime(self) -> None:
        for bad in ("2026-01-01T00:00:00Z", 0, None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, ts(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(ts(1), bad)  # type: ignore[arg-type]


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        self.assertEqual(parse_timestamp("2026-01-01T05:00:00Z"), ts(5))
        self.assertEqual(parse_timestamp("2026-01-01T05:00:00+00:00"), ts(5))

    def test_fraction_is_exact(self) -> None:
        self.assertEqual(parse_timestamp("2026-01-01T00:00:00.5Z").microsecond, 500000)
        self.assertEqual(
            parse_timestamp("2026-01-01T00:00:00.000001Z").microsecond, 1
        )

    def test_boundary_values(self) -> None:
        self.assertEqual(
            parse_timestamp("2024-02-29T23:59:59.999999Z"),
            datetime(2024, 2, 29, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(parse_timestamp("0001-01-01T00:00:00Z").year, 1)
        self.assertEqual(parse_timestamp("9999-12-31T23:59:59Z").year, 9999)

    def test_rejects_malformed(self) -> None:
        bad_values = [
            "",
            "2026-01-01",
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:00Z\n",
            " 2026-01-01T00:00:00Z",
            "2026-01-01 00:00:00Z",
            "2026-01-01T00:00Z",
            "2026-1-01T00:00:00Z",
            "2026-01-01T00:00:00.Z",
            "2026-01-01T00:00:00.1234567Z",
            "2026-01-01T00:00:00+01:00",
            "2026-01-01T00:00:00-00:00",
            "2026-01-01T00:00:00z",
            "٢٠٢٦-01-01T00:00:00Z",
        ]
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_timestamp(value)

    def test_rejects_out_of_range_fields(self) -> None:
        bad_values = [
            "0000-01-01T00:00:00Z",
            "2026-00-01T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-01-00T00:00:00Z",
            "2026-01-32T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-01-01T24:00:00Z",
            "2026-01-01T00:60:00Z",
            "2026-01-01T00:00:60Z",
        ]
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_timestamp(value)

    def test_rejects_non_string(self) -> None:
        for value in (None, 0, b"2026-01-01T00:00:00Z", ts(0)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_timestamp(value)


class TestParseRecords(unittest.TestCase):
    def test_parse_interval(self) -> None:
        record = {"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T02:00:00Z"}
        self.assertEqual(parse_interval(record), iv(1, 2))

    def test_parse_interval_rejects_bad_keys(self) -> None:
        for record in (
            {},
            {"start": "2026-01-01T01:00:00Z"},
            {"end": "2026-01-01T01:00:00Z"},
            {
                "start": "2026-01-01T01:00:00Z",
                "end": "2026-01-01T02:00:00Z",
                "label": "x",
            },
        ):
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    parse_interval(record)

    def test_parse_interval_rejects_non_mapping(self) -> None:
        for record in (None, [], "start", ("a", "b")):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    parse_interval(record)

    def test_parse_interval_rejects_bad_values(self) -> None:
        with self.assertRaises(ValueError):
            parse_interval({"start": "2026-01-01T02:00:00Z", "end": "2026-01-01T01:00:00Z"})
        with self.assertRaises(ValueError):
            parse_interval({"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T01:00:00Z"})
        with self.assertRaises(TypeError):
            parse_interval({"start": ts(1), "end": "2026-01-01T02:00:00Z"})

    def test_parse_intervals_reports_index(self) -> None:
        records = [
            {"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T02:00:00Z"},
            {"start": "2026-01-01T03:00:00Z", "end": "bogus"},
        ]
        with self.assertRaisesRegex(ValueError, "record 1"):
            parse_intervals(records)
        self.assertEqual(parse_intervals(records[:1]), [iv(1, 2)])
        self.assertEqual(parse_intervals([]), [])

    def test_parse_intervals_rejects_non_iterable(self) -> None:
        for value in (None, "abc", {"start": "x", "end": "y"}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_intervals(value)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge([]), [])
        self.assertEqual(gaps([]), [])
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlapping_touching_and_nested(self) -> None:
        intervals = [iv(5, 7), iv(1, 3), iv(2, 4), iv(4, 5), iv(9, 12), iv(10, 11)]
        self.assertEqual(merge(intervals), [iv(1, 7), iv(9, 12)])

    def test_order_independent_and_deterministic(self) -> None:
        intervals = [iv(8, 9), iv(1, 2), iv(3, 4), iv(1, 2)]
        expected = [iv(1, 2), iv(3, 4), iv(8, 9)]
        self.assertEqual(merge(intervals), expected)
        self.assertEqual(merge(reversed(intervals)), expected)
        self.assertEqual(merge(iter(intervals)), expected)

    def test_gaps_are_exact(self) -> None:
        intervals = [iv(1, 2), iv(3, 5), Interval(ts(5, 30), ts(6))]
        self.assertEqual(
            gaps(intervals), [iv(2, 3), Interval(ts(5), ts(5, 30))]
        )
        self.assertEqual(gaps([iv(1, 2), iv(2, 3)]), [])

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 4), iv(2, 5), iv(7, 8)]), timedelta(hours=5))

    def test_microsecond_gap(self) -> None:
        a = Interval(ts(1), ts(2))
        b = Interval(ts(2) + timedelta(microseconds=1), ts(3))
        self.assertEqual(merge([a, b]), [a, b])
        self.assertEqual(gaps([a, b])[0].duration, timedelta(microseconds=1))

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaisesRegex(TypeError, r"intervals\[1\]"):
            merge([iv(1, 2), (ts(2), ts(3))])  # type: ignore[list-item]
        for value in (None, "abc", iv(1, 2)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    merge(value)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_basic(self) -> None:
        left = [iv(1, 5), iv(7, 10)]
        right = [iv(3, 8), iv(9, 12)]
        self.assertEqual(intersect(left, right), [iv(3, 5), iv(7, 8), iv(9, 10)])

    def test_is_symmetric(self) -> None:
        left = [iv(1, 5), iv(7, 10)]
        right = [iv(0, 2), iv(4, 8)]
        self.assertEqual(intersect(left, right), intersect(right, left))

    def test_touching_does_not_intersect(self) -> None:
        self.assertEqual(intersect([iv(1, 2)], [iv(2, 3)]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect([], [iv(1, 2)]), [])
        self.assertEqual(intersect([iv(1, 2)], []), [])

    def test_unmerged_inputs(self) -> None:
        self.assertEqual(intersect([iv(1, 3), iv(2, 6)], [iv(4, 5), iv(0, 1)]), [iv(4, 5)])

    def test_rejects_bad_input(self) -> None:
        with self.assertRaisesRegex(TypeError, "right"):
            intersect([iv(1, 2)], [None])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_splits_and_trims(self) -> None:
        base = [iv(1, 10)]
        removed = [iv(0, 2), iv(4, 5), iv(9, 12)]
        self.assertEqual(subtract(base, removed), [iv(2, 4), iv(5, 9)])

    def test_removal_spanning_several_base_intervals(self) -> None:
        base = [iv(1, 3), iv(4, 6), iv(7, 9)]
        self.assertEqual(subtract(base, [iv(2, 8)]), [iv(1, 2), iv(8, 9)])

    def test_complete_removal(self) -> None:
        self.assertEqual(subtract([iv(2, 3)], [iv(1, 4)]), [])
        self.assertEqual(subtract([iv(2, 3)], [iv(2, 3)]), [])

    def test_touching_removal_has_no_effect(self) -> None:
        self.assertEqual(subtract([iv(2, 3)], [iv(1, 2), iv(3, 4)]), [iv(2, 3)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract([], [iv(1, 2)]), [])
        self.assertEqual(subtract([iv(2, 3)], []), [iv(2, 3)])

    def test_unmerged_base(self) -> None:
        self.assertEqual(subtract([iv(3, 6), iv(1, 4)], [iv(2, 3)]), [iv(1, 2), iv(3, 6)])

    def test_subtract_and_intersect_partition_base(self) -> None:
        base = [iv(1, 6), iv(8, 12)]
        other = [iv(2, 3), iv(5, 9), iv(11, 14)]
        kept = subtract(base, other)
        shared = intersect(base, other)
        self.assertEqual(merge(kept + shared), merge(base))
        self.assertEqual(intersect(kept, shared), [])

    def test_rejects_bad_input(self) -> None:
        with self.assertRaisesRegex(TypeError, "base"):
            subtract("abc", [])  # type: ignore[arg-type]


class TestSummarize(unittest.TestCase):
    def test_report(self) -> None:
        report = summarize([iv(4, 6), iv(1, 2), iv(1, 3)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(1, 3), iv(4, 6)),
                gaps=(iv(3, 4),),
                covered=timedelta(hours=4),
                gap_total=timedelta(hours=1),
            ),
        )

    def test_empty_report(self) -> None:
        self.assertEqual(summarize([]), MergeReport((), (), timedelta(0), timedelta(0)))


if __name__ == "__main__":
    unittest.main()
