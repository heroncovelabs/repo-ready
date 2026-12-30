import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_039 import (
    Interval,
    IntervalReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    summarize_intervals,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = iv(1, 3)
        self.assertEqual(interval.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            interval.start = at(0)  # type: ignore[misc]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaisesRegex(ValueError, "before end"):
            Interval(at(1), at(1))
        with self.assertRaisesRegex(ValueError, "before end"):
            Interval(at(2), at(1))

    def test_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaisesRegex(ValueError, "naive"):
            Interval(datetime(2026, 1, 1), at(1))
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaisesRegex(ValueError, "UTC"):
            Interval(at(0), datetime(2026, 12, 1, 5, tzinfo=plus_one))

    def test_rejects_non_datetime(self) -> None:
        for bad in ("2026-12-01T00:00:00Z", 0, None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Interval(bad, at(1))  # type: ignore[arg-type]

    def test_one_microsecond_interval_is_valid(self) -> None:
        start = at(0)
        interval = Interval(start, start + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        self.assertEqual(parse_timestamp("2026-12-01T01:00:00Z"), at(1))
        self.assertEqual(parse_timestamp("2026-12-01T01:00:00+00:00"), at(1))
        self.assertEqual(
            parse_timestamp("2026-12-01T01:00:00.000001Z"),
            at(1) + timedelta(microseconds=1),
        )

    def test_accepts_aware_datetime(self) -> None:
        self.assertEqual(parse_timestamp(at(4)), at(4))

    def test_rejects_malformed_strings(self) -> None:
        bad_values = [
            "",
            "2026-12-01",
            "2026-12-01T01:00:00",
            "2026-12-01T01:00:00+01:00",
            "2026-12-01T01:00:00-00:00",
            "2026-12-01 01:00:00Z",
            "2026-12-01T01:00Z",
            "2026-12-01T01:00:00Z\n",
            " 2026-12-01T01:00:00Z",
            "2026-12-01T01:00:00.1234567Z",
            "2026-12-01T01:00:00.Z",
            "2026-12-01t01:00:00z",
            "٢026-12-01T01:00:00Z",
        ]
        for value in bad_values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_timestamp(value)

    def test_rejects_out_of_range_fields(self) -> None:
        for value in (
            "2026-13-01T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-12-32T00:00:00Z",
            "2026-12-01T24:00:00Z",
            "2026-12-01T00:60:00Z",
            "2026-12-01T00:00:60Z",
            "0000-01-01T00:00:00Z",
        ):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "out of range"
            ):
                parse_timestamp(value)

    def test_rejects_non_string_types(self) -> None:
        for value in (None, 0, 1.5, b"2026-12-01T00:00:00Z", datetime(2026, 1, 1)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_timestamp(value)


class TestParseInterval(unittest.TestCase):
    def test_from_mapping(self) -> None:
        record = {"start": "2026-12-01T01:00:00Z", "end": at(2)}
        self.assertEqual(parse_interval(record), iv(1, 2))

    def test_interval_passes_through(self) -> None:
        interval = iv(1, 2)
        self.assertIs(parse_interval(interval), interval)

    def test_rejects_malformed_records(self) -> None:
        bad_records = [
            {},
            {"start": "2026-12-01T01:00:00Z"},
            {"end": "2026-12-01T01:00:00Z"},
            {"start": "2026-12-01T01:00:00Z", "end": "2026-12-01T02:00:00Z", "x": 1},
            {"start": "2026-12-01T02:00:00Z", "end": "2026-12-01T01:00:00Z"},
            {"start": "2026-12-01T01:00:00Z", "end": "2026-12-01T01:00:00Z"},
            {"start": None, "end": "2026-12-01T01:00:00Z"},
            ("2026-12-01T01:00:00Z", "2026-12-01T02:00:00Z"),
            "2026-12-01T01:00:00Z",
            None,
        ]
        for record in bad_records:
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_interval(record)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_merges_overlapping_and_touching_in_order(self) -> None:
        records = [iv(8, 9), iv(1, 3), iv(2, 4), iv(4, 5), iv(6, 7)]
        self.assertEqual(merge_intervals(records), [iv(1, 5), iv(6, 7), iv(8, 9)])

    def test_contained_and_duplicate_intervals(self) -> None:
        records = [iv(1, 10), iv(2, 3), iv(1, 10), iv(9, 10)]
        self.assertEqual(merge_intervals(records), [iv(1, 10)])

    def test_order_independent(self) -> None:
        records = [iv(5, 6), iv(1, 2), iv(3, 4), iv(2, 3)]
        self.assertEqual(
            merge_intervals(records), merge_intervals(list(reversed(records)))
        )

    def test_accepts_mappings_and_generators(self) -> None:
        records = (
            {"start": f"2026-12-01T0{h}:00:00Z", "end": f"2026-12-01T0{h + 1}:00:00Z"}
            for h in (3, 1, 2)
        )
        self.assertEqual(merge_intervals(records), [iv(1, 4)])

    def test_rejects_invalid_collections(self) -> None:
        for bad in ("abc", {"start": "x", "end": "y"}, [iv(1, 2), {"start": 1}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                merge_intervals(bad)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_basic_overlap(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(1, 5), iv(7, 10)], [iv(3, 8), iv(9, 12)]),
            [iv(3, 5), iv(7, 8), iv(9, 10)],
        )

    def test_touching_does_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])

    def test_is_symmetric(self) -> None:
        left = [iv(1, 4), iv(6, 9)]
        right = [iv(0, 2), iv(3, 7), iv(8, 20)]
        self.assertEqual(
            intersect_intervals(left, right), intersect_intervals(right, left)
        )


class TestSubtract(unittest.TestCase):
    def test_punches_holes(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 10)], [iv(2, 3), iv(5, 7)]),
            [iv(1, 2), iv(3, 5), iv(7, 10)],
        )

    def test_removes_edges_and_whole_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 4), iv(5, 6), iv(7, 10)], [iv(0, 2), iv(5, 8)]),
            [iv(2, 4), iv(8, 10)],
        )

    def test_one_cut_spanning_several_base_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 3), iv(4, 6), iv(7, 9)], [iv(2, 8)]),
            [iv(1, 2), iv(8, 9)],
        )

    def test_touching_cut_keeps_interval(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(2, 4)], [iv(0, 2), iv(4, 6)]), [iv(2, 4)]
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])
        self.assertEqual(subtract_intervals([iv(2, 3)], []), [iv(2, 3)])
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 5)]), [])


class TestGapsAndTotals(unittest.TestCase):
    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(
            find_gaps([iv(6, 7), iv(1, 2), iv(2, 3), iv(4, 5)]),
            [iv(3, 4), iv(5, 6)],
        )

    def test_gaps_empty_and_single(self) -> None:
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(find_gaps([iv(1, 2)]), [])

    def test_gaps_within_window(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3), iv(5, 12)], window=iv(0, 8)),
            [iv(0, 2), iv(3, 5)],
        )
        self.assertEqual(find_gaps([], window=iv(0, 8)), [iv(0, 8)])

    def test_gaps_window_as_mapping_and_invalid(self) -> None:
        window = {"start": "2026-12-01T00:00:00Z", "end": "2026-12-01T02:00:00Z"}
        self.assertEqual(find_gaps([iv(1, 2)], window=window), [iv(0, 1)])
        with self.assertRaises(ValueError):
            find_gaps([iv(1, 2)], window={"start": "2026-12-01T00:00:00Z"})

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))
        self.assertEqual(
            total_duration([iv(1, 4), iv(2, 5), iv(7, 8)]), timedelta(hours=5)
        )

    def test_total_duration_is_exact_to_microseconds(self) -> None:
        start = at(0)
        records = [
            Interval(start, start + timedelta(microseconds=1)),
            Interval(start + timedelta(microseconds=2), start + timedelta(seconds=1)),
        ]
        self.assertEqual(total_duration(records), timedelta(microseconds=999_999))


class TestSummarize(unittest.TestCase):
    def test_without_window(self) -> None:
        report = summarize_intervals([iv(4, 6), iv(1, 3), iv(2, 3)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=(iv(1, 3), iv(4, 6)),
                gaps=(iv(3, 4),),
                covered=timedelta(hours=4),
                uncovered=timedelta(hours=1),
            ),
        )

    def test_window_clips_coverage(self) -> None:
        window = iv(2, 10)
        report = summarize_intervals([iv(0, 3), iv(5, 6), iv(9, 12)], window=window)
        self.assertEqual(report.merged, (iv(2, 3), iv(5, 6), iv(9, 10)))
        self.assertEqual(report.gaps, (iv(3, 5), iv(6, 9)))
        self.assertEqual(report.covered, timedelta(hours=3))
        self.assertEqual(report.uncovered, timedelta(hours=5))
        self.assertEqual(report.covered + report.uncovered, window.duration)

    def test_empty(self) -> None:
        report = summarize_intervals([])
        self.assertEqual(report.merged, ())
        self.assertEqual(report.gaps, ())
        self.assertEqual(report.covered, timedelta(0))
        self.assertEqual(report.uncovered, timedelta(0))


if __name__ == "__main__":
    unittest.main()
