import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_209 import (
    Interval,
    IntervalError,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_intervals,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def at(hour: int) -> datetime:
    return datetime(2026, 1, 1, hour, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestOperations(unittest.TestCase):
    def test_merge_overlapping_adjacent_nested_unsorted(self) -> None:
        items = [iv(8, 9), iv(3, 5), iv(1, 3), iv(4, 6), iv(4, 5), iv(8, 9)]
        self.assertEqual(merge_intervals(items), (iv(1, 6), iv(8, 9)))
        self.assertEqual(merge_intervals(reversed(items)), (iv(1, 6), iv(8, 9)))

    def test_intersect(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(1, 5), iv(7, 10)], [iv(4, 8), iv(9, 12)]),
            (iv(4, 5), iv(7, 8), iv(9, 10)),
        )
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_subtract(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 10), iv(12, 14)], [iv(3, 4), iv(6, 7), iv(9, 13)]),
            (iv(1, 3), iv(4, 6), iv(7, 9), iv(13, 14)),
        )
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), ())
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 2), iv(3, 4)]), (iv(2, 3),))

    def test_gaps(self) -> None:
        items = [iv(5, 6), iv(2, 3)]
        self.assertEqual(find_gaps(items), (iv(3, 5),))
        self.assertEqual(find_gaps(items, iv(1, 8)), (iv(1, 2), iv(3, 5), iv(6, 8)))
        self.assertEqual(find_gaps(items, iv(2, 3)), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_intervals([]), ())
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([iv(1, 2)], []), (iv(1, 2),))
        self.assertEqual(find_gaps([]), ())
        self.assertEqual(find_gaps([], iv(1, 2)), (iv(1, 2),))
        self.assertEqual(total_duration([]), timedelta(0))

    def test_total_duration_is_exact_and_counts_overlap_once(self) -> None:
        tick = Interval(at(5), at(5) + timedelta(microseconds=1))
        self.assertEqual(
            total_duration([iv(1, 3), iv(2, 4), tick]),
            timedelta(hours=3, microseconds=1),
        )


class TestParsing(unittest.TestCase):
    def test_parses_records(self) -> None:
        records = [{"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T02:00:00+00:00"}]
        self.assertEqual(parse_intervals(records), (iv(1, 2),))
        self.assertEqual(parse_timestamp("2026-01-01T00:00:00.5Z").microsecond, 500000)

    def test_rejects_bad_timestamps(self) -> None:
        for text in (
            "",
            None,
            "2026-01-01",
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:00+01:00",
            "2026-01-01T00:00:00-00:00",
            "2026-01-01 00:00:00Z",
            "2026-01-01T00:00:00Z\n",
            "2026-02-30T00:00:00Z",
            "2026-01-01T24:00:00Z",
            "2026-01-01T00:00:00.1234567Z",
        ):
            with self.subTest(text=text):
                with self.assertRaises(IntervalError):
                    parse_timestamp(text)

    def test_rejects_malformed_records(self) -> None:
        good = "2026-01-01T01:00:00Z"
        later = "2026-01-01T02:00:00Z"
        for records in (
            None,
            "text",
            {"start": good, "end": later},
            [None],
            [{}],
            [{"start": good}],
            [{"start": good, "end": later, "extra": 1}],
            [{"start": good, "end": good}],
            [{"start": later, "end": good}],
            [{"start": good, "end": ""}],
        ):
            with self.subTest(records=records):
                with self.assertRaises(IntervalError):
                    parse_intervals(records)


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_bounds(self) -> None:
        naive = datetime(2026, 1, 1)
        offset = datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=1)))
        for start, end in (
            (naive, at(2)),
            (offset, at(2)),
            (at(1), "2026-01-01T02:00:00Z"),
            (at(1), at(1)),
            (at(2), at(1)),
        ):
            with self.subTest(start=start, end=end):
                with self.assertRaises(IntervalError):
                    Interval(start, end)

    def test_rejects_invalid_collections(self) -> None:
        for value in (None, iv(1, 2), "ab", [None], [(at(1), at(2))]):
            with self.subTest(value=value):
                with self.assertRaises(IntervalError):
                    merge_intervals(value)
                with self.assertRaises(IntervalError):
                    subtract_intervals([iv(1, 2)], value)

    def test_rejects_invalid_window(self) -> None:
        with self.assertRaises(IntervalError):
            find_gaps([], (at(1), at(2)))


if __name__ == "__main__":
    unittest.main()
