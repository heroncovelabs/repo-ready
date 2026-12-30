import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_229 import (
    Interval,
    IntervalError,
    MergeResult,
    intersect,
    merge,
    parse_interval,
    parse_timestamp,
    subtract,
    total_duration,
)

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(minute: int) -> datetime:
    return BASE + timedelta(minutes=minute)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestParseTimestamp(unittest.TestCase):
    def test_valid_forms(self) -> None:
        self.assertEqual(parse_timestamp("2026-01-01T00:00:00Z"), BASE)
        self.assertEqual(
            parse_timestamp("2026-01-01T00:00:00.5Z"),
            BASE + timedelta(microseconds=500000),
        )
        self.assertEqual(
            parse_timestamp("2026-01-01T00:00:00.000001Z"),
            BASE + timedelta(microseconds=1),
        )

    def test_boundary_values(self) -> None:
        self.assertEqual(
            parse_timestamp("0001-01-01T00:00:00Z"),
            datetime(1, 1, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(parse_timestamp("2024-02-29T12:00:00Z").day, 29)

    def test_rejects_malformed_text(self) -> None:
        bad = [
            "",
            "2026-01-01",
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00z",
            "2026-01-01 00:00:00Z",
            "2026-01-01T00:00:00Z\n",
            " 2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00.Z",
            "2026-01-01T00:00:00.1234567Z",
            "2026-1-01T00:00:00Z",
            "20260-01-01T00:00:00Z",
            "٢026-01-01T00:00:00Z",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(IntervalError):
                    parse_timestamp(text)

    def test_rejects_out_of_range_fields(self) -> None:
        bad = [
            "0000-01-01T00:00:00Z",
            "2026-00-01T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-01-00T00:00:00Z",
            "2026-01-32T00:00:00Z",
            "2025-02-29T00:00:00Z",
            "2026-01-01T24:00:00Z",
            "2026-01-01T00:60:00Z",
            "2026-01-01T00:00:60Z",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(IntervalError):
                    parse_timestamp(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 0, b"2026-01-01T00:00:00Z", BASE):
            with self.subTest(value=value):
                with self.assertRaises(IntervalError):
                    parse_timestamp(value)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(0, 90).duration, timedelta(minutes=90))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            iv(5, 5)
        with self.assertRaises(IntervalError):
            iv(6, 5)

    def test_rejects_naive_and_non_utc(self) -> None:
        naive = datetime(2026, 1, 1)
        plus_one = datetime(2026, 1, 1, 2, tzinfo=timezone(timedelta(hours=1)))
        with self.assertRaises(IntervalError):
            Interval(naive, naive + timedelta(hours=1))
        with self.assertRaises(IntervalError):
            Interval(BASE, plus_one)

    def test_rejects_non_datetime(self) -> None:
        for value in (date(2026, 1, 1), "2026-01-01T00:00:00Z", 0, None):
            with self.subTest(value=value):
                with self.assertRaises(IntervalError):
                    Interval(value, at(10))  # type: ignore[arg-type]
                with self.assertRaises(IntervalError):
                    Interval(at(0), value)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        interval = iv(0, 1)
        with self.assertRaises(AttributeError):
            interval.start = at(5)  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_from_strings_and_datetimes(self) -> None:
        record = {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T00:30:00Z"}
        self.assertEqual(parse_interval(record), iv(0, 30))
        self.assertEqual(parse_interval({"start": at(0), "end": at(30)}), iv(0, 30))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            {},
            {"start": "2026-01-01T00:00:00Z"},
            {"end": "2026-01-01T00:00:00Z"},
            {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z", "x": 1},
            {"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T00:00:00Z"},
            {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T00:00:00Z"},
            {"start": "bogus", "end": "2026-01-01T00:00:00Z"},
            {"start": "2026-01-01T00:00:00Z", "end": None},
            {"start": 0, "end": 60},
            {1: "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z"},
        ]
        for record in bad:
            with self.subTest(record=record):
                with self.assertRaises(IntervalError):
                    parse_interval(record)  # type: ignore[arg-type]

    def test_rejects_non_mapping(self) -> None:
        for value in (None, [], ("a", "b"), "start"):
            with self.subTest(value=value):
                with self.assertRaises(IntervalError):
                    parse_interval(value)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge([]), MergeResult((), (), timedelta(0)))

    def test_single(self) -> None:
        result = merge([iv(0, 10)])
        self.assertEqual(result.intervals, (iv(0, 10),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.total, timedelta(minutes=10))
        self.assertEqual(result.gap_total, timedelta(0))

    def test_overlapping_touching_and_contained(self) -> None:
        result = merge([iv(0, 10), iv(5, 15), iv(15, 20), iv(1, 2), iv(30, 40)])
        self.assertEqual(result.intervals, (iv(0, 20), iv(30, 40)))
        self.assertEqual(result.gaps, (iv(20, 30),))
        self.assertEqual(result.total, timedelta(minutes=30))
        self.assertEqual(result.gap_total, timedelta(minutes=10))

    def test_exact_gaps(self) -> None:
        result = merge([iv(50, 60), iv(0, 10), iv(20, 30)])
        self.assertEqual(result.gaps, (iv(10, 20), iv(30, 50)))
        tiny = Interval(at(0), at(0) + timedelta(microseconds=1))
        after = Interval(at(0) + timedelta(microseconds=2), at(1))
        self.assertEqual(
            merge([after, tiny]).gaps,
            (Interval(tiny.end, after.start),),
        )

    def test_duplicates_and_order_independence(self) -> None:
        items = [iv(30, 40), iv(0, 10), iv(0, 10), iv(5, 12), iv(40, 41)]
        expected = merge(items)
        self.assertEqual(merge(reversed(items)), expected)
        self.assertEqual(merge(tuple(sorted(items))), expected)
        self.assertEqual(expected.intervals, (iv(0, 12), iv(30, 41)))

    def test_accepts_generator(self) -> None:
        result = merge(iv(m, m + 1) for m in range(3))
        self.assertEqual(result.intervals, (iv(0, 3),))

    def test_rejects_invalid_collections(self) -> None:
        for value in (None, "abc", b"abc", {"start": at(0), "end": at(1)}, 5):
            with self.subTest(value=value):
                with self.assertRaises(IntervalError):
                    merge(value)  # type: ignore[arg-type]

    def test_rejects_invalid_items(self) -> None:
        for item in (None, (at(0), at(1)), {"start": at(0), "end": at(1)}):
            with self.subTest(item=item):
                with self.assertRaises(IntervalError):
                    merge([iv(0, 1), item])  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))
        self.assertEqual(
            total_duration([iv(0, 10), iv(5, 15), iv(20, 25)]),
            timedelta(minutes=20),
        )

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(IntervalError):
            total_duration([None])  # type: ignore[list-item]


class TestIntersect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect([], []), ())
        self.assertEqual(intersect([iv(0, 10)], []), ())
        self.assertEqual(intersect([], [iv(0, 10)]), ())

    def test_overlaps(self) -> None:
        self.assertEqual(
            intersect([iv(0, 10), iv(20, 30)], [iv(5, 25)]),
            (iv(5, 10), iv(20, 25)),
        )

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect([iv(0, 10)], [iv(10, 20)]), ())

    def test_containment_and_symmetry(self) -> None:
        first = [iv(0, 100)]
        second = [iv(10, 20), iv(30, 40), iv(90, 120)]
        expected = (iv(10, 20), iv(30, 40), iv(90, 100))
        self.assertEqual(intersect(first, second), expected)
        self.assertEqual(intersect(second, first), expected)

    def test_unsorted_overlapping_inputs(self) -> None:
        self.assertEqual(
            intersect([iv(15, 30), iv(0, 20)], [iv(25, 40), iv(-5, 5)]),
            (iv(0, 5), iv(25, 30)),
        )

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(IntervalError):
            intersect([iv(0, 1)], "x")  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            intersect([1], [iv(0, 1)])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract([], []), ())
        self.assertEqual(subtract([], [iv(0, 10)]), ())
        self.assertEqual(subtract([iv(0, 10)], []), (iv(0, 10),))

    def test_hole_in_middle(self) -> None:
        self.assertEqual(subtract([iv(0, 30)], [iv(10, 20)]), (iv(0, 10), iv(20, 30)))

    def test_trim_edges(self) -> None:
        self.assertEqual(subtract([iv(0, 30)], [iv(-5, 5), iv(25, 35)]), (iv(5, 25),))

    def test_touching_removes_nothing(self) -> None:
        self.assertEqual(
            subtract([iv(10, 20)], [iv(0, 10), iv(20, 30)]), (iv(10, 20),)
        )

    def test_full_cover(self) -> None:
        self.assertEqual(subtract([iv(10, 20)], [iv(10, 20)]), ())
        self.assertEqual(subtract([iv(10, 20), iv(30, 40)], [iv(0, 50)]), ())

    def test_cut_spans_multiple_base_intervals(self) -> None:
        self.assertEqual(
            subtract([iv(0, 10), iv(20, 30), iv(40, 50)], [iv(5, 45)]),
            (iv(0, 5), iv(45, 50)),
        )

    def test_many_cuts_unsorted(self) -> None:
        self.assertEqual(
            subtract([iv(0, 100)], [iv(80, 90), iv(10, 20), iv(15, 25), iv(50, 60)]),
            (iv(0, 10), iv(25, 50), iv(60, 80), iv(90, 100)),
        )

    def test_durations_add_up(self) -> None:
        base = [iv(0, 60), iv(90, 120)]
        removed = [iv(30, 100), iv(110, 115)]
        kept = subtract(base, removed)
        overlap = intersect(base, removed)
        self.assertEqual(
            total_duration(kept) + total_duration(overlap), total_duration(base)
        )

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(IntervalError):
            subtract(None, [])  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            subtract([iv(0, 1)], [object()])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
