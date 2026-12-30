import itertools
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_249 import (
    Interval,
    IntervalError,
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

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def at(minutes: int) -> datetime:
    return BASE + timedelta(minutes=minutes)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestParseTimestamp(unittest.TestCase):
    def test_valid_timestamps(self) -> None:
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

    def test_malformed_strings_rejected(self) -> None:
        bad = [
            "",
            "2024-01-01",
            "2024-01-01T00:00:00",
            "2024-01-01T00:00:00z",
            "2024-01-01 00:00:00Z",
            "2024-01-01T00:00:00+00:00",
            "2024-01-01T00:00:00Z\n",
            " 2024-01-01T00:00:00Z",
            "2024-01-01T00:00:00.Z",
            "2024-01-01T00:00:00.1234567Z",
            "2024-1-01T00:00:00Z",
            "24-01-01T00:00:00Z",
            "2024-01-01T0:00:00Z",
            "٢024-01-01T00:00:00Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_out_of_range_fields_rejected(self) -> None:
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

    def test_non_string_rejected(self) -> None:
        for value in (None, 0, b"2024-01-01T00:00:00Z", BASE):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_timestamp("nope")


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(0, 90).duration, timedelta(minutes=90))
        tiny = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(tiny.duration, timedelta(microseconds=1))

    def test_empty_and_reversed_rejected(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(BASE, BASE)
        with self.assertRaises(IntervalError):
            Interval(at(10), at(5))

    def test_naive_datetime_rejected(self) -> None:
        naive = datetime(2024, 1, 1)
        with self.assertRaises(IntervalError):
            Interval(naive, at(5))
        with self.assertRaises(IntervalError):
            Interval(BASE, naive + timedelta(hours=1))

    def test_non_utc_offset_rejected(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(IntervalError):
            Interval(datetime(2024, 1, 1, 1, tzinfo=plus_one), at(120))

    def test_zero_offset_normalised_to_utc(self) -> None:
        other_utc = timezone(timedelta(0), "Z")
        interval = Interval(datetime(2024, 1, 1, tzinfo=other_utc), at(1))
        self.assertIs(interval.start.tzinfo, timezone.utc)
        self.assertEqual(interval, iv(0, 1))

    def test_non_datetime_rejected(self) -> None:
        for value in ("2024-01-01T00:00:00Z", 0, None, BASE.date()):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                Interval(value, at(5))  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            iv(0, 1).start = at(2)  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_strings_and_datetimes(self) -> None:
        self.assertEqual(
            parse_interval(
                {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T00:30:00Z"}
            ),
            iv(0, 30),
        )
        self.assertEqual(parse_interval({"start": at(0), "end": at(30)}), iv(0, 30))

    def test_malformed_records_rejected(self) -> None:
        bad = [
            None,
            [],
            ("2024-01-01T00:00:00Z", "2024-01-01T00:30:00Z"),
            {},
            {"start": "2024-01-01T00:00:00Z"},
            {"end": "2024-01-01T00:00:00Z"},
            {"start": at(0), "end": at(1), "label": "x"},
            {"start": 0, "end": 60},
            {"start": None, "end": at(1)},
            {"start": at(0), "end": "2024-01-01T00:30:00"},
            {"start": "2024-01-01T00:30:00Z", "end": "2024-01-01T00:30:00Z"},
            {"start": "2024-01-01T00:30:00Z", "end": "2024-01-01T00:00:00Z"},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                parse_interval(record)  # type: ignore[arg-type]

    def test_parse_intervals_preserves_order(self) -> None:
        records = [
            {"start": at(30), "end": at(40)},
            {"start": at(0), "end": at(10)},
        ]
        self.assertEqual(parse_intervals(records), (iv(30, 40), iv(0, 10)))
        self.assertEqual(parse_intervals([]), ())

    def test_parse_intervals_rejects_bad_container_and_item(self) -> None:
        for value in (None, "abc", {"start": at(0), "end": at(1)}, 5):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_intervals(value)  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            parse_intervals([{"start": at(0), "end": at(1)}, {"start": at(0)}])


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge([]), ())
        self.assertEqual(gaps([]), ())
        self.assertEqual(total_duration([]), timedelta(0))

    def test_single(self) -> None:
        self.assertEqual(merge([iv(0, 10)]), (iv(0, 10),))
        self.assertEqual(gaps([iv(0, 10)]), ())

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(
            merge([iv(0, 10), iv(5, 15), iv(6, 7), iv(30, 40)]),
            (iv(0, 15), iv(30, 40)),
        )

    def test_touching_intervals_merge(self) -> None:
        self.assertEqual(merge([iv(0, 10), iv(10, 20)]), (iv(0, 20),))

    def test_one_microsecond_gap_kept(self) -> None:
        first = Interval(at(0), at(10))
        second = Interval(at(10) + timedelta(microseconds=1), at(20))
        self.assertEqual(merge([second, first]), (first, second))
        self.assertEqual(
            gaps([first, second]),
            (Interval(at(10), at(10) + timedelta(microseconds=1)),),
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge([iv(0, 10)] * 3), (iv(0, 10),))

    def test_order_independent(self) -> None:
        items = [iv(20, 25), iv(0, 10), iv(8, 12), iv(40, 50), iv(25, 30)]
        expected = (iv(0, 12), iv(20, 30), iv(40, 50))
        for perm in itertools.permutations(items):
            self.assertEqual(merge(perm), expected)

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge(iv(i, i + 1) for i in range(3)), (iv(0, 3),))

    def test_gaps(self) -> None:
        self.assertEqual(
            gaps([iv(30, 40), iv(0, 10), iv(5, 15), iv(50, 60)]),
            (iv(15, 30), iv(40, 50)),
        )

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(
            total_duration([iv(0, 10), iv(5, 15), iv(30, 40)]),
            timedelta(minutes=25),
        )

    def test_invalid_inputs_rejected(self) -> None:
        for value in (None, "abc", 3, [iv(0, 1), (at(2), at(3))], [None]):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                merge(value)  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            gaps([{"start": at(0), "end": at(1)}])  # type: ignore[list-item]
        with self.assertRaises(IntervalError):
            total_duration(None)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(
            intersect([iv(0, 10), iv(20, 30)], [iv(5, 25)]),
            (iv(5, 10), iv(20, 25)),
        )

    def test_touching_has_no_intersection(self) -> None:
        self.assertEqual(intersect([iv(0, 10)], [iv(10, 20)]), ())

    def test_empty_sides(self) -> None:
        self.assertEqual(intersect([], [iv(0, 10)]), ())
        self.assertEqual(intersect([iv(0, 10)], []), ())

    def test_containment_and_unmerged_input(self) -> None:
        self.assertEqual(
            intersect([iv(0, 5), iv(3, 100)], [iv(10, 20), iv(30, 40)]),
            (iv(10, 20), iv(30, 40)),
        )

    def test_symmetric(self) -> None:
        a = [iv(0, 7), iv(9, 15), iv(20, 21)]
        b = [iv(5, 10), iv(14, 30)]
        self.assertEqual(intersect(a, b), intersect(b, a))
        self.assertEqual(intersect(a, b), (iv(5, 7), iv(9, 10), iv(14, 15), iv(20, 21)))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(IntervalError):
            intersect(None, [iv(0, 1)])  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            intersect([iv(0, 1)], ["x"])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_hole_in_middle(self) -> None:
        self.assertEqual(subtract([iv(0, 30)], [iv(10, 20)]), (iv(0, 10), iv(20, 30)))

    def test_removing_everything(self) -> None:
        self.assertEqual(subtract([iv(0, 10)], [iv(0, 10)]), ())
        self.assertEqual(subtract([iv(0, 10)], [iv(-5, 15)]), ())

    def test_touching_removal_is_noop(self) -> None:
        self.assertEqual(
            subtract([iv(10, 20)], [iv(0, 10), iv(20, 30)]), (iv(10, 20),)
        )

    def test_edges_trimmed(self) -> None:
        self.assertEqual(subtract([iv(0, 30)], [iv(-5, 5), iv(25, 35)]), (iv(5, 25),))

    def test_removal_spanning_multiple_bases(self) -> None:
        self.assertEqual(
            subtract([iv(0, 10), iv(20, 30), iv(40, 50)], [iv(5, 45)]),
            (iv(0, 5), iv(45, 50)),
        )

    def test_many_holes_and_unsorted_input(self) -> None:
        self.assertEqual(
            subtract([iv(50, 100), iv(0, 60)], [iv(90, 95), iv(10, 20), iv(15, 30)]),
            (iv(0, 10), iv(30, 90), iv(95, 100)),
        )

    def test_empty_sides(self) -> None:
        self.assertEqual(subtract([], [iv(0, 10)]), ())
        self.assertEqual(subtract([iv(0, 10), iv(5, 20)], []), (iv(0, 20),))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(IntervalError):
            subtract([iv(0, 1)], None)  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            subtract([0], [iv(0, 1)])  # type: ignore[list-item]

    def test_consistent_with_intersect(self) -> None:
        base = [iv(0, 40), iv(60, 90)]
        removed = [iv(10, 20), iv(35, 70), iv(85, 120)]
        kept = subtract(base, removed)
        overlap = intersect(base, removed)
        self.assertEqual(intersect(kept, overlap), ())
        self.assertEqual(merge(kept + overlap), merge(base))
        self.assertEqual(
            total_duration(kept) + total_duration(overlap), total_duration(base)
        )


class TestSummarize(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(
            summarize([]),
            MergeReport(
                merged=(),
                gaps=(),
                covered=timedelta(0),
                gap_total=timedelta(0),
                span=None,
            ),
        )

    def test_report(self) -> None:
        report = summarize([iv(50, 60), iv(0, 10), iv(5, 15), iv(30, 40)])
        self.assertEqual(report.merged, (iv(0, 15), iv(30, 40), iv(50, 60)))
        self.assertEqual(report.gaps, (iv(15, 30), iv(40, 50)))
        self.assertEqual(report.covered, timedelta(minutes=35))
        self.assertEqual(report.gap_total, timedelta(minutes=25))
        self.assertEqual(report.span, iv(0, 60))
        assert report.span is not None
        self.assertEqual(report.covered + report.gap_total, report.span.duration)

    def test_exact_microsecond_totals(self) -> None:
        prefix = "2024-01-01T00:00:00.00000"
        records = [
            {"start": prefix + "1Z", "end": prefix + "3Z"},
            {"start": prefix + "4Z", "end": prefix + "5Z"},
        ]
        report = summarize(parse_intervals(records))
        self.assertEqual(report.covered, timedelta(microseconds=3))
        self.assertEqual(report.gap_total, timedelta(microseconds=1))

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(IntervalError):
            summarize([iv(0, 1), "2024-01-01T00:00:00Z"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
