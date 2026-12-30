import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_169 import (
    Interval,
    MergeReport,
    format_timestamp,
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

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(minutes: int) -> datetime:
    return BASE + timedelta(minutes=minutes)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_normalised_timezone(self) -> None:
        zero = timezone(timedelta(0), "Z0")
        item = Interval(at(0).replace(tzinfo=zero), at(90).replace(tzinfo=zero))
        self.assertEqual(item.duration, timedelta(minutes=90))
        self.assertIs(item.start.tzinfo, timezone.utc)
        self.assertEqual(item, iv(0, 90))

    def test_smallest_interval_is_one_microsecond(self) -> None:
        item = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(item.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_reversed(self) -> None:
        for start, end in ((0, 0), (10, 5)):
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    iv(start, end)

    def test_rejects_naive_and_non_utc(self) -> None:
        naive = datetime(2026, 1, 1)
        plus_one = datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=1)))
        for start in (naive, plus_one):
            with self.subTest(start=start):
                with self.assertRaises(ValueError):
                    Interval(start, at(60))
        with self.assertRaises(ValueError):
            Interval(at(0), naive + timedelta(hours=1))

    def test_rejects_non_datetime(self) -> None:
        for value in (None, "2026-01-01T00:00:00Z", 0, BASE.date()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    Interval(value, at(60))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), value)  # type: ignore[arg-type]


class TestTimestamps(unittest.TestCase):
    def test_parse_and_format_round_trip(self) -> None:
        cases = {
            "2026-01-01T00:00:00Z": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "2024-02-29T23:59:59.5Z": datetime(
                2024, 2, 29, 23, 59, 59, 500000, tzinfo=timezone.utc
            ),
            "0001-01-01T00:00:00.000001Z": datetime(1, 1, 1, 0, 0, 0, 1, tzinfo=timezone.utc),
            "9999-12-31T23:59:59.999999Z": datetime.max.replace(tzinfo=timezone.utc),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_timestamp(text), expected)
        self.assertEqual(format_timestamp(cases["2026-01-01T00:00:00Z"]), "2026-01-01T00:00:00Z")
        self.assertEqual(
            format_timestamp(cases["2024-02-29T23:59:59.5Z"]), "2024-02-29T23:59:59.500000Z"
        )

    def test_rejects_malformed_text(self) -> None:
        for text in (
            "",
            "2026-01-01",
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01 00:00:00Z",
            "2026-01-01T00:00:00z",
            "2026-01-01T00:00:00Z\n",
            " 2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00.Z",
            "2026-01-01T00:00:00.1234567Z",
            "2026-1-01T00:00:00Z",
            "+2026-01-01T00:00:00Z",
            "٢٠٢٦-01-01T00:00:00Z",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_timestamp(text)

    def test_rejects_out_of_range_fields(self) -> None:
        for text in (
            "0000-01-01T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-00-01T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-01-32T00:00:00Z",
            "2026-01-01T24:00:00Z",
            "2026-01-01T00:60:00Z",
            "2026-01-01T00:00:60Z",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_timestamp(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 0, b"2026-01-01T00:00:00Z", BASE):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_timestamp(value)

    def test_format_rejects_non_utc(self) -> None:
        with self.assertRaises(ValueError):
            format_timestamp(datetime(2026, 1, 1))


class TestParseRecords(unittest.TestCase):
    def test_parse_interval(self) -> None:
        record = {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z"}
        self.assertEqual(parse_interval(record), iv(0, 60))

    def test_rejects_malformed_records(self) -> None:
        start, end = "2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"
        value_errors = (
            {},
            {"start": start},
            {"end": end},
            {"start": start, "end": end, "note": "x"},
            {"start": end, "end": start},
            {"start": start, "end": start},
            {"start": start, "end": "soon"},
        )
        for record in value_errors:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    parse_interval(record)
        for record in (None, [start, end], (start, end), {"start": start, "end": 5}):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    parse_interval(record)

    def test_parse_intervals_reports_index(self) -> None:
        good = {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z"}
        self.assertEqual(parse_intervals([]), [])
        self.assertEqual(parse_intervals([good, good]), [iv(0, 60), iv(0, 60)])
        with self.assertRaisesRegex(ValueError, r"^record 1: "):
            parse_intervals([good, {"start": "bad", "end": "bad"}])
        with self.assertRaisesRegex(TypeError, r"^record 0: "):
            parse_intervals([None])
        with self.assertRaises(TypeError):
            parse_intervals("not records")


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge([]), [])
        self.assertEqual(gaps([]), [])
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlapping_touching_and_nested(self) -> None:
        items = [iv(50, 60), iv(0, 10), iv(10, 20), iv(15, 18), iv(30, 40), iv(35, 45)]
        self.assertEqual(merge(items), [iv(0, 20), iv(30, 45), iv(50, 60)])

    def test_order_independent_and_input_untouched(self) -> None:
        items = [iv(30, 40), iv(0, 10), iv(5, 35), iv(100, 110)]
        snapshot = list(items)
        expected = [iv(0, 40), iv(100, 110)]
        self.assertEqual(merge(items), expected)
        self.assertEqual(merge(reversed(items)), expected)
        self.assertEqual(merge(iter(items)), expected)
        self.assertEqual(items, snapshot)

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge([iv(0, 10)] * 3), [iv(0, 10)])

    def test_gaps_are_exact(self) -> None:
        items = [iv(0, 10), iv(10, 20), iv(25, 30), iv(30, 31), iv(90, 91)]
        self.assertEqual(gaps(items), [iv(20, 25), iv(31, 90)])
        one_us = timedelta(microseconds=1)
        tight = [Interval(BASE, BASE + one_us), Interval(BASE + 2 * one_us, BASE + 3 * one_us)]
        self.assertEqual(gaps(tight), [Interval(BASE + one_us, BASE + 2 * one_us)])

    def test_total_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 30), iv(20, 50), iv(60, 70)]), timedelta(minutes=60))

    def test_rejects_invalid_collections(self) -> None:
        for bad in (None, 5, "intervals", b"x", {"start": 1}, iv(0, 10)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge(bad)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, r"intervals\[1\]"):
            merge([iv(0, 10), (at(0), at(5))])  # type: ignore[list-item]


class TestIntersect(unittest.TestCase):
    def test_basic_overlap(self) -> None:
        left = [iv(0, 10), iv(20, 30), iv(40, 50)]
        right = [iv(5, 25), iv(45, 60)]
        self.assertEqual(intersect(left, right), [iv(5, 10), iv(20, 25), iv(45, 50)])
        self.assertEqual(intersect(right, left), intersect(left, right))

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect([iv(0, 10)], [iv(10, 20)]), [])

    def test_empty_and_disjoint(self) -> None:
        self.assertEqual(intersect([], [iv(0, 10)]), [])
        self.assertEqual(intersect([iv(0, 10)], []), [])
        self.assertEqual(intersect([iv(0, 10)], [iv(20, 30)]), [])

    def test_unsorted_and_overlapping_inputs(self) -> None:
        left = [iv(20, 40), iv(0, 25)]
        right = [iv(35, 50), iv(10, 15), iv(12, 18)]
        self.assertEqual(intersect(left, right), [iv(10, 18), iv(35, 40)])

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            intersect([iv(0, 10)], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect(["x"], [iv(0, 10)])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_hole_in_middle(self) -> None:
        self.assertEqual(subtract([iv(0, 60)], [iv(10, 20), iv(30, 40)]), [
            iv(0, 10), iv(20, 30), iv(40, 60),
        ])

    def test_edges_and_full_cover(self) -> None:
        self.assertEqual(subtract([iv(0, 60)], [iv(0, 10), iv(50, 60)]), [iv(10, 50)])
        self.assertEqual(subtract([iv(0, 60)], [iv(-5, 65)]), [])
        self.assertEqual(subtract([iv(0, 60)], [iv(0, 60)]), [])

    def test_touching_removals_leave_base_intact(self) -> None:
        self.assertEqual(subtract([iv(10, 20)], [iv(0, 10), iv(20, 30)]), [iv(10, 20)])

    def test_removal_spanning_several_base_intervals(self) -> None:
        base = [iv(0, 10), iv(20, 30), iv(40, 50)]
        self.assertEqual(subtract(base, [iv(5, 45)]), [iv(0, 5), iv(45, 50)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract([], [iv(0, 10)]), [])
        self.assertEqual(subtract([iv(10, 20), iv(0, 10)], []), [iv(0, 20)])

    def test_consistent_with_intersect(self) -> None:
        base = [iv(0, 30), iv(50, 80)]
        removed = [iv(10, 60), iv(70, 75)]
        remaining = subtract(base, removed)
        common = intersect(base, removed)
        self.assertEqual(merge(remaining + common), merge(base))
        self.assertEqual(intersect(remaining, removed), [])

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            subtract(None, [iv(0, 10)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract([iv(0, 10)], [None])  # type: ignore[list-item]


class TestSummarize(unittest.TestCase):
    def test_report(self) -> None:
        report = summarize([iv(40, 50), iv(0, 10), iv(5, 20)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(0, 20), iv(40, 50)),
                gaps=(iv(20, 40),),
                total=timedelta(minutes=30),
                gap_total=timedelta(minutes=20),
            ),
        )

    def test_empty_report(self) -> None:
        self.assertEqual(summarize([]), MergeReport((), (), timedelta(0), timedelta(0)))

    def test_matches_individual_functions(self) -> None:
        items = [iv(0, 5), iv(7, 9), iv(8, 12), iv(30, 31)]
        report = summarize(items)
        self.assertEqual(list(report.merged), merge(items))
        self.assertEqual(list(report.gaps), gaps(items))
        self.assertEqual(report.total, total_duration(items))
        self.assertEqual(report.gap_total, total_duration(gaps(items)))


if __name__ == "__main__":
    unittest.main()
