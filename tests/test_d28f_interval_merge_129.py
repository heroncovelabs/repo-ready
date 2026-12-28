import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_129 import (
    Interval,
    IntervalError,
    MergeReport,
    gaps,
    intersect,
    merge,
    parse_interval,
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
    def test_duration(self) -> None:
        self.assertEqual(iv(0, 90).duration, timedelta(minutes=90))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaisesRegex(IntervalError, "start must be before end"):
            iv(5, 5)
        with self.assertRaises(IntervalError):
            iv(10, 5)

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaisesRegex(IntervalError, "naive"):
            Interval(datetime(2026, 1, 1), at(5))

    def test_rejects_non_utc_offset(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaisesRegex(IntervalError, "UTC"):
            Interval(at(0), datetime(2026, 1, 2, tzinfo=plus_one))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaisesRegex(IntervalError, "must be a datetime"):
            Interval("2026-01-01T00:00:00Z", at(5))  # type: ignore[arg-type]

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))

    def test_accepts_extreme_bounds(self) -> None:
        low = datetime.min.replace(tzinfo=timezone.utc)
        high = datetime.max.replace(tzinfo=timezone.utc)
        self.assertEqual(Interval(low, high).duration, high - low)


class TestParseInterval(unittest.TestCase):
    def test_parses_z_and_offset_strings(self) -> None:
        parsed = parse_interval({"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00+00:00"})
        self.assertEqual(parsed, iv(0, 60))

    def test_accepts_datetimes(self) -> None:
        self.assertEqual(parse_interval({"start": at(1), "end": at(2)}), iv(1, 2))

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(IntervalError, "mapping"):
            parse_interval([at(0), at(1)])  # type: ignore[arg-type]

    def test_rejects_missing_keys(self) -> None:
        with self.assertRaisesRegex(IntervalError, "missing keys: end"):
            parse_interval({"start": at(0)})

    def test_rejects_unexpected_keys(self) -> None:
        with self.assertRaisesRegex(IntervalError, "unexpected keys: label"):
            parse_interval({"start": at(0), "end": at(1), "label": "x"})

    def test_rejects_unparseable_string(self) -> None:
        with self.assertRaisesRegex(IntervalError, "ISO-8601"):
            parse_interval({"start": "yesterday", "end": at(1)})

    def test_rejects_naive_string(self) -> None:
        with self.assertRaisesRegex(IntervalError, "naive"):
            parse_interval({"start": "2026-01-01T00:00:00", "end": at(1)})

    def test_rejects_non_utc_string(self) -> None:
        with self.assertRaisesRegex(IntervalError, "UTC"):
            parse_interval({"start": "2026-01-01T00:00:00+02:00", "end": at(600)})

    def test_rejects_wrong_value_type(self) -> None:
        with self.assertRaisesRegex(IntervalError, "end must be a datetime"):
            parse_interval({"start": at(0), "end": 1767225600})

    def test_rejects_reversed_record(self) -> None:
        with self.assertRaisesRegex(IntervalError, "start must be before end"):
            parse_interval({"start": "2026-01-01T02:00:00Z", "end": "2026-01-01T01:00:00Z"})


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge([]), ())

    def test_single(self) -> None:
        self.assertEqual(merge([iv(0, 10)]), (iv(0, 10),))

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(merge([iv(0, 10), iv(5, 15), iv(6, 7)]), (iv(0, 15),))

    def test_adjacent_intervals_coalesce(self) -> None:
        self.assertEqual(merge([iv(0, 10), iv(10, 20)]), (iv(0, 20),))

    def test_disjoint_kept_sorted(self) -> None:
        self.assertEqual(merge([iv(30, 40), iv(0, 10)]), (iv(0, 10), iv(30, 40)))

    def test_order_independent(self) -> None:
        items = [iv(30, 40), iv(0, 10), iv(5, 12), iv(40, 41), iv(12, 13)]
        expected = (iv(0, 13), iv(30, 41))
        self.assertEqual(merge(items), expected)
        self.assertEqual(merge(reversed(items)), expected)

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge(iv(i, i + 1) for i in range(3)), (iv(0, 3),))

    def test_rejects_non_interval_item(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"intervals\[1\] must be an Interval"):
            merge([iv(0, 1), (at(1), at(2))])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaisesRegex(IntervalError, "iterable"):
            merge(iv(0, 1))  # type: ignore[arg-type]
        with self.assertRaisesRegex(IntervalError, "iterable"):
            merge("abc")  # type: ignore[arg-type]


class TestGaps(unittest.TestCase):
    def test_empty_and_single(self) -> None:
        self.assertEqual(gaps([]), ())
        self.assertEqual(gaps([iv(0, 10)]), ())

    def test_exact_gaps(self) -> None:
        self.assertEqual(
            gaps([iv(20, 30), iv(0, 10), iv(5, 12), iv(31, 40)]),
            (iv(12, 20), iv(30, 31)),
        )

    def test_adjacent_has_no_gap(self) -> None:
        self.assertEqual(gaps([iv(0, 10), iv(10, 20)]), ())

    def test_microsecond_gap(self) -> None:
        tiny = Interval(at(10) + timedelta(microseconds=1), at(20))
        self.assertEqual(gaps([iv(0, 10), tiny]), (Interval(at(10), tiny.start),))


class TestIntersect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect([], [iv(0, 10)]), ())
        self.assertEqual(intersect([iv(0, 10)], []), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect([iv(0, 10)], [iv(5, 15)]), (iv(5, 10),))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect([iv(0, 10)], [iv(10, 20)]), ())

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 10), iv(20, 30)]
        right = [iv(5, 25), iv(28, 40)]
        self.assertEqual(intersect(left, right), (iv(5, 10), iv(20, 25), iv(28, 30)))

    def test_symmetric(self) -> None:
        left = [iv(0, 10), iv(20, 30)]
        right = [iv(5, 25)]
        self.assertEqual(intersect(left, right), intersect(right, left))

    def test_validates_both_sides(self) -> None:
        with self.assertRaises(IntervalError):
            intersect([iv(0, 1)], [None])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_nothing_removed(self) -> None:
        self.assertEqual(subtract([iv(10, 20), iv(0, 5)], []), (iv(0, 5), iv(10, 20)))

    def test_empty_base(self) -> None:
        self.assertEqual(subtract([], [iv(0, 10)]), ())

    def test_punch_hole(self) -> None:
        self.assertEqual(subtract([iv(0, 30)], [iv(10, 20)]), (iv(0, 10), iv(20, 30)))

    def test_trim_edges(self) -> None:
        self.assertEqual(subtract([iv(10, 20)], [iv(0, 12), iv(18, 30)]), (iv(12, 18),))

    def test_fully_removed(self) -> None:
        self.assertEqual(subtract([iv(10, 20)], [iv(0, 30)]), ())

    def test_touching_removal_is_noop(self) -> None:
        self.assertEqual(subtract([iv(10, 20)], [iv(0, 10), iv(20, 30)]), (iv(10, 20),))

    def test_one_cut_spans_multiple_bases(self) -> None:
        self.assertEqual(
            subtract([iv(0, 10), iv(20, 30), iv(40, 50)], [iv(5, 45)]),
            (iv(0, 5), iv(45, 50)),
        )

    def test_validates_both_sides(self) -> None:
        with self.assertRaises(IntervalError):
            subtract([iv(0, 1)], ["x"])  # type: ignore[list-item]


class TestTotals(unittest.TestCase):
    def test_total_duration_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 10), iv(5, 15), iv(20, 25)]), timedelta(minutes=20))

    def test_summarize(self) -> None:
        report = summarize([iv(20, 30), iv(0, 10), iv(5, 12)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(0, 12), iv(20, 30)),
                gaps=(iv(12, 20),),
                covered=timedelta(minutes=22),
                uncovered=timedelta(minutes=8),
            ),
        )

    def test_summarize_empty(self) -> None:
        self.assertEqual(summarize([]), MergeReport((), (), timedelta(0), timedelta(0)))


if __name__ == "__main__":
    unittest.main()
