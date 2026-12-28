import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_199 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def iv(start: str, end: str) -> Interval:
    return parse_interval(start, end)


def pairs(intervals) -> list[tuple[str, str]]:
    return [
        (s.start.strftime("%H:%M"), s.end.strftime("%H:%M")) for s in intervals
    ]


class TestInterval(unittest.TestCase):
    def test_converts_to_utc(self) -> None:
        item = iv("2024-01-01T12:00:00+02:00", "2024-01-01T13:00:00+02:00")
        self.assertEqual(item.start, datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc))
        self.assertEqual(item.end, datetime(2024, 1, 1, 11, 0, tzinfo=timezone.utc))
        self.assertEqual(item.duration, timedelta(hours=1))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            iv("2024-01-01T00:00:00Z", "2024-01-01T00:00:00Z")
        with self.assertRaises(ValueError):
            iv("2024-01-01T01:00:00Z", "2024-01-01T00:00:00Z")

    def test_rejects_naive_datetimes(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), datetime(2024, 1, 2, tzinfo=timezone.utc))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2024-01-01", datetime(2024, 1, 2, tzinfo=timezone.utc))  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        item = iv("2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z")
        with self.assertRaises(FrozenInstanceError):
            item.start = item.end  # type: ignore[misc]


class TestParseTimestamp(unittest.TestCase):
    def test_z_suffix_and_offset(self) -> None:
        expected = datetime(2024, 5, 6, 7, 8, 9, tzinfo=timezone.utc)
        self.assertEqual(parse_timestamp("2024-05-06T07:08:09Z"), expected)
        self.assertEqual(parse_timestamp("2024-05-06T07:08:09+00:00"), expected)
        self.assertEqual(parse_timestamp(" 2024-05-06T09:08:09+02:00 "), expected)

    def test_rejects_bad_values(self) -> None:
        for bad in ("", "   ", "not-a-date", "2024-02-30T00:00:00Z", "2024-01-01T00:00:00"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_timestamp(1704067200)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(iter([])), ())

    def test_overlapping_and_touching_combine(self) -> None:
        result = merge_intervals(
            [
                iv("2024-01-01T10:00:00Z", "2024-01-01T11:00:00Z"),
                iv("2024-01-01T11:00:00Z", "2024-01-01T12:00:00Z"),
                iv("2024-01-01T10:30:00Z", "2024-01-01T10:45:00Z"),
            ]
        )
        self.assertEqual(pairs(result), [("10:00", "12:00")])

    def test_disjoint_kept_and_sorted(self) -> None:
        result = merge_intervals(
            [
                iv("2024-01-01T14:00:00Z", "2024-01-01T15:00:00Z"),
                iv("2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z"),
            ]
        )
        self.assertEqual(pairs(result), [("09:00", "10:00"), ("14:00", "15:00")])

    def test_containment(self) -> None:
        result = merge_intervals(
            [
                iv("2024-01-01T09:00:00Z", "2024-01-01T17:00:00Z"),
                iv("2024-01-01T10:00:00Z", "2024-01-01T11:00:00Z"),
            ]
        )
        self.assertEqual(pairs(result), [("09:00", "17:00")])

    def test_order_independent(self) -> None:
        items = [
            iv("2024-01-01T10:00:00Z", "2024-01-01T11:00:00Z"),
            iv("2024-01-01T08:00:00Z", "2024-01-01T10:00:00Z"),
            iv("2024-01-01T12:00:00Z", "2024-01-01T13:00:00Z"),
        ]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([("2024-01-01", "2024-01-02")])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_basic_overlap(self) -> None:
        result = intersect_intervals(
            [iv("2024-01-01T08:00:00Z", "2024-01-01T12:00:00Z")],
            [iv("2024-01-01T10:00:00Z", "2024-01-01T14:00:00Z")],
        )
        self.assertEqual(pairs(result), [("10:00", "12:00")])

    def test_touching_intervals_do_not_intersect(self) -> None:
        result = intersect_intervals(
            [iv("2024-01-01T08:00:00Z", "2024-01-01T10:00:00Z")],
            [iv("2024-01-01T10:00:00Z", "2024-01-01T12:00:00Z")],
        )
        self.assertEqual(result, ())

    def test_empty_inputs(self) -> None:
        item = iv("2024-01-01T08:00:00Z", "2024-01-01T10:00:00Z")
        self.assertEqual(intersect_intervals([], [item]), ())
        self.assertEqual(intersect_intervals([item], []), ())

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals(
            [
                iv("2024-01-01T08:00:00Z", "2024-01-01T10:00:00Z"),
                iv("2024-01-01T12:00:00Z", "2024-01-01T16:00:00Z"),
            ],
            [iv("2024-01-01T09:00:00Z", "2024-01-01T13:00:00Z")],
        )
        self.assertEqual(pairs(result), [("09:00", "10:00"), ("12:00", "13:00")])


class TestSubtract(unittest.TestCase):
    def test_hole_in_middle_splits(self) -> None:
        result = subtract_intervals(
            [iv("2024-01-01T08:00:00Z", "2024-01-01T12:00:00Z")],
            [iv("2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z")],
        )
        self.assertEqual(pairs(result), [("08:00", "09:00"), ("10:00", "12:00")])

    def test_full_cover_removes_all(self) -> None:
        result = subtract_intervals(
            [iv("2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z")],
            [iv("2024-01-01T08:00:00Z", "2024-01-01T11:00:00Z")],
        )
        self.assertEqual(result, ())

    def test_no_overlap_keeps_base(self) -> None:
        base = iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z")
        self.assertEqual(subtract_intervals([base], []), (base,))
        other = iv("2024-01-01T10:00:00Z", "2024-01-01T11:00:00Z")
        self.assertEqual(subtract_intervals([base], [other]), (base,))

    def test_touching_hole_removes_nothing(self) -> None:
        base = iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z")
        hole = iv("2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z")
        self.assertEqual(subtract_intervals([base], [hole]), (base,))

    def test_multiple_holes(self) -> None:
        result = subtract_intervals(
            [iv("2024-01-01T08:00:00Z", "2024-01-01T14:00:00Z")],
            [
                iv("2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z"),
                iv("2024-01-01T11:00:00Z", "2024-01-01T12:00:00Z"),
                iv("2024-01-01T13:00:00Z", "2024-01-01T15:00:00Z"),
            ],
        )
        self.assertEqual(
            pairs(result),
            [("08:00", "09:00"), ("10:00", "11:00"), ("12:00", "13:00")],
        )

    def test_rejects_non_interval(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([], [None])  # type: ignore[list-item]


class TestGapsAndDuration(unittest.TestCase):
    def test_gaps_between_intervals_only(self) -> None:
        gaps = find_gaps(
            [
                iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z"),
                iv("2024-01-01T09:30:00Z", "2024-01-01T10:00:00Z"),
                iv("2024-01-01T11:00:00Z", "2024-01-01T12:00:00Z"),
            ]
        )
        self.assertEqual(pairs(gaps), [("09:00", "09:30"), ("10:00", "11:00")])

    def test_gaps_empty_for_single_or_no_interval(self) -> None:
        self.assertEqual(find_gaps([]), ())
        self.assertEqual(find_gaps([iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z")]), ())

    def test_gaps_within_window(self) -> None:
        window = iv("2024-01-01T07:00:00Z", "2024-01-01T13:00:00Z")
        gaps = find_gaps(
            [iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z")], window=window
        )
        self.assertEqual(pairs(gaps), [("07:00", "08:00"), ("09:00", "13:00")])

    def test_window_fully_covered_has_no_gaps(self) -> None:
        window = iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z")
        covering = [iv("2024-01-01T07:00:00Z", "2024-01-01T10:00:00Z")]
        self.assertEqual(find_gaps(covering, window=window), ())

    def test_window_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], window="2024")  # type: ignore[arg-type]

    def test_window_with_no_intervals_is_entirely_a_gap(self) -> None:
        window = iv("2024-01-01T07:00:00Z", "2024-01-01T08:00:00Z")
        self.assertEqual(pairs(find_gaps([], window=window)), [("07:00", "08:00")])

    def test_touching_intervals_leave_no_gap(self) -> None:
        gaps = find_gaps(
            [
                iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z"),
                iv("2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z"),
            ]
        )
        self.assertEqual(gaps, ())

    def test_one_bad_item_among_valid_ones_raises(self) -> None:
        good = iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z")
        with self.assertRaises(TypeError):
            merge_intervals([good, "2024-01-01T10:00:00Z"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals([good, None], [good])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            find_gaps([good, 42])  # type: ignore[list-item]

    def test_malformed_end_timestamp_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_interval("2024-01-01T08:00:00Z", "2024-01-01T25:00:00Z")
        with self.assertRaises(ValueError):
            parse_interval("2024-01-01T08:00:00Z", "")

    def test_negative_offset_converted_before_ordering(self) -> None:
        result = merge_intervals(
            [
                iv("2024-01-01T10:00:00-05:00", "2024-01-01T11:00:00-05:00"),
                iv("2024-01-01T14:00:00Z", "2024-01-01T15:00:00Z"),
            ]
        )
        self.assertEqual(pairs(result), [("14:00", "16:00")])

    def test_empty_minuend_and_subtrahend(self) -> None:
        item = iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z")
        self.assertEqual(subtract_intervals([], [item]), ())
        self.assertEqual(subtract_intervals([], []), ())

    def test_total_duration_of_touching_intervals(self) -> None:
        total = total_duration(
            [
                iv("2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z"),
                iv("2024-01-01T09:00:00Z", "2024-01-01T09:30:00Z"),
            ]
        )
        self.assertEqual(total, timedelta(minutes=90))

    def test_total_duration(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))
        total = total_duration(
            [
                iv("2024-01-01T08:00:00Z", "2024-01-01T10:00:00Z"),
                iv("2024-01-01T09:00:00Z", "2024-01-01T11:00:00Z"),
                iv("2024-01-01T12:00:00Z", "2024-01-01T12:30:00Z"),
            ]
        )
        self.assertEqual(total, timedelta(hours=3, minutes=30))


if __name__ == "__main__":
    unittest.main()
