import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_029 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2024, 1, 1, tzinfo=UTC)


def at(hour: int, minute: int = 0) -> datetime:
    return BASE + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    """Interval from hour a to hour b on the base day."""
    return Interval(at(a), at(b))


def spans(intervals):
    return [(x.start, x.end) for x in intervals]


class TestIntervalConstruction(unittest.TestCase):
    def test_valid_interval_exposes_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_non_utc_offset_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        x = Interval(datetime(2024, 1, 1, 2, tzinfo=plus_two), at(3))
        self.assertEqual(x.start, at(0))
        self.assertIsNotNone(x.start.utcoffset())
        self.assertEqual(x.start.utcoffset(), timedelta(0))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1))

    def test_rejects_non_datetime_bounds(self) -> None:
        bad_values = ["2024-01-01T00:00:00Z", 0, 1.5, None, True, BASE.date()]
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)

    def test_rejects_empty_and_reversed_intervals(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(2))
        with self.assertRaises(ValueError):
            Interval(at(3), at(1))

    def test_one_microsecond_is_valid(self) -> None:
        x = Interval(at(0), at(0) + timedelta(microseconds=1))
        self.assertEqual(x.duration, timedelta(microseconds=1))

    def test_is_frozen(self) -> None:
        x = iv(0, 1)
        with self.assertRaises(AttributeError):
            x.start = at(5)  # type: ignore[misc]

    def test_order_is_by_start_then_end(self) -> None:
        self.assertLess(iv(0, 5), iv(1, 2))
        self.assertLess(iv(0, 2), iv(0, 3))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())
        self.assertEqual(merge_intervals(iter([])), ())

    def test_single_interval_is_returned(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_intervals_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5)]), (iv(0, 5),))

    def test_touching_intervals_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 2), iv(2, 4)]), (iv(0, 4),))

    def test_gap_keeps_intervals_separate(self) -> None:
        result = merge_intervals([iv(0, 2), iv(3, 4)])
        self.assertEqual(result, (iv(0, 2), iv(3, 4)))

    def test_contained_interval_does_not_shrink_result(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), (iv(0, 10),))

    def test_identical_intervals_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        shuffled = [iv(8, 9), iv(0, 1), iv(4, 5), iv(0, 2)]
        self.assertEqual(
            merge_intervals(shuffled),
            (iv(0, 2), iv(4, 5), iv(8, 9)),
        )
        self.assertEqual(merge_intervals(shuffled), merge_intervals(reversed(shuffled)))

    def test_accepts_any_iterable_of_intervals(self) -> None:
        self.assertEqual(merge_intervals(x for x in [iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_mixed_offsets_are_compared_in_utc(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        shifted = Interval(datetime(2024, 1, 1, 1, tzinfo=plus_one), at(2))
        self.assertEqual(merge_intervals([iv(0, 1), shifted]), (iv(0, 2),))

    def test_rejects_non_iterable_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(42)  # type: ignore[arg-type]

    def test_rejects_single_interval_instead_of_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        bad_records = [
            (at(0), at(1)),
            [at(0), at(1)],
            None,
            "0-1",
            {"start": at(0), "end": at(1)},
            [iv(0, 1), ["not", "an interval"]],
        ]
        for bad in bad_records:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([bad])

    def test_rejects_list_records(self) -> None:
        # A list element must produce a clean TypeError, not an unhashable error.
        with self.assertRaises(TypeError):
            merge_intervals([[1, 2], [3, 4]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())

    def test_overlap_is_returned(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 5)], [iv(3, 8)]), (iv(3, 5),))

    def test_touching_intervals_have_empty_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), ())

    def test_disjoint_intervals_have_empty_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(5, 6)]), ())

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals([iv(0, 5), iv(7, 9)], [iv(3, 8)])
        self.assertEqual(result, (iv(3, 5), iv(7, 8)))

    def test_is_symmetric(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_inputs_may_overlap_within_themselves(self) -> None:
        result = intersect_intervals([iv(0, 3), iv(2, 6)], [iv(1, 4)])
        self.assertEqual(result, (iv(1, 4),))

    def test_rejects_invalid_records_in_either_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals([None], [iv(0, 1)])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], 3)  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_first_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 5)]), ())

    def test_empty_second_returns_merged_first(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 2), iv(1, 4)], []),
            (iv(0, 4),),
        )

    def test_disjoint_subtrahend_changes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(5, 6)]), (iv(0, 2),))

    def test_touching_subtrahend_changes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2)]), (iv(2, 4),))

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(0, 5)]), ())

    def test_exact_match_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(1, 3)]), ())

    def test_middle_cut_splits_interval(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]),
            (iv(0, 3), iv(5, 10)),
        )

    def test_prefix_and_suffix_cuts(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 4)]), (iv(4, 10),))
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(6, 10)]), (iv(0, 6),))

    def test_multiple_cuts(self) -> None:
        result = subtract_intervals(
            [iv(0, 10)], [iv(2, 3), iv(3, 4), iv(6, 8), iv(9, 20)]
        )
        self.assertEqual(result, (iv(0, 2), iv(4, 6), iv(8, 9)))

    def test_subtrahend_overlapping_several_minuends(self) -> None:
        result = subtract_intervals([iv(0, 2), iv(4, 6)], [iv(1, 5)])
        self.assertEqual(result, (iv(0, 1), iv(5, 6)))

    def test_is_not_symmetric(self) -> None:
        a = [iv(0, 10)]
        b = [iv(3, 4)]
        self.assertNotEqual(subtract_intervals(a, b), subtract_intervals(b, a))

    def test_rejects_invalid_records(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals([(at(0), at(1))], [iv(0, 1)])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals(iv(0, 1), [])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_gap_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 4)), ())

    def test_reports_exact_gaps_inside_window(self) -> None:
        result = find_gaps([iv(1, 2), iv(4, 5)], iv(0, 6))
        self.assertEqual(result, (iv(0, 1), iv(2, 4), iv(5, 6)))

    def test_intervals_outside_window_are_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 5)), (iv(0, 5),))

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], iv(0, 4)), ())

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([], None)  # type: ignore[arg-type]

    def test_rejects_malformed_intervals(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None], iv(0, 1))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_single_interval(self) -> None:
        self.assertEqual(total_duration([iv(0, 3)]), timedelta(hours=3))

    def test_overlaps_and_touching_are_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(1, 4), iv(4, 5)]), timedelta(hours=5))

    def test_disjoint_intervals_are_summed(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 4)]), timedelta(hours=2))

    def test_exact_microseconds(self) -> None:
        a = Interval(at(0), at(0) + timedelta(microseconds=7))
        b = Interval(at(0) + timedelta(microseconds=3), at(0) + timedelta(microseconds=10))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=10))

    def test_rejects_invalid_records(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([3600])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            total_duration(iv(0, 1))  # type: ignore[arg-type]


class TestAlgebraAgainstMinuteGrid(unittest.TestCase):
    """Cross-check every operation against a brute-force minute-grid model."""

    HOURS = 12

    def _random_set(self, rng: random.Random):
        result = []
        for _ in range(rng.randint(0, 5)):
            a = rng.randint(0, self.HOURS * 60 - 1)
            b = rng.randint(a + 1, min(self.HOURS * 60, a + 180))
            result.append(Interval(at(0, a), at(0, b)))
        return result

    @staticmethod
    def _cells(intervals):
        cells = set()
        for x in intervals:
            start = int((x.start - BASE).total_seconds() // 60)
            end = int((x.end - BASE).total_seconds() // 60)
            cells.update(range(start, end))
        return cells

    @staticmethod
    def _to_cells(result):
        return TestAlgebraAgainstMinuteGrid._cells(result)

    def test_random_cases_match_model(self) -> None:
        rng = random.Random(29)
        for case in range(200):
            a = self._random_set(rng)
            b = self._random_set(rng)
            with self.subTest(case=case):
                ca, cb = self._cells(a), self._cells(b)
                merged = merge_intervals(a)
                self.assertEqual(self._to_cells(merged), ca)
                self.assertEqual(
                    total_duration(a), timedelta(minutes=len(ca))
                )
                self.assertEqual(
                    self._to_cells(intersect_intervals(a, b)), ca & cb
                )
                self.assertEqual(
                    self._to_cells(subtract_intervals(a, b)), ca - cb
                )
                window = Interval(at(0), at(self.HOURS))
                full = set(range(self.HOURS * 60))
                self.assertEqual(
                    self._to_cells(find_gaps(a, window)), full - ca
                )
                # Outputs are canonical: sorted and non-touching.
                for result in (merged, intersect_intervals(a, b)):
                    for left, right in zip(result, result[1:]):
                        self.assertLess(left.end, right.start)


if __name__ == "__main__":
    unittest.main()
