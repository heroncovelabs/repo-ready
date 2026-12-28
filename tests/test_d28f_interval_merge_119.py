import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_119 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def at(hours: float) -> datetime:
    return BASE + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(at(a), at(b))


def spans(items: list[Interval]) -> list[tuple[float, float]]:
    """Express intervals as (start_hour, end_hour) pairs for compact asserts."""
    return [
        ((i.start - BASE) / timedelta(hours=1), (i.end - BASE) / timedelta(hours=1))
        for i in items
    ]


def covered_points(items: list[Interval], steps: int) -> set[int]:
    """Brute-force model: which half-hour slots are covered by the intervals."""
    out = set()
    for slot in range(steps):
        t = at(slot / 2)
        if any(i.start <= t < i.end for i in items):
            out.add(slot)
    return out


class TestInterval(unittest.TestCase):
    def test_basic_construction(self) -> None:
        i = iv(1, 3)
        self.assertEqual(i.start, at(1))
        self.assertEqual(i.end, at(3))
        self.assertEqual(i.duration, timedelta(hours=2))

    def test_normalises_offsets_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        i = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), at(2))
        self.assertEqual(i.start, at(1))
        self.assertEqual(i.start.utcoffset(), timedelta(0))
        self.assertEqual(i, iv(1, 2))

    def test_is_frozen(self) -> None:
        i = iv(0, 1)
        with self.assertRaises(AttributeError):
            i.start = at(5)  # type: ignore[misc]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2026, 1, 1))

    def test_rejects_non_datetime_bounds(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00+00:00", at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(0), 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(None, at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(0), 1.5)  # type: ignore[arg-type]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_offset_overflow(self) -> None:
        far = datetime.min.replace(tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaises(ValueError):
            Interval(far, at(1))

    def test_equal_instants_in_different_offsets_are_equal(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        a = Interval(datetime(2026, 1, 1, 0, tzinfo=minus_five), at(6))
        b = Interval(at(5), at(6))
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])
        self.assertEqual(merge_intervals(iter([])), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_disjoint_sorted_output(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(5, 6), iv(1, 2)])), [(1, 2), (5, 6)])

    def test_overlapping_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 4), iv(3, 6)])), [(1, 6)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 10), iv(2, 3)])), [(1, 10)])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_gap_of_one_tick_does_not_merge(self) -> None:
        tick = timedelta(microseconds=1)
        a = Interval(at(1), at(2))
        b = Interval(at(2) + tick, at(3))
        self.assertEqual(merge_intervals([a, b]), [a, b])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(1, 2)])), [(1, 2)])

    def test_order_independent(self) -> None:
        items = [iv(0, 2), iv(1, 3), iv(5, 7), iv(6, 8)]
        expected = merge_intervals(items)
        self.assertEqual(merge_intervals(list(reversed(items))), expected)
        self.assertEqual(spans(expected), [(0, 3), (5, 8)])

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(spans(merge_intervals(iv(x, x + 1) for x in (0, 1))), [(0, 2)])

    def test_does_not_mutate_input(self) -> None:
        items = [iv(3, 4), iv(1, 2)]
        merge_intervals(items)
        self.assertEqual(items, [iv(3, 4), iv(1, 2)])

    def test_microsecond_boundaries(self) -> None:
        us = timedelta(microseconds=1)
        a = Interval(BASE, BASE + us)
        b = Interval(BASE + us, BASE + 2 * us)
        self.assertEqual(merge_intervals([a, b]), [Interval(BASE, BASE + 2 * us)])

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_single_interval_passed_bare(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_non_interval_records(self) -> None:
        bad_items = [
            (at(0), at(1)),
            [at(0), at(1)],
            {"start": at(0), "end": at(1)},
            None,
            "x",
            1,
        ]
        for bad in bad_items:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(0, 1), bad])  # type: ignore[list-item]

    def test_bad_record_rejected_even_when_alone(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), [])
        self.assertEqual(intersect_intervals([iv(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 4)], [iv(2, 6)])), [(2, 4)])

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), [])

    def test_containment(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 10)], [iv(2, 3)])), [(2, 3)])

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 12)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(2, 3), (5, 6), (8, 9)])

    def test_is_symmetric(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_overlapping_inputs_are_merged_first(self) -> None:
        a = [iv(0, 2), iv(1, 4)]
        b = [iv(3, 5)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(3, 4)])

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([], "ab")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [(at(0), at(1))])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], []), [])
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), [])
        self.assertEqual(spans(subtract_intervals([iv(0, 1)], [])), [(0, 1)])

    def test_no_overlap_keeps_first(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 1)], [iv(2, 3)])), [(0, 1)])

    def test_touching_keeps_first_whole(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 2)], [iv(2, 4)])), [(0, 2)])

    def test_full_cover_removes_all(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 3)]), [])

    def test_exact_match_removes_all(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(1, 2)]), [])

    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(3, 5)])), [(0, 3), (5, 10)])

    def test_trim_left_and_right(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 4)], [iv(-1, 1)])), [(1, 4)])
        self.assertEqual(spans(subtract_intervals([iv(0, 4)], [iv(3, 9)])), [(0, 3)])

    def test_multiple_cuts(self) -> None:
        cuts = [iv(1, 2), iv(3, 4), iv(6, 7)]
        self.assertEqual(
            spans(subtract_intervals([iv(0, 8)], cuts)),
            [(0, 1), (2, 3), (4, 6), (7, 8)],
        )

    def test_multiple_first_intervals(self) -> None:
        first = [iv(0, 2), iv(5, 9)]
        self.assertEqual(spans(subtract_intervals(first, [iv(1, 6)])), [(0, 1), (6, 9)])

    def test_cut_spanning_several_first_intervals(self) -> None:
        first = [iv(0, 2), iv(3, 5), iv(6, 8)]
        self.assertEqual(spans(subtract_intervals(first, [iv(1, 7)])), [(0, 1), (7, 8)])

    def test_subtract_self_is_empty(self) -> None:
        items = [iv(0, 2), iv(5, 9)]
        self.assertEqual(subtract_intervals(items, items), [])

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_intervals([object()], [])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_empty_without_window(self) -> None:
        self.assertEqual(find_gaps([]), [])

    def test_single_interval_has_no_inner_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)]), [])

    def test_gaps_between_merged_intervals(self) -> None:
        self.assertEqual(spans(find_gaps([iv(0, 1), iv(3, 4), iv(6, 7)])), [(1, 3), (4, 6)])

    def test_overlaps_do_not_create_gaps(self) -> None:
        self.assertEqual(spans(find_gaps([iv(0, 2), iv(1, 3), iv(5, 6)])), [(3, 5)])

    def test_touching_creates_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(1, 2)]), [])

    def test_window_reports_edges_and_interior(self) -> None:
        gaps = find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8))
        self.assertEqual(spans(gaps), [(0, 2), (3, 5), (6, 8)])

    def test_window_fully_covered(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(2, 5)), [])

    def test_window_with_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(spans(find_gaps([], window=iv(1, 4))), [(1, 4)])

    def test_window_outside_intervals(self) -> None:
        self.assertEqual(spans(find_gaps([iv(0, 1)], window=iv(5, 6))), [(5, 6)])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], window=(at(0), at(1)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], window="all")  # type: ignore[arg-type]

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1), None])  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 3)]), timedelta(hours=3))

    def test_microsecond_precision(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            total_duration([1])  # type: ignore[list-item]


class TestAgainstBruteForce(unittest.TestCase):
    """Cross-check set operations against a half-hour slot model."""

    def test_random_cases_match_model(self) -> None:
        rng = random.Random(119)
        steps = 48  # 24 hours in half-hour slots, all bounds on whole hours
        for _ in range(200):
            a = self._random_intervals(rng)
            b = self._random_intervals(rng)
            ca, cb = covered_points(a, steps), covered_points(b, steps)
            with self.subTest(a=spans(a), b=spans(b)):
                self.assertEqual(covered_points(merge_intervals(a), steps), ca)
                self.assertEqual(covered_points(intersect_intervals(a, b), steps), ca & cb)
                self.assertEqual(covered_points(subtract_intervals(a, b), steps), ca - cb)
                gaps = find_gaps(a, window=iv(0, 24))
                self.assertEqual(covered_points(gaps, steps), set(range(steps)) - ca)
                self.assertEqual(
                    total_duration(a), timedelta(hours=len(ca) / 2)
                )

    @staticmethod
    def _random_intervals(rng: random.Random) -> list[Interval]:
        out = []
        for _ in range(rng.randint(0, 5)):
            s = rng.randint(0, 22)
            e = rng.randint(s + 1, min(24, s + 6))
            out.append(iv(s, e))
        return out


if __name__ == "__main__":
    unittest.main()
