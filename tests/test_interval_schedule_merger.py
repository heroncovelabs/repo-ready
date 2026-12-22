import itertools
import unittest

from repo_ready.interval_schedule_merger import (
    IntervalError,
    find_gaps,
    merge_intervals,
)


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([(3, 7)]), [(3, 7)])

    def test_single_point_interval(self) -> None:
        self.assertEqual(merge_intervals([(4, 4)]), [(4, 4)])

    def test_disjoint_intervals_are_sorted(self) -> None:
        self.assertEqual(merge_intervals([(10, 12), (1, 2), (5, 6)]), [(1, 2), (5, 6), (10, 12)])

    def test_overlapping_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([(1, 5), (3, 8)]), [(1, 8)])

    def test_shared_endpoint_merges(self) -> None:
        self.assertEqual(merge_intervals([(1, 3), (3, 6)]), [(1, 6)])

    def test_adjacent_integers_merge(self) -> None:
        self.assertEqual(merge_intervals([(1, 3), (4, 6)]), [(1, 6)])

    def test_one_apart_does_not_merge(self) -> None:
        self.assertEqual(merge_intervals([(1, 3), (5, 6)]), [(1, 3), (5, 6)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(merge_intervals([(1, 10), (2, 3), (4, 9)]), [(1, 10)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([(2, 4), (2, 4), (2, 4)]), [(2, 4)])

    def test_chain_of_overlaps(self) -> None:
        self.assertEqual(merge_intervals([(1, 2), (2, 5), (5, 9), (20, 21)]), [(1, 9), (20, 21)])

    def test_negative_values(self) -> None:
        self.assertEqual(merge_intervals([(-5, -2), (-3, 0), (2, 3)]), [(-5, 0), (2, 3)])

    def test_accepts_lists_and_generators(self) -> None:
        self.assertEqual(merge_intervals(iter([[1, 2], [2, 3]])), [(1, 3)])

    def test_output_independent_of_input_order(self) -> None:
        intervals = [(8, 9), (1, 3), (2, 5), (11, 11), (10, 10)]
        expected = [(1, 5), (8, 11)]
        for permutation in itertools.permutations(intervals):
            self.assertEqual(merge_intervals(permutation), expected)

    def test_does_not_mutate_input(self) -> None:
        intervals = [[5, 6], [1, 2]]
        merge_intervals(intervals)
        self.assertEqual(intervals, [[5, 6], [1, 2]])


class TestMergeIntervalsErrors(unittest.TestCase):
    def test_start_greater_than_end(self) -> None:
        with self.assertRaisesRegex(IntervalError, "interval 1 start 5 is greater than end 4"):
            merge_intervals([(1, 2), (5, 4)])

    def test_wrong_length(self) -> None:
        for raw in [(1,), (1, 2, 3), ()]:
            with self.subTest(raw=raw), self.assertRaisesRegex(IntervalError, "interval 0 must be"):
                merge_intervals([raw])

    def test_non_sequence(self) -> None:
        for raw in [5, None, {1, 2}]:
            with self.subTest(raw=raw), self.assertRaisesRegex(IntervalError, "pair"):
                merge_intervals([raw])  # type: ignore[list-item]

    def test_string_pair_rejected(self) -> None:
        with self.assertRaisesRegex(IntervalError, "pair"):
            merge_intervals(["12"])  # type: ignore[list-item]

    def test_non_int_bounds(self) -> None:
        for raw in [(1.0, 2), (1, "2"), (None, 3)]:
            with self.subTest(raw=raw), self.assertRaisesRegex(IntervalError, "must be an int"):
                merge_intervals([raw])  # type: ignore[list-item]

    def test_bool_bounds_rejected(self) -> None:
        with self.assertRaisesRegex(IntervalError, "interval 0 start must be an int, got bool"):
            merge_intervals([(True, 2)])

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(3, 1)])


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], 0, 10), [(0, 10)])

    def test_single_point_window(self) -> None:
        self.assertEqual(find_gaps([], 5, 5), [(5, 5)])
        self.assertEqual(find_gaps([(5, 5)], 5, 5), [])

    def test_fully_covered_window(self) -> None:
        self.assertEqual(find_gaps([(0, 10)], 0, 10), [])
        self.assertEqual(find_gaps([(-100, 100)], 0, 10), [])

    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(find_gaps([(2, 3), (6, 7)], 0, 10), [(0, 1), (4, 5), (8, 10)])

    def test_interval_at_window_edges(self) -> None:
        self.assertEqual(find_gaps([(0, 2), (8, 10)], 0, 10), [(3, 7)])

    def test_intervals_extending_past_window(self) -> None:
        self.assertEqual(find_gaps([(-5, 2), (8, 50)], 0, 10), [(3, 7)])

    def test_intervals_entirely_outside_window(self) -> None:
        self.assertEqual(find_gaps([(-10, -1), (11, 20)], 0, 10), [(0, 10)])

    def test_adjacent_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([(0, 4), (5, 10)], 0, 10), [])

    def test_single_integer_gap(self) -> None:
        self.assertEqual(find_gaps([(0, 4), (6, 10)], 0, 10), [(5, 5)])

    def test_unsorted_overlapping_input(self) -> None:
        self.assertEqual(find_gaps([(7, 9), (1, 3), (2, 4)], 0, 10), [(0, 0), (5, 6), (10, 10)])

    def test_interval_touching_window_boundaries_from_outside(self) -> None:
        self.assertEqual(find_gaps([(-3, 0), (10, 12)], 0, 10), [(1, 9)])

    def test_negative_window(self) -> None:
        self.assertEqual(find_gaps([(-7, -5)], -10, -1), [(-10, -8), (-4, -1)])

    def test_output_independent_of_input_order(self) -> None:
        intervals = [(3, 4), (9, 9), (0, 1), (6, 7)]
        expected = [(2, 2), (5, 5), (8, 8), (10, 12)]
        for permutation in itertools.permutations(intervals):
            self.assertEqual(find_gaps(permutation, 0, 12), expected)

    def test_gaps_match_brute_force(self) -> None:
        intervals = [(1, 3), (2, 2), (6, 9), (12, 12), (14, 20)]
        start, end = 0, 16
        covered = {point for low, high in intervals for point in range(low, high + 1)}
        uncovered = [point for point in range(start, end + 1) if point not in covered]
        gap_points = [
            point for low, high in find_gaps(intervals, start, end) for point in range(low, high + 1)
        ]
        self.assertEqual(gap_points, uncovered)


class TestFindGapsErrors(unittest.TestCase):
    def test_inverted_window(self) -> None:
        with self.assertRaisesRegex(IntervalError, "window start 5 is greater than end 4"):
            find_gaps([], 5, 4)

    def test_non_int_window_bounds(self) -> None:
        for start, end in [(0.0, 5), (0, "5"), (None, 5), (False, 5)]:
            with self.subTest(start=start, end=end), self.assertRaisesRegex(
                IntervalError, "window (start|end) must be an int"
            ):
                find_gaps([], start, end)  # type: ignore[arg-type]

    def test_invalid_interval_propagates(self) -> None:
        with self.assertRaisesRegex(IntervalError, "interval 0 start 3 is greater than end 1"):
            find_gaps([(3, 1)], 0, 10)


if __name__ == "__main__":
    unittest.main()
