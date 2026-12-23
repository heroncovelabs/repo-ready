import unittest

from repo_ready.interval_schedule_merger_n23p1 import find_gaps, merge_intervals


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([(3, 7)]), [(3, 7)])

    def test_overlapping_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([(1, 4), (2, 6), (8, 10)]), [(1, 6), (8, 10)])

    def test_shared_endpoint_merges(self) -> None:
        self.assertEqual(merge_intervals([(1, 3), (3, 6)]), [(1, 6)])

    def test_adjacent_intervals_stay_separate_by_default(self) -> None:
        self.assertEqual(merge_intervals([(1, 2), (3, 4)]), [(1, 2), (3, 4)])

    def test_adjacent_intervals_merge_when_requested(self) -> None:
        self.assertEqual(merge_intervals([(1, 2), (3, 4)], merge_adjacent=True), [(1, 4)])

    def test_unsorted_input_is_sorted(self) -> None:
        self.assertEqual(merge_intervals([(10, 12), (1, 2), (5, 6)]), [(1, 2), (5, 6), (10, 12)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([(1, 10), (3, 4), (2, 9)]), [(1, 10)])

    def test_point_intervals_and_duplicates(self) -> None:
        self.assertEqual(merge_intervals([(5, 5), (5, 5), (7, 7)]), [(5, 5), (7, 7)])

    def test_negative_values(self) -> None:
        self.assertEqual(merge_intervals([(-5, -1), (-2, 0)]), [(-5, 0)])

    def test_accepts_lists_and_generators(self) -> None:
        self.assertEqual(merge_intervals(([a, a + 1] for a in (4, 0))), [(0, 1), (4, 5)])

    def test_does_not_mutate_input(self) -> None:
        data = [(4, 6), (1, 5)]
        merge_intervals(data)
        self.assertEqual(data, [(4, 6), (1, 5)])

    def test_output_is_deterministic(self) -> None:
        data = [(9, 11), (1, 3), (2, 4), (6, 6)]
        self.assertEqual(merge_intervals(data), merge_intervals(list(reversed(data))))

    def test_rejects_start_after_end(self) -> None:
        with self.assertRaisesRegex(ValueError, "interval 1 start 5 is greater than end 2"):
            merge_intervals([(0, 1), (5, 2)])

    def test_rejects_wrong_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly 2 items"):
            merge_intervals([(1, 2, 3)])

    def test_rejects_non_sequence_item(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([5])  # type: ignore[list-item]

    def test_rejects_string_item(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(["12"])

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("12")

    def test_rejects_float_bounds(self) -> None:
        with self.assertRaisesRegex(TypeError, "interval 0 end must be an int"):
            merge_intervals([(1, 2.5)])  # type: ignore[list-item]

    def test_rejects_bool_bounds(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(True, 3)])


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], 0, 10), [(0, 10)])

    def test_gaps_between_and_around(self) -> None:
        self.assertEqual(find_gaps([(2, 3), (6, 7)], 0, 10), [(0, 1), (4, 5), (8, 10)])

    def test_fully_covered_window(self) -> None:
        self.assertEqual(find_gaps([(0, 4), (3, 10)], 0, 10), [])

    def test_adjacent_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([(0, 4), (5, 10)], 0, 10), [])

    def test_intervals_clipped_to_window(self) -> None:
        self.assertEqual(find_gaps([(-5, 2), (8, 20)], 0, 10), [(3, 7)])

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([(-10, -1), (11, 15)], 0, 10), [(0, 10)])

    def test_interval_ending_at_window_end(self) -> None:
        self.assertEqual(find_gaps([(5, 10)], 0, 10), [(0, 4)])

    def test_single_point_window(self) -> None:
        self.assertEqual(find_gaps([], 4, 4), [(4, 4)])
        self.assertEqual(find_gaps([(4, 4)], 4, 4), [])

    def test_single_point_gap(self) -> None:
        self.assertEqual(find_gaps([(0, 4), (6, 10)], 0, 10), [(5, 5)])

    def test_unsorted_overlapping_input(self) -> None:
        self.assertEqual(find_gaps([(7, 8), (1, 3), (2, 4)], 0, 9), [(0, 0), (5, 6), (9, 9)])

    def test_negative_window(self) -> None:
        self.assertEqual(find_gaps([(-3, -2)], -5, -1), [(-5, -4), (-1, -1)])

    def test_rejects_window_start_after_end(self) -> None:
        with self.assertRaisesRegex(ValueError, "window start 5 is greater than end 4"):
            find_gaps([], 5, 4)

    def test_rejects_non_int_window(self) -> None:
        with self.assertRaisesRegex(TypeError, "start must be an int"):
            find_gaps([], 0.0, 4)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "end must be an int"):
            find_gaps([], 0, False)

    def test_rejects_invalid_interval(self) -> None:
        with self.assertRaises(ValueError):
            find_gaps([(3, 1)], 0, 10)


if __name__ == "__main__":
    unittest.main()
