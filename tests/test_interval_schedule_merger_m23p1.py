import unittest

from repo_ready.interval_schedule_merger_m23p1 import find_gaps, merge_intervals


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([(2, 5)]), [(2, 5)])

    def test_single_point_interval(self) -> None:
        self.assertEqual(merge_intervals([(4, 4)]), [(4, 4)])

    def test_overlapping_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([(1, 4), (3, 8)]), [(1, 8)])

    def test_shared_endpoint_merges(self) -> None:
        self.assertEqual(merge_intervals([(1, 3), (3, 6)]), [(1, 6)])

    def test_adjacent_intervals_do_not_merge(self) -> None:
        self.assertEqual(merge_intervals([(1, 2), (3, 4)]), [(1, 2), (3, 4)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(merge_intervals([(1, 10), (3, 4)]), [(1, 10)])

    def test_disjoint_intervals_sorted(self) -> None:
        self.assertEqual(merge_intervals([(10, 12), (1, 2), (5, 6)]), [(1, 2), (5, 6), (10, 12)])

    def test_unsorted_chain_merges(self) -> None:
        self.assertEqual(merge_intervals([(5, 9), (1, 3), (2, 6)]), [(1, 9)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([(1, 2), (1, 2), (1, 2)]), [(1, 2)])

    def test_negative_and_list_inputs(self) -> None:
        self.assertEqual(merge_intervals([[-5, -1], [-2, 3]]), [(-5, 3)])

    def test_generator_input(self) -> None:
        self.assertEqual(merge_intervals((a, a + 1) for a in (0, 1, 5)), [(0, 2), (5, 6)])

    def test_output_is_deterministic(self) -> None:
        items = [(7, 8), (1, 3), (2, 4)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))

    def test_malformed_interval_raises(self) -> None:
        bad_items = [
            (1,),
            (1, 2, 3),
            "ab",
            None,
            (1, "2"),
            (1.0, 2),
            (True, 2),
            (1, None),
            (5, 2),
        ]
        for item in bad_items:
            with self.subTest(item=item), self.assertRaises(ValueError):
                merge_intervals([item])


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_gives_whole_window(self) -> None:
        self.assertEqual(find_gaps([], 1, 10), [(1, 10)])

    def test_gaps_between_and_around_intervals(self) -> None:
        self.assertEqual(find_gaps([(0, 3), (5, 6)], 1, 10), [(4, 4), (7, 10)])

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([(0, 20)], 1, 10), [])

    def test_exact_cover_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([(1, 5), (6, 10)], 1, 10), [])

    def test_adjacent_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([(1, 2), (3, 4)], 1, 4), [])

    def test_gap_at_window_start(self) -> None:
        self.assertEqual(find_gaps([(3, 10)], 1, 10), [(1, 2)])

    def test_gap_at_window_end(self) -> None:
        self.assertEqual(find_gaps([(1, 7)], 1, 10), [(8, 10)])

    def test_single_point_gap(self) -> None:
        self.assertEqual(find_gaps([(1, 3), (5, 9)], 1, 9), [(4, 4)])

    def test_intervals_outside_window_are_ignored(self) -> None:
        self.assertEqual(find_gaps([(-10, -5), (20, 30)], 1, 10), [(1, 10)])

    def test_intervals_straddling_window_are_clipped(self) -> None:
        self.assertEqual(find_gaps([(-5, 2), (8, 20)], 1, 10), [(3, 7)])

    def test_window_of_one_point(self) -> None:
        self.assertEqual(find_gaps([], 4, 4), [(4, 4)])
        self.assertEqual(find_gaps([(4, 4)], 4, 4), [])

    def test_overlapping_inputs_merge_before_gaps(self) -> None:
        self.assertEqual(find_gaps([(1, 4), (2, 6), (9, 9)], 1, 10), [(7, 8), (10, 10)])

    def test_unsorted_input_gives_ascending_gaps(self) -> None:
        self.assertEqual(find_gaps([(8, 8), (2, 3)], 0, 10), [(0, 1), (4, 7), (9, 10)])

    def test_negative_window(self) -> None:
        self.assertEqual(find_gaps([(-3, -2)], -5, -1), [(-5, -4), (-1, -1)])

    def test_empty_window_start_after_end_raises(self) -> None:
        with self.assertRaises(ValueError):
            find_gaps([], 10, 1)

    def test_malformed_window_raises(self) -> None:
        for start, end in ((1.0, 5), (1, "5"), (True, 5), (None, 5), (1, None)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                find_gaps([], start, end)

    def test_malformed_interval_raises(self) -> None:
        with self.assertRaises(ValueError):
            find_gaps([(4, 2)], 1, 10)
        with self.assertRaises(ValueError):
            find_gaps([(1, 2, 3)], 1, 10)


if __name__ == "__main__":
    unittest.main()
