import unittest

from repo_ready.interval_schedule_merger_a23p1_d23m2_030 import (
    IntervalError,
    find_gaps,
    merge_intervals,
)


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_overlap_and_unsorted(self) -> None:
        self.assertEqual(merge_intervals([(5, 8), (1, 3), (2, 6)]), [(1, 8)])

    def test_touching_point_merges(self) -> None:
        self.assertEqual(merge_intervals([(1, 2), (2, 4)]), [(1, 4)])

    def test_adjacent_not_merged(self) -> None:
        self.assertEqual(merge_intervals([(1, 2), (3, 4)]), [(1, 2), (3, 4)])

    def test_contained_and_lists(self) -> None:
        self.assertEqual(merge_intervals([[1, 10], [2, 3]]), [(1, 10)])

    def test_single_point(self) -> None:
        self.assertEqual(merge_intervals([(3, 3)]), [(3, 3)])

    def test_input_not_mutated(self) -> None:
        data = [(3, 4), (1, 2)]
        merge_intervals(data)
        self.assertEqual(data, [(3, 4), (1, 2)])

    def test_invalid(self) -> None:
        for bad in ([(2, 1)], [(1,)], [(1, 2, 3)], [(1.0, 2)], [(True, 2)],
                    ["ab"], [None], "ab", None, [(1, "2")]):
            with self.assertRaises(IntervalError, msg=repr(bad)):
                merge_intervals(bad)  # type: ignore[arg-type]


class TestGaps(unittest.TestCase):
    def test_no_intervals(self) -> None:
        self.assertEqual(find_gaps([], 0, 10), [(0, 10)])

    def test_basic(self) -> None:
        self.assertEqual(
            find_gaps([(2, 3), (6, 7)], 0, 10), [(0, 1), (4, 5), (8, 10)]
        )

    def test_full_cover(self) -> None:
        self.assertEqual(find_gaps([(-5, 20)], 0, 10), [])

    def test_adjacent_has_no_gap(self) -> None:
        self.assertEqual(find_gaps([(0, 4), (5, 10)], 0, 10), [])

    def test_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([(-9, -1), (20, 30)], 0, 10), [(0, 10)])

    def test_clipping(self) -> None:
        self.assertEqual(find_gaps([(-3, 2), (9, 15)], 0, 10), [(3, 8)])

    def test_single_point_window(self) -> None:
        self.assertEqual(find_gaps([], 5, 5), [(5, 5)])
        self.assertEqual(find_gaps([(5, 5)], 5, 5), [])

    def test_invalid(self) -> None:
        with self.assertRaises(IntervalError):
            find_gaps([], 5, 4)
        with self.assertRaises(IntervalError):
            find_gaps([], 1.5, 4)  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            find_gaps([], 0, True)
        with self.assertRaises(IntervalError):
            find_gaps([(3, 1)], 0, 5)


if __name__ == "__main__":
    unittest.main()
