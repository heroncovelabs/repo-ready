import pytest

from repo_ready.interval_schedule_merger_c23p1 import find_gaps, merge_intervals


class TestMergeIntervals:
    def test_empty_input(self) -> None:
        assert merge_intervals([]) == []

    def test_single_interval(self) -> None:
        assert merge_intervals([(3, 7)]) == [(3, 7)]

    def test_single_point_interval(self) -> None:
        assert merge_intervals([(4, 4)]) == [(4, 4)]

    def test_disjoint_intervals_are_sorted(self) -> None:
        assert merge_intervals([(10, 12), (1, 3), (5, 6)]) == [(1, 3), (5, 6), (10, 12)]

    def test_overlapping_intervals_merge(self) -> None:
        assert merge_intervals([(1, 5), (3, 8), (10, 11)]) == [(1, 8), (10, 11)]

    def test_shared_endpoint_merges(self) -> None:
        assert merge_intervals([(1, 3), (3, 6)]) == [(1, 6)]

    def test_adjacent_intervals_stay_separate(self) -> None:
        assert merge_intervals([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]

    def test_contained_interval_absorbed(self) -> None:
        assert merge_intervals([(1, 10), (2, 3), (4, 9)]) == [(1, 10)]

    def test_duplicates_collapse(self) -> None:
        assert merge_intervals([(2, 4), (2, 4), (2, 4)]) == [(2, 4)]

    def test_negative_bounds(self) -> None:
        assert merge_intervals([(-5, -1), (-3, 2)]) == [(-5, 2)]

    def test_chain_merges_transitively(self) -> None:
        assert merge_intervals([(5, 7), (1, 3), (3, 5)]) == [(1, 7)]

    def test_accepts_lists_and_generators(self) -> None:
        assert merge_intervals(iter([[1, 2], [2, 3]])) == [(1, 3)]

    def test_output_is_independent_of_input_order(self) -> None:
        data = [(8, 9), (1, 4), (3, 5), (9, 12), (20, 20)]
        expected = [(1, 5), (8, 12), (20, 20)]
        assert merge_intervals(data) == expected
        assert merge_intervals(list(reversed(data))) == expected

    def test_input_not_mutated(self) -> None:
        data = [(5, 6), (1, 2)]
        merge_intervals(data)
        assert data == [(5, 6), (1, 2)]

    def test_rejects_reversed_bounds(self) -> None:
        with pytest.raises(ValueError, match="index 1"):
            merge_intervals([(1, 2), (5, 3)])

    @pytest.mark.parametrize("item", [(1,), (1, 2, 3), ()])
    def test_rejects_wrong_length(self, item: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="exactly 2"):
            merge_intervals([item])

    @pytest.mark.parametrize("item", [5, None, "12", {1: 2}])
    def test_rejects_non_pair_items(self, item: object) -> None:
        with pytest.raises(TypeError, match="pair"):
            merge_intervals([item])  # type: ignore[list-item]

    @pytest.mark.parametrize("item", [(1.0, 2), (1, "2"), (True, 3), (0, None)])
    def test_rejects_non_int_bounds(self, item: tuple[object, object]) -> None:
        with pytest.raises(TypeError, match="must be an int"):
            merge_intervals([item])  # type: ignore[list-item]

    @pytest.mark.parametrize("intervals", [None, 42, "1-2"])
    def test_rejects_non_iterable_input(self, intervals: object) -> None:
        with pytest.raises(TypeError, match="iterable"):
            merge_intervals(intervals)  # type: ignore[arg-type]


class TestFindGaps:
    def test_no_intervals_whole_window_is_gap(self) -> None:
        assert find_gaps([], 0, 10) == [(0, 10)]

    def test_single_point_window(self) -> None:
        assert find_gaps([], 5, 5) == [(5, 5)]
        assert find_gaps([(5, 5)], 5, 5) == []

    def test_gaps_between_intervals(self) -> None:
        assert find_gaps([(2, 3), (6, 7)], 0, 10) == [(0, 1), (4, 5), (8, 10)]

    def test_fully_covered_window(self) -> None:
        assert find_gaps([(0, 4), (3, 10)], 0, 10) == []

    def test_interval_covers_beyond_window(self) -> None:
        assert find_gaps([(-100, 100)], 0, 10) == []

    def test_adjacent_intervals_leave_no_gap(self) -> None:
        assert find_gaps([(0, 4), (5, 10)], 0, 10) == []

    def test_one_integer_gap(self) -> None:
        assert find_gaps([(0, 4), (6, 10)], 0, 10) == [(5, 5)]

    def test_intervals_clipped_at_window_edges(self) -> None:
        assert find_gaps([(-5, 2), (8, 15)], 0, 10) == [(3, 7)]

    def test_intervals_outside_window_ignored(self) -> None:
        assert find_gaps([(-10, -1), (11, 20)], 0, 10) == [(0, 10)]

    def test_interval_touching_window_start(self) -> None:
        assert find_gaps([(-3, 0)], 0, 5) == [(1, 5)]

    def test_interval_touching_window_end(self) -> None:
        assert find_gaps([(5, 9)], 0, 5) == [(0, 4)]

    def test_unsorted_overlapping_input(self) -> None:
        assert find_gaps([(7, 8), (1, 3), (2, 4)], 1, 9) == [(5, 6), (9, 9)]

    def test_negative_window(self) -> None:
        assert find_gaps([(-7, -5)], -10, -1) == [(-10, -8), (-4, -1)]

    def test_deterministic_across_calls(self) -> None:
        data = [(4, 6), (1, 1), (9, 9)]
        assert find_gaps(data, 0, 10) == find_gaps(list(reversed(data)), 0, 10)

    def test_rejects_reversed_window(self) -> None:
        with pytest.raises(ValueError, match="window_start"):
            find_gaps([], 10, 0)

    @pytest.mark.parametrize(
        ("start", "end"), [(0.0, 10), (0, "10"), (False, 10), (0, None)]
    )
    def test_rejects_non_int_window(self, start: object, end: object) -> None:
        with pytest.raises(TypeError, match="window_"):
            find_gaps([], start, end)  # type: ignore[arg-type]

    def test_propagates_invalid_interval_errors(self) -> None:
        with pytest.raises(ValueError, match="start 4 > end 2"):
            find_gaps([(4, 2)], 0, 10)
        with pytest.raises(TypeError):
            find_gaps([("a", 2)], 0, 10)  # type: ignore[list-item]
