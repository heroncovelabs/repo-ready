import random

import pytest

from repo_ready.interval_schedule_merger_a23p1 import find_gaps, merge_intervals


# --- merge_intervals: happy paths -------------------------------------------


def test_merge_empty_input_returns_empty_list():
    assert merge_intervals([]) == []


def test_merge_single_interval_is_unchanged():
    assert merge_intervals([(2, 5)]) == [(2, 5)]


def test_merge_single_point_interval():
    assert merge_intervals([(7, 7)]) == [(7, 7)]


def test_merge_disjoint_intervals_stay_separate_and_sorted():
    assert merge_intervals([(10, 12), (1, 3)]) == [(1, 3), (10, 12)]


def test_merge_overlapping_intervals():
    assert merge_intervals([(1, 5), (4, 8)]) == [(1, 8)]


def test_merge_nested_interval_is_absorbed():
    assert merge_intervals([(1, 10), (3, 4)]) == [(1, 10)]


def test_merge_chain_of_overlaps_collapses_to_one():
    assert merge_intervals([(1, 2), (2, 4), (3, 6), (5, 9)]) == [(1, 9)]


def test_merge_adjacent_integer_intervals_are_combined():
    # 1..3 and 4..6 cover the contiguous integers 1..6.
    assert merge_intervals([(1, 3), (4, 6)]) == [(1, 6)]


def test_merge_one_integer_gap_is_not_combined():
    assert merge_intervals([(1, 3), (5, 6)]) == [(1, 3), (5, 6)]


def test_merge_duplicates_collapse():
    assert merge_intervals([(2, 4), (2, 4), (2, 4)]) == [(2, 4)]


def test_merge_negative_and_zero_bounds():
    assert merge_intervals([(0, 0), (-5, -3), (-4, 1)]) == [(-5, 1)]


def test_merge_accepts_lists_and_generators():
    assert merge_intervals([[1, 2], [2, 3]]) == [(1, 3)]
    assert merge_intervals(iter([(5, 6), (1, 2)])) == [(1, 2), (5, 6)]


def test_merge_output_is_independent_of_input_order():
    base = [(1, 2), (6, 7), (2, 4), (10, 10), (9, 9)]
    expected = [(1, 4), (6, 7), (9, 10)]
    assert merge_intervals(base) == expected
    assert merge_intervals(list(reversed(base))) == expected
    assert merge_intervals(sorted(base, key=lambda p: -p[1])) == expected


def test_merge_does_not_mutate_input():
    data = [(5, 9), (1, 3), (2, 6)]
    snapshot = list(data)
    merge_intervals(data)
    assert data == snapshot


def test_merge_returns_tuples():
    assert all(isinstance(p, tuple) for p in merge_intervals([[1, 2]]))


# --- merge_intervals: error paths --------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        (1,),
        (1, 2, 3),
        "ab",
        None,
        5,
        (1, None),
        (1.0, 2),
        (1, "2"),
        (True, 2),
        (1, False),
    ],
)
def test_merge_rejects_malformed_intervals(bad):
    with pytest.raises(TypeError):
        merge_intervals([(0, 1), bad])


def test_merge_rejects_reversed_interval():
    with pytest.raises(ValueError):
        merge_intervals([(3, 1)])


def test_merge_rejects_non_iterable_input():
    with pytest.raises(TypeError):
        merge_intervals(42)  # type: ignore[arg-type]


# --- find_gaps: happy paths --------------------------------------------------


def test_gaps_no_intervals_is_whole_window():
    assert find_gaps([], 1, 10) == [(1, 10)]


def test_gaps_single_point_window_uncovered():
    assert find_gaps([], 4, 4) == [(4, 4)]


def test_gaps_fully_covered_window_has_no_gaps():
    assert find_gaps([(0, 10)], 2, 8) == []


def test_gaps_window_exactly_equal_to_interval():
    assert find_gaps([(2, 5)], 2, 5) == []


def test_gaps_between_disjoint_intervals():
    assert find_gaps([(2, 3), (7, 8)], 0, 10) == [(0, 1), (4, 6), (9, 10)]


def test_gaps_leading_and_trailing_only():
    assert find_gaps([(3, 4)], 0, 6) == [(0, 2), (5, 6)]


def test_gaps_adjacent_intervals_leave_no_gap_between_them():
    assert find_gaps([(1, 3), (4, 6)], 1, 6) == []


def test_gaps_single_integer_hole_is_reported():
    assert find_gaps([(1, 3), (5, 7)], 1, 7) == [(4, 4)]


def test_gaps_intervals_outside_window_are_ignored():
    assert find_gaps([(-10, -5), (20, 30)], 0, 10) == [(0, 10)]


def test_gaps_intervals_clipped_to_window():
    assert find_gaps([(-5, 2), (8, 20)], 0, 10) == [(3, 7)]


def test_gaps_interval_covering_window_start_only():
    assert find_gaps([(-3, 0)], 0, 4) == [(1, 4)]


def test_gaps_overlapping_unsorted_input_is_handled():
    intervals = [(6, 9), (1, 3), (2, 4), (12, 12)]
    assert find_gaps(intervals, 0, 12) == [(0, 0), (5, 5), (10, 11)]


def test_gaps_are_deterministic_across_input_orders():
    intervals = [(6, 9), (1, 3), (2, 4), (12, 12)]
    expected = find_gaps(intervals, 0, 12)
    assert find_gaps(list(reversed(intervals)), 0, 12) == expected


def test_gaps_do_not_mutate_input():
    data = [(6, 9), (1, 3)]
    snapshot = list(data)
    find_gaps(data, 0, 10)
    assert data == snapshot


def test_gaps_accepts_generator_input():
    assert find_gaps(iter([(1, 2)]), 0, 3) == [(0, 0), (3, 3)]


def test_gaps_and_merge_are_consistent():
    intervals = [(1, 4), (6, 6), (9, 12)]
    gaps = find_gaps(intervals, 0, 15)
    merged = merge_intervals(intervals)
    covered = {n for s, e in merged for n in range(s, e + 1)}
    gap_points = {n for s, e in gaps for n in range(s, e + 1)}
    assert covered.isdisjoint(gap_points)
    assert covered | gap_points == set(range(0, 16))


def test_gaps_match_brute_force_model_on_random_cases():
    rng = random.Random(20240601)
    for _ in range(300):
        count = rng.randint(0, 6)
        intervals = []
        for _ in range(count):
            a = rng.randint(-5, 25)
            b = rng.randint(a, min(a + 8, 25))
            intervals.append((a, b))
        w_start = rng.randint(-3, 20)
        w_end = rng.randint(w_start, 24)

        covered = {n for s, e in intervals for n in range(s, e + 1)}
        expected = []
        run_start = None
        for n in range(w_start, w_end + 1):
            if n in covered:
                if run_start is not None:
                    expected.append((run_start, n - 1))
                    run_start = None
            elif run_start is None:
                run_start = n
        if run_start is not None:
            expected.append((run_start, w_end))

        assert find_gaps(intervals, w_start, w_end) == expected


# --- find_gaps: error paths --------------------------------------------------


def test_gaps_rejects_reversed_window():
    with pytest.raises(ValueError):
        find_gaps([], 5, 1)


@pytest.mark.parametrize(
    "start, end",
    [(None, 5), (0, None), (0.0, 5), (0, 5.0), ("0", 5), (True, 5), (0, False)],
)
def test_gaps_rejects_non_int_window_bounds(start, end):
    with pytest.raises(TypeError):
        find_gaps([], start, end)


def test_gaps_rejects_malformed_interval():
    with pytest.raises(TypeError):
        find_gaps([(1, 2, 3)], 0, 5)


def test_gaps_rejects_reversed_interval():
    with pytest.raises(ValueError):
        find_gaps([(4, 2)], 0, 5)


def test_gaps_rejects_non_int_interval_bound():
    with pytest.raises(TypeError):
        find_gaps([(1, 2.5)], 0, 5)
