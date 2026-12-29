from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d29a_interval_merge_009 import (
    Interval,
    gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2024, 1, 1, tzinfo=UTC)


def span(start: int, end: int) -> Interval:
    return Interval(BASE + timedelta(hours=start), BASE + timedelta(hours=end))


def pairs(items: list[Interval]) -> list[tuple[datetime, datetime]]:
    return [(item.start, item.end) for item in items]


def test_interval_is_utc_half_open_value_and_duration_is_exact() -> None:
    item = span(1, 3)
    assert item.duration == timedelta(hours=2)
    assert span(1, 1).duration == timedelta(0)
    assert item.start == BASE + timedelta(hours=1)


@pytest.mark.parametrize(
    "start,end",
    [
        (datetime(2024, 1, 1), BASE),
        (BASE, datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=1)))),
        (BASE + timedelta(hours=1), BASE),
        ("2024-01-01", BASE),
        (BASE, None),
        (True, BASE),
    ],
)
def test_interval_rejects_bad_endpoints(start, end) -> None:
    with pytest.raises(ValueError):
        Interval(start, end)


def test_merge_sorts_and_merges_overlaps_touching_and_duplicates() -> None:
    assert pairs(merge_intervals([span(4, 5), span(0, 2), span(2, 4), span(1, 3), span(4, 5)])) == [
        (BASE, BASE + timedelta(hours=5))
    ]


def test_merge_empty_input_and_empty_intervals() -> None:
    assert merge_intervals([]) == []
    assert merge_intervals([span(2, 2), span(1, 1)]) == []


def test_intersection_handles_multiple_sets_and_touching_boundaries() -> None:
    result = intersect_intervals([span(0, 4), span(5, 8)], [span(2, 6), span(8, 9)])
    assert pairs(result) == [(BASE + timedelta(hours=2), BASE + timedelta(hours=4)),
                             (BASE + timedelta(hours=5), BASE + timedelta(hours=6))]
    assert intersect_intervals([], [span(0, 2)]) == []
    assert intersect_intervals([span(0, 1)], [span(1, 2)]) == []


def test_subtraction_returns_exact_remaining_fragments() -> None:
    assert pairs(subtract_intervals([span(0, 10)], [span(2, 4), span(6, 12)])) == [
        (BASE, BASE + timedelta(hours=2)),
        (BASE + timedelta(hours=4), BASE + timedelta(hours=6)),
    ]
    assert subtract_intervals([], [span(0, 1)]) == []
    assert pairs(subtract_intervals([span(0, 2)], [])) == [(BASE, BASE + timedelta(hours=2))]
    assert subtract_intervals([span(0, 2)], [span(0, 2)]) == []


def test_gaps_reports_internal_and_bounded_edge_gaps() -> None:
    covered = [span(2, 3), span(5, 7)]
    assert pairs(gaps(covered)) == [(BASE + timedelta(hours=3), BASE + timedelta(hours=5))]
    assert pairs(gaps(covered, span(0, 9))) == [
        (BASE, BASE + timedelta(hours=2)),
        (BASE + timedelta(hours=3), BASE + timedelta(hours=5)),
        (BASE + timedelta(hours=7), BASE + timedelta(hours=9)),
    ]
    assert pairs(gaps([], span(0, 2))) == [(BASE, BASE + timedelta(hours=2))]
    assert gaps([], span(1, 1)) == []
    assert gaps([span(-2, 4)], span(0, 2)) == []


def test_total_duration_counts_union_once_and_is_exact() -> None:
    assert total_duration([span(0, 3), span(2, 5), span(7, 8)]) == timedelta(hours=6)
    assert total_duration([]) == timedelta(0)


@pytest.mark.parametrize("bad", [None, 5, "abc", [span(0, 1), (BASE,)], [(BASE, BASE, BASE)], [(BASE, "end")], [False]])
def test_merge_rejects_bad_collections_and_records(bad) -> None:
    with pytest.raises(ValueError):
        merge_intervals(bad)


def test_all_operands_are_validated_even_when_other_operand_is_empty() -> None:
    with pytest.raises(ValueError):
        intersect_intervals([], ["bad"])
    with pytest.raises(ValueError):
        subtract_intervals([], ["bad"])
    with pytest.raises(ValueError):
        gaps([], bounds=(BASE, BASE - timedelta(seconds=1)))


def test_inputs_accept_endpoint_pairs_and_are_not_mutated() -> None:
    raw = [(BASE + timedelta(hours=2), BASE + timedelta(hours=3)),
           (BASE, BASE + timedelta(hours=1))]
    original = list(raw)
    assert pairs(merge_intervals(raw)) == [
        (BASE, BASE + timedelta(hours=1)),
        (BASE + timedelta(hours=2), BASE + timedelta(hours=3)),
    ]
    assert raw == original
