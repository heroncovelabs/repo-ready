from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d30b_interval_merge_189 import (
    Interval,
    IntervalError,
    MergeReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_intervals,
    parse_timestamp,
    subtract_intervals,
    summarize,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


# --- Interval -----------------------------------------------------------------


def test_interval_duration_and_ordering() -> None:
    assert iv(1, 3).duration == timedelta(hours=2)
    assert sorted([iv(2, 3), iv(1, 4), iv(1, 2)]) == [iv(1, 2), iv(1, 4), iv(2, 3)]


def test_interval_normalises_equivalent_utc_tzinfo() -> None:
    interval = Interval(
        datetime(2024, 1, 1, 1, tzinfo=timezone(timedelta(0), "Zulu")),
        datetime(2024, 1, 1, 2, tzinfo=timezone(timedelta(0))),
    )
    assert interval.start.tzinfo is UTC
    assert interval.end.tzinfo is UTC
    assert interval == iv(1, 2)


def test_interval_accepts_smallest_positive_length() -> None:
    start = at(0)
    assert Interval(start, start + timedelta(microseconds=1)).duration == timedelta(
        microseconds=1
    )


@pytest.mark.parametrize("start, end", [(at(1), at(1)), (at(2), at(1))])
def test_interval_rejects_empty_or_reversed(start: datetime, end: datetime) -> None:
    with pytest.raises(IntervalError, match="before end"):
        Interval(start, end)


def test_interval_rejects_naive_datetime() -> None:
    with pytest.raises(IntervalError, match="timezone-aware"):
        Interval(datetime(2024, 1, 1, 1), at(2))
    with pytest.raises(IntervalError, match="timezone-aware"):
        Interval(at(1), datetime(2024, 1, 1, 2))


@pytest.mark.parametrize("offset", [timedelta(hours=1), timedelta(hours=-5), timedelta(seconds=1)])
def test_interval_rejects_non_utc_offset(offset: timedelta) -> None:
    other = datetime(2024, 1, 1, 9, tzinfo=timezone(offset))
    with pytest.raises(IntervalError, match="must be UTC"):
        Interval(other, other + timedelta(hours=1))


@pytest.mark.parametrize("bad", ["2024-01-01T00:00:00Z", 0, None, datetime(2024, 1, 1).date()])
def test_interval_rejects_non_datetime(bad: object) -> None:
    with pytest.raises(TypeError, match="start must be a datetime"):
        Interval(bad, at(1))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="end must be a datetime"):
        Interval(at(1), bad)  # type: ignore[arg-type]


def test_interval_is_frozen() -> None:
    with pytest.raises(AttributeError):
        iv(1, 2).start = at(0)  # type: ignore[misc]


# --- merge / gaps / totals ----------------------------------------------------


def test_empty_inputs() -> None:
    assert merge_intervals([]) == ()
    assert find_gaps([]) == ()
    assert total_duration([]) == timedelta(0)
    assert summarize([]) == MergeReport((), (), timedelta(0), timedelta(0))
    assert intersect_intervals([], [iv(1, 2)]) == ()
    assert intersect_intervals([iv(1, 2)], []) == ()
    assert subtract_intervals([], [iv(1, 2)]) == ()
    assert subtract_intervals([iv(1, 2)], []) == (iv(1, 2),)


def test_merge_overlapping_touching_and_nested() -> None:
    merged = merge_intervals([iv(5, 6), iv(1, 3), iv(2, 4), iv(4, 5), iv(8, 10), iv(8, 9)])
    assert merged == (iv(1, 6), iv(8, 10))


def test_merge_is_independent_of_input_order() -> None:
    items = [iv(7, 9), iv(1, 2), iv(3, 5), iv(4, 6), iv(1, 2)]
    expected = (iv(1, 2), iv(3, 6), iv(7, 9))
    assert merge_intervals(items) == expected
    assert merge_intervals(reversed(items)) == expected
    assert merge_intervals(iter(items)) == expected


def test_merge_keeps_one_microsecond_gap() -> None:
    first = Interval(at(1), at(2))
    second = Interval(at(2) + timedelta(microseconds=1), at(3))
    assert merge_intervals([second, first]) == (first, second)
    assert find_gaps([first, second]) == (Interval(at(2), at(2) + timedelta(microseconds=1)),)


def test_touching_intervals_report_no_gap() -> None:
    assert find_gaps([iv(1, 2), iv(2, 3)]) == ()


def test_find_gaps_reports_exact_holes() -> None:
    assert find_gaps([iv(9, 10), iv(1, 3), iv(2, 4), iv(6, 7)]) == (iv(4, 6), iv(7, 9))


def test_total_duration_counts_overlap_once() -> None:
    assert total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]) == timedelta(hours=4)


def test_summarize_reports_merged_gaps_and_totals() -> None:
    report = summarize([iv(1, 2), iv(5, 8), iv(3, 4), iv(7, 9)])
    assert report.merged == (iv(1, 2), iv(3, 4), iv(5, 9))
    assert report.gaps == (iv(2, 3), iv(4, 5))
    assert report.covered == timedelta(hours=6)
    assert report.gap_total == timedelta(hours=2)


def test_merge_across_datetime_extremes() -> None:
    low = datetime.min.replace(tzinfo=UTC)
    high = datetime.max.replace(tzinfo=UTC)
    assert merge_intervals([Interval(low, at(0)), Interval(at(0), high)]) == (
        Interval(low, high),
    )


# --- intersect ----------------------------------------------------------------


def test_intersect_basic_overlap() -> None:
    assert intersect_intervals([iv(1, 5)], [iv(3, 8)]) == (iv(3, 5),)


def test_intersect_multiple_pieces_and_unsorted_input() -> None:
    left = [iv(10, 12), iv(1, 4), iv(6, 9)]
    right = [iv(8, 11), iv(3, 7)]
    assert intersect_intervals(left, right) == (iv(3, 4), iv(6, 7), iv(8, 9), iv(10, 11))


def test_intersect_touching_is_empty() -> None:
    assert intersect_intervals([iv(1, 2)], [iv(2, 3)]) == ()


def test_intersect_disjoint_is_empty() -> None:
    assert intersect_intervals([iv(1, 2)], [iv(5, 6)]) == ()


def test_intersect_is_symmetric() -> None:
    left = [iv(1, 3), iv(5, 9)]
    right = [iv(2, 6), iv(8, 10)]
    assert intersect_intervals(left, right) == intersect_intervals(right, left)


def test_intersect_merges_overlapping_inputs_first() -> None:
    assert intersect_intervals([iv(1, 3), iv(2, 5)], [iv(0, 10)]) == (iv(1, 5),)


# --- subtract -----------------------------------------------------------------


def test_subtract_middle_splits_interval() -> None:
    assert subtract_intervals([iv(1, 10)], [iv(3, 5)]) == (iv(1, 3), iv(5, 10))


def test_subtract_edges_and_touching() -> None:
    assert subtract_intervals([iv(2, 8)], [iv(1, 3), iv(7, 9)]) == (iv(3, 7),)
    assert subtract_intervals([iv(2, 4)], [iv(1, 2), iv(4, 5)]) == (iv(2, 4),)


def test_subtract_full_cover_is_empty() -> None:
    assert subtract_intervals([iv(2, 4), iv(5, 6)], [iv(1, 7)]) == ()
    assert subtract_intervals([iv(2, 4)], [iv(2, 4)]) == ()


def test_subtract_cut_spanning_multiple_base_pieces() -> None:
    base = [iv(1, 3), iv(4, 6), iv(7, 9)]
    removal = [iv(2, 5), iv(8, 10)]
    assert subtract_intervals(base, removal) == (iv(1, 2), iv(5, 6), iv(7, 8))


def test_subtract_many_cuts_inside_one_piece_unsorted() -> None:
    assert subtract_intervals([iv(0, 10)], [iv(7, 8), iv(1, 2), iv(4, 5)]) == (
        iv(0, 1),
        iv(2, 4),
        iv(5, 7),
        iv(8, 10),
    )


def test_subtract_and_intersect_partition_base() -> None:
    base = [iv(0, 4), iv(6, 12)]
    other = [iv(2, 7), iv(9, 10)]
    kept = subtract_intervals(base, other)
    shared = intersect_intervals(base, other)
    assert merge_intervals(kept + shared) == merge_intervals(base)
    assert intersect_intervals(kept, shared) == ()
    assert total_duration(kept) + total_duration(shared) == total_duration(base)


# --- invalid collections ------------------------------------------------------


@pytest.mark.parametrize("bad", [None, 5, "abc", b"abc", {"start": "x", "end": "y"}, iv(1, 2)])
def test_operations_reject_non_iterable_collections(bad: object) -> None:
    with pytest.raises(TypeError, match="iterable of Interval"):
        merge_intervals(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="left must be"):
        intersect_intervals(bad, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="removal must be"):
        subtract_intervals([], bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [(at(1), at(2)), None, {"start": "a", "end": "b"}])
def test_operations_reject_non_interval_items(bad: object) -> None:
    with pytest.raises(TypeError, match=r"intervals\[1\] must be an Interval"):
        merge_intervals([iv(1, 2), bad])  # type: ignore[list-item]
    with pytest.raises(TypeError, match=r"right\[0\] must be an Interval"):
        intersect_intervals([iv(1, 2)], [bad])  # type: ignore[list-item]
    with pytest.raises(TypeError, match=r"base\[0\] must be an Interval"):
        subtract_intervals([bad], [])  # type: ignore[list-item]


# --- parsing ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2024-02-29T23:59:59Z", datetime(2024, 2, 29, 23, 59, 59, tzinfo=UTC)),
        ("0001-01-01T00:00:00Z", datetime(1, 1, 1, tzinfo=UTC)),
        ("9999-12-31T23:59:59.999999Z", datetime.max.replace(tzinfo=UTC)),
        ("2024-01-01T00:00:00+00:00", datetime(2024, 1, 1, tzinfo=UTC)),
        ("2024-01-01T00:00:00.5Z", datetime(2024, 1, 1, 0, 0, 0, 500000, tzinfo=UTC)),
        ("2024-01-01T00:00:00.000123Z", datetime(2024, 1, 1, 0, 0, 0, 123, tzinfo=UTC)),
    ],
)
def test_parse_timestamp_valid(text: str, expected: datetime) -> None:
    parsed = parse_timestamp(text)
    assert parsed == expected
    assert parsed.tzinfo is UTC


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01",
        "2024-01-01T00:00:00",
        "2024-01-01 00:00:00Z",
        "2024-01-01t00:00:00Z",
        "2024-01-01T00:00:00z",
        "2024-01-01T00:00:00Z\n",
        " 2024-01-01T00:00:00Z",
        "2024-01-01T00:00:00+01:00",
        "2024-01-01T00:00:00-00:00",
        "2024-01-01T00:00:00.Z",
        "2024-01-01T00:00:00.1234567Z",
        "2024-1-01T00:00:00Z",
        "2024-01-01T00:00Z",
        "+2024-01-01T00:00:00Z",
        "２０２４-01-01T00:00:00Z",
    ],
)
def test_parse_timestamp_rejects_bad_format(text: str) -> None:
    with pytest.raises(IntervalError, match="invalid UTC timestamp"):
        parse_timestamp(text)


@pytest.mark.parametrize(
    "text",
    [
        "0000-01-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2024-13-01T00:00:00Z",
        "2024-01-00T00:00:00Z",
        "2024-01-32T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T00:60:00Z",
        "2024-01-01T00:00:60Z",
    ],
)
def test_parse_timestamp_rejects_out_of_range_fields(text: str) -> None:
    with pytest.raises(IntervalError, match="invalid UTC timestamp"):
        parse_timestamp(text)


@pytest.mark.parametrize("bad", [None, 0, b"2024-01-01T00:00:00Z", at(1)])
def test_parse_timestamp_rejects_non_string(bad: object) -> None:
    with pytest.raises(TypeError, match="must be a str"):
        parse_timestamp(bad)  # type: ignore[arg-type]


def test_parse_interval_valid() -> None:
    record = {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"}
    assert parse_interval(record) == iv(1, 2)


@pytest.mark.parametrize(
    "record, message",
    [
        ({}, "missing"),
        ({"start": "2024-01-01T01:00:00Z"}, "missing"),
        (
            {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z", "note": "x"},
            "unexpected",
        ),
        ({"begin": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"}, "unexpected"),
        ({"start": "2024-01-01T02:00:00Z", "end": "2024-01-01T02:00:00Z"}, "before end"),
        ({"start": "2024-01-01T03:00:00Z", "end": "2024-01-01T02:00:00Z"}, "before end"),
        ({"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T25:00:00Z"}, "invalid UTC"),
        ({"start": "", "end": "2024-01-01T02:00:00Z"}, "invalid UTC"),
    ],
)
def test_parse_interval_rejects_malformed_record(record: dict[str, str], message: str) -> None:
    with pytest.raises(IntervalError, match=message):
        parse_interval(record)


@pytest.mark.parametrize("bad", [None, ["2024-01-01T01:00:00Z", "2024-01-01T02:00:00Z"], "x"])
def test_parse_interval_rejects_non_mapping(bad: object) -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        parse_interval(bad)  # type: ignore[arg-type]


def test_parse_interval_rejects_non_string_values() -> None:
    with pytest.raises(TypeError, match="must be a str"):
        parse_interval({"start": at(1), "end": "2024-01-01T02:00:00Z"})  # type: ignore[dict-item]


def test_parse_intervals_preserves_order_and_round_trips() -> None:
    records = [
        {"start": "2024-01-01T05:00:00Z", "end": "2024-01-01T06:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"},
    ]
    parsed = parse_intervals(records)
    assert parsed == (iv(5, 6), iv(1, 2))
    assert parse_intervals([]) == ()
    assert find_gaps(parsed) == (iv(2, 5),)


def test_parse_intervals_reports_failing_index() -> None:
    records = [
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"},
        {"start": "2024-01-01T03:00:00Z"},
    ]
    with pytest.raises(IntervalError, match="record 1: "):
        parse_intervals(records)
    with pytest.raises(TypeError, match="record 0: "):
        parse_intervals([None])  # type: ignore[list-item]


@pytest.mark.parametrize("bad", [None, "abc", {"start": "a", "end": "b"}])
def test_parse_intervals_rejects_non_iterable(bad: object) -> None:
    with pytest.raises(TypeError, match="iterable of mappings"):
        parse_intervals(bad)  # type: ignore[arg-type]
