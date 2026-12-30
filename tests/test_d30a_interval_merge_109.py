from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d30a_interval_merge_109 import (
    Interval,
    IntervalError,
    MergeReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    summarize,
    total_duration,
)

UTC = timezone.utc


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(ts(start), ts(end))


# --- Interval -----------------------------------------------------------------


def test_interval_duration_and_ordering():
    assert iv(1, 3).duration == timedelta(hours=2)
    assert sorted([iv(2, 3), iv(1, 4), iv(1, 2)]) == [iv(1, 2), iv(1, 4), iv(2, 3)]


def test_interval_normalizes_equivalent_utc_offset_to_utc():
    zero = timezone(timedelta(0), "Z")
    interval = Interval(datetime(2024, 1, 1, 1, tzinfo=zero), datetime(2024, 1, 1, 2, tzinfo=zero))
    assert interval.start.tzinfo is UTC
    assert interval == iv(1, 2)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (ts(2), ts(2)),
        (ts(3), ts(2)),
        (datetime(2024, 1, 1, 1), ts(2)),
        (ts(1), datetime(2024, 1, 1, 2)),
        (datetime(2024, 1, 1, 1, tzinfo=timezone(timedelta(hours=1))), ts(5)),
        ("2024-01-01T01:00:00Z", ts(2)),
        (ts(1), 1704070800),
        (None, ts(2)),
    ],
)
def test_interval_rejects_invalid_endpoints(start, end):
    with pytest.raises(IntervalError):
        Interval(start, end)


def test_interval_is_immutable():
    interval = iv(1, 2)
    with pytest.raises(AttributeError):
        interval.start = ts(0)  # type: ignore[misc]


# --- parsing ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-01-01T00:00:00Z", datetime(2024, 1, 1, tzinfo=UTC)),
        ("2024-02-29T23:59:59+00:00", datetime(2024, 2, 29, 23, 59, 59, tzinfo=UTC)),
        ("2024-01-01T00:00:00.5Z", datetime(2024, 1, 1, 0, 0, 0, 500000, tzinfo=UTC)),
        ("2024-01-01T00:00:00.000001Z", datetime(2024, 1, 1, 0, 0, 0, 1, tzinfo=UTC)),
        ("0001-01-01T00:00:00Z", datetime(1, 1, 1, tzinfo=UTC)),
        ("9999-12-31T23:59:59.999999Z", datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
    ],
)
def test_parse_timestamp_accepts_strict_utc(text, expected):
    assert parse_timestamp(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01T00:00:00",
        "2024-01-01T00:00:00Z\n",
        " 2024-01-01T00:00:00Z",
        "2024-01-01 00:00:00Z",
        "2024-01-01T00:00Z",
        "2024-1-01T00:00:00Z",
        "2024-01-01T00:00:00+01:00",
        "2024-01-01T00:00:00-00:00",
        "2024-01-01T00:00:00.Z",
        "2024-01-01T00:00:00.1234567Z",
        "2024-13-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-01-32T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T00:60:00Z",
        "2024-01-01T00:00:60Z",
        "0000-01-01T00:00:00Z",
        "２０２４-01-01T00:00:00Z",
    ],
)
def test_parse_timestamp_rejects_malformed(text):
    with pytest.raises(IntervalError):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 0, b"2024-01-01T00:00:00Z", ts(1)])
def test_parse_timestamp_rejects_non_strings(value):
    with pytest.raises(IntervalError):
        parse_timestamp(value)


def test_parse_interval_happy_path():
    record = {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"}
    assert parse_interval(record) == iv(1, 2)


@pytest.mark.parametrize(
    "record",
    [
        None,
        ["2024-01-01T01:00:00Z", "2024-01-01T02:00:00Z"],
        {},
        {"start": "2024-01-01T01:00:00Z"},
        {"end": "2024-01-01T02:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z", "extra": 1},
        {"start": "2024-01-01T02:00:00Z", "end": "2024-01-01T01:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T01:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": None},
        {"start": "bogus", "end": "2024-01-01T02:00:00Z"},
    ],
)
def test_parse_interval_rejects_malformed_records(record):
    with pytest.raises(IntervalError):
        parse_interval(record)


# --- merge --------------------------------------------------------------------


def test_merge_empty():
    assert merge_intervals([]) == []


def test_merge_overlapping_touching_and_disjoint_is_order_independent():
    items = [iv(8, 9), iv(1, 3), iv(2, 4), iv(4, 5), iv(6, 7), iv(1, 2)]
    expected = [iv(1, 5), iv(6, 7), iv(8, 9)]
    assert merge_intervals(items) == expected
    assert merge_intervals(reversed(items)) == expected
    assert merge_intervals(iter(items)) == expected


def test_merge_contained_and_duplicate():
    assert merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10)]) == [iv(1, 10)]


def test_merge_microsecond_gap_is_preserved():
    a = Interval(ts(1), ts(2))
    b = Interval(ts(2) + timedelta(microseconds=1), ts(3))
    assert merge_intervals([b, a]) == [a, b]


@pytest.mark.parametrize(
    "value",
    [None, "abc", iv(1, 2), {"start": "x", "end": "y"}, [iv(1, 2), (ts(1), ts(2))], [None]],
)
def test_merge_rejects_invalid_input(value):
    with pytest.raises(IntervalError):
        merge_intervals(value)


# --- gaps ---------------------------------------------------------------------


def test_find_gaps_between_intervals():
    assert find_gaps([iv(6, 7), iv(1, 3), iv(2, 4)]) == [iv(4, 6)]
    assert find_gaps([iv(1, 2), iv(2, 3)]) == []
    assert find_gaps([]) == []
    assert find_gaps([iv(1, 2)]) == []


def test_find_gaps_within_window_includes_edges():
    assert find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8)) == [iv(0, 2), iv(3, 5), iv(6, 8)]
    assert find_gaps([], window=iv(0, 8)) == [iv(0, 8)]
    assert find_gaps([iv(0, 10)], window=iv(2, 8)) == []
    assert find_gaps([iv(10, 12)], window=iv(2, 8)) == [iv(2, 8)]


def test_find_gaps_rejects_bad_window():
    with pytest.raises(IntervalError):
        find_gaps([iv(1, 2)], window=(ts(0), ts(3)))  # type: ignore[arg-type]


# --- intersect ----------------------------------------------------------------


def test_intersect_basic():
    left = [iv(1, 5), iv(7, 10)]
    right = [iv(3, 8), iv(9, 12)]
    assert intersect_intervals(left, right) == [iv(3, 5), iv(7, 8), iv(9, 10)]
    assert intersect_intervals(right, left) == [iv(3, 5), iv(7, 8), iv(9, 10)]


def test_intersect_touching_is_empty_for_half_open():
    assert intersect_intervals([iv(1, 2)], [iv(2, 3)]) == []


def test_intersect_empty_and_unsorted_inputs():
    assert intersect_intervals([], [iv(1, 2)]) == []
    assert intersect_intervals([iv(1, 2)], []) == []
    assert intersect_intervals([iv(5, 6), iv(1, 3), iv(2, 4)], [iv(0, 10)]) == [iv(1, 4), iv(5, 6)]


def test_intersect_rejects_invalid_input():
    with pytest.raises(IntervalError):
        intersect_intervals([iv(1, 2)], [None])
    with pytest.raises(IntervalError):
        intersect_intervals("bad", [iv(1, 2)])


# --- subtract -----------------------------------------------------------------


def test_subtract_splits_and_trims():
    assert subtract_intervals([iv(0, 10)], [iv(2, 3), iv(5, 7)]) == [iv(0, 2), iv(3, 5), iv(7, 10)]
    assert subtract_intervals([iv(0, 10)], [iv(0, 2), iv(8, 10)]) == [iv(2, 8)]


def test_subtract_across_multiple_base_intervals():
    base = [iv(0, 4), iv(6, 10)]
    removed = [iv(3, 7), iv(9, 12)]
    assert subtract_intervals(base, removed) == [iv(0, 3), iv(7, 9)]


def test_subtract_edge_cases():
    assert subtract_intervals([], [iv(1, 2)]) == []
    assert subtract_intervals([iv(1, 2)], []) == [iv(1, 2)]
    assert subtract_intervals([iv(1, 2)], [iv(0, 3)]) == []
    assert subtract_intervals([iv(1, 2)], [iv(2, 3)]) == [iv(1, 2)]
    assert subtract_intervals([iv(1, 3), iv(2, 4)], [iv(5, 6)]) == [iv(1, 4)]


def test_subtract_rejects_invalid_input():
    with pytest.raises(IntervalError):
        subtract_intervals([iv(1, 2)], 5)  # type: ignore[arg-type]


# --- totals and summary -------------------------------------------------------


def test_total_duration_counts_overlap_once():
    assert total_duration([]) == timedelta(0)
    assert total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]) == timedelta(hours=4)


def test_summarize_without_window():
    report = summarize([iv(6, 7), iv(1, 3), iv(2, 4)])
    assert report == MergeReport(
        merged=(iv(1, 4), iv(6, 7)),
        gaps=(iv(4, 6),),
        covered=timedelta(hours=4),
        gap_total=timedelta(hours=2),
    )


def test_summarize_with_window_clips_coverage():
    report = summarize([iv(1, 3), iv(5, 9)], window=iv(2, 8))
    assert report.merged == (iv(1, 3), iv(5, 9))
    assert report.gaps == (iv(3, 5),)
    assert report.covered == timedelta(hours=4)
    assert report.gap_total == timedelta(hours=2)
    assert report.covered + report.gap_total == iv(2, 8).duration


def test_summarize_empty():
    assert summarize([]) == MergeReport((), (), timedelta(0), timedelta(0))


def test_summarize_accepts_generator_once():
    report = summarize(item for item in [iv(1, 2), iv(3, 4)])
    assert report.merged == (iv(1, 2), iv(3, 4))
    assert report.gaps == (iv(2, 3),)
