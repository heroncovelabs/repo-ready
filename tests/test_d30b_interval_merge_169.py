from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d30b_interval_merge_169 import (
    Interval,
    IntervalError,
    MergeResult,
    find_gaps,
    intersect,
    interval_from_record,
    merge,
    parse_timestamp,
    subtract,
    total_duration,
)

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def at(hours: float) -> datetime:
    return BASE + timedelta(hours=hours)


def iv(start: float, end: float) -> Interval:
    return Interval(at(start), at(end))


# --- Interval -----------------------------------------------------------------


def test_interval_duration_and_ordering():
    assert iv(1, 3).duration == timedelta(hours=2)
    assert sorted([iv(2, 3), iv(1, 5), iv(1, 2)]) == [iv(1, 2), iv(1, 5), iv(2, 3)]


def test_interval_normalizes_zero_offset_timezone():
    other_utc = timezone(timedelta(0), "Zulu")
    interval = Interval(BASE.replace(tzinfo=other_utc), at(1))
    assert interval.start.tzinfo is timezone.utc
    assert interval == iv(0, 1)


@pytest.mark.parametrize("start, end", [(at(1), at(1)), (at(2), at(1))])
def test_interval_rejects_empty_or_reversed(start, end):
    with pytest.raises(IntervalError, match="before end"):
        Interval(start, end)


@pytest.mark.parametrize(
    "start, end, message",
    [
        (datetime(2024, 1, 1), at(1), "timezone-aware"),
        (at(0), datetime(2024, 1, 1, 1), "timezone-aware"),
        (datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=1))), at(1), "in UTC"),
        (at(0), datetime(2024, 1, 1, 2, tzinfo=timezone(timedelta(minutes=-30))), "in UTC"),
        ("2024-01-01T00:00:00Z", at(1), "must be a datetime"),
        (date(2024, 1, 1), at(1), "must be a datetime"),
        (0, at(1), "must be a datetime"),
        (at(0), None, "must be a datetime"),
    ],
)
def test_interval_rejects_invalid_bounds(start, end, message):
    with pytest.raises(IntervalError, match=message):
        Interval(start, end)


# --- parse_timestamp ----------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2024-01-01T00:00:00Z", BASE),
        ("2024-01-01T00:00:00+00:00", BASE),
        ("2024-02-29T23:59:59Z", datetime(2024, 2, 29, 23, 59, 59, tzinfo=timezone.utc)),
        ("2024-01-01T00:00:00.5Z", BASE + timedelta(microseconds=500000)),
        ("2024-01-01T00:00:00.000001Z", BASE + timedelta(microseconds=1)),
        ("0001-01-01T00:00:00Z", datetime(1, 1, 1, tzinfo=timezone.utc)),
        ("9999-12-31T23:59:59.999999Z", datetime.max.replace(tzinfo=timezone.utc)),
    ],
)
def test_parse_timestamp_valid(text, expected):
    parsed = parse_timestamp(text)
    assert parsed == expected
    assert parsed.tzinfo is timezone.utc


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01",
        "2024-01-01T00:00:00",
        "2024-01-01T00:00:00Z\n",
        " 2024-01-01T00:00:00Z",
        "2024-01-01 00:00:00Z",
        "2024-01-01t00:00:00z",
        "2024-01-01T00:00Z",
        "2024-1-01T00:00:00Z",
        "2024-01-01T00:00:00.Z",
        "2024-01-01T00:00:00.1234567Z",
        "2024-01-01T00:00:00+01:00",
        "2024-01-01T00:00:00-00:00",
        "2024-01-01T00:00:00+0000",
        "+2024-01-01T00:00:00Z",
        "２０２４-01-01T00:00:00Z",
        "2024-01-01T00:00:00ZZ",
    ],
)
def test_parse_timestamp_rejects_malformed(text):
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
def test_parse_timestamp_rejects_out_of_range_fields(text):
    with pytest.raises(IntervalError, match="invalid UTC timestamp"):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 0, b"2024-01-01T00:00:00Z", BASE])
def test_parse_timestamp_rejects_non_strings(value):
    with pytest.raises(IntervalError, match="must be a string"):
        parse_timestamp(value)


# --- interval_from_record -----------------------------------------------------


def test_interval_from_record_accepts_strings_and_datetimes():
    assert interval_from_record({"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"}) == iv(0, 1)
    assert interval_from_record({"start": at(0), "end": "2024-01-01T02:30:00Z"}) == iv(0, 2.5)


@pytest.mark.parametrize(
    "record, message",
    [
        ({}, "exactly start and end"),
        ({"start": "2024-01-01T00:00:00Z"}, "exactly start and end"),
        ({"start": at(0), "end": at(1), "note": "x"}, "exactly start and end"),
        ({"Start": at(0), "end": at(1)}, "exactly start and end"),
        ({"start": "", "end": at(1)}, "invalid UTC timestamp"),
        ({"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T00:00:00Z"}, "before end"),
        ({"start": 1704067200, "end": at(1)}, "must be a datetime"),
        ({"start": at(0), "end": datetime(2024, 1, 2)}, "timezone-aware"),
        ([("start", at(0)), ("end", at(1))], "must be a mapping"),
        (None, "must be a mapping"),
    ],
)
def test_interval_from_record_rejects_malformed(record, message):
    with pytest.raises(IntervalError, match=message):
        interval_from_record(record)


# --- merge --------------------------------------------------------------------


def test_merge_empty():
    result = merge([])
    assert result == MergeResult(intervals=(), gaps=(), total=timedelta(0))
    assert result.span is None


def test_merge_single():
    result = merge([iv(1, 2)])
    assert result.intervals == (iv(1, 2),)
    assert result.gaps == ()
    assert result.total == timedelta(hours=1)
    assert result.span == iv(1, 2)


def test_merge_overlapping_touching_and_contained():
    result = merge([iv(5, 6), iv(0, 2), iv(1, 3), iv(3, 4), iv(0.5, 1), iv(8, 9)])
    assert result.intervals == (iv(0, 4), iv(5, 6), iv(8, 9))
    assert result.gaps == (iv(4, 5), iv(6, 8))
    assert result.total == timedelta(hours=6)
    assert result.span == iv(0, 9)


def test_merge_duplicates_collapse():
    assert merge([iv(1, 2), iv(1, 2), iv(1, 2)]).intervals == (iv(1, 2),)


def test_merge_is_independent_of_input_order():
    items = [iv(7, 8), iv(0, 1), iv(2, 4), iv(3, 5), iv(1, 1.5)]
    expected = merge(items)
    assert merge(reversed(items)) == expected
    assert merge(iter(sorted(items))) == expected


def test_merge_microsecond_gap_is_exact():
    tiny = timedelta(microseconds=1)
    result = merge([Interval(at(0), at(1)), Interval(at(1) + tiny, at(2))])
    assert result.gaps == (Interval(at(1), at(1) + tiny),)
    assert result.total == timedelta(hours=2) - tiny


def test_merge_extreme_boundaries():
    low = datetime.min.replace(tzinfo=timezone.utc)
    high = datetime.max.replace(tzinfo=timezone.utc)
    result = merge([Interval(low, low + timedelta(days=1)), Interval(high - timedelta(days=1), high)])
    assert result.span == Interval(low, high)
    assert result.total == timedelta(days=2)


@pytest.mark.parametrize(
    "value, message",
    [
        ([iv(0, 1), (at(1), at(2))], r"intervals\[1\] must be an Interval"),
        ([None], r"intervals\[0\] must be an Interval"),
        ("", "iterable of Interval"),
        ({"start": at(0), "end": at(1)}, "iterable of Interval"),
        (None, "iterable of Interval"),
        (iv(0, 1), "iterable of Interval"),
    ],
)
def test_merge_rejects_invalid_collections(value, message):
    with pytest.raises(IntervalError, match=message):
        merge(value)


# --- total_duration / find_gaps -----------------------------------------------


def test_total_duration_counts_overlap_once():
    assert total_duration([]) == timedelta(0)
    assert total_duration([iv(0, 2), iv(1, 3), iv(5, 6)]) == timedelta(hours=4)


def test_find_gaps_without_window():
    assert find_gaps([]) == ()
    assert find_gaps([iv(4, 5), iv(0, 1), iv(1, 2)]) == (iv(2, 4),)


def test_find_gaps_with_window_includes_edges():
    assert find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8)) == (iv(0, 2), iv(3, 5), iv(6, 8))
    assert find_gaps([], window=iv(0, 8)) == (iv(0, 8),)
    assert find_gaps([iv(-1, 9)], window=iv(0, 8)) == ()
    assert find_gaps([iv(-2, -1), iv(9, 10)], window=iv(0, 8)) == (iv(0, 8),)


def test_find_gaps_rejects_invalid_window():
    with pytest.raises(IntervalError, match="window must be an Interval"):
        find_gaps([iv(0, 1)], window=(at(0), at(1)))


# --- intersect ----------------------------------------------------------------


def test_intersect_basic():
    left = [iv(0, 4), iv(6, 10)]
    right = [iv(2, 7), iv(9, 12)]
    assert intersect(left, right) == (iv(2, 4), iv(6, 7), iv(9, 10))
    assert intersect(right, left) == intersect(left, right)


def test_intersect_touching_is_empty():
    assert intersect([iv(0, 1)], [iv(1, 2)]) == ()


def test_intersect_empty_inputs():
    assert intersect([], [iv(0, 1)]) == ()
    assert intersect([iv(0, 1)], []) == ()
    assert intersect([], []) == ()


def test_intersect_contained_and_unsorted_input():
    assert intersect([iv(3, 4), iv(0, 10)], [iv(5, 6), iv(1, 2)]) == (iv(1, 2), iv(5, 6))


def test_intersect_rejects_invalid_elements():
    with pytest.raises(IntervalError, match=r"right\[0\] must be an Interval"):
        intersect([iv(0, 1)], ["x"])
    with pytest.raises(IntervalError, match=r"left\[0\] must be an Interval"):
        intersect([1], [iv(0, 1)])


# --- subtract -----------------------------------------------------------------


def test_subtract_splits_and_trims():
    assert subtract([iv(0, 10)], [iv(2, 3), iv(5, 7)]) == (iv(0, 2), iv(3, 5), iv(7, 10))
    assert subtract([iv(0, 10)], [iv(-1, 2), iv(8, 11)]) == (iv(2, 8),)


def test_subtract_touching_removal_has_no_effect():
    assert subtract([iv(1, 2)], [iv(0, 1), iv(2, 3)]) == (iv(1, 2),)


def test_subtract_everything_and_nothing():
    assert subtract([iv(1, 2), iv(3, 4)], [iv(0, 5)]) == ()
    assert subtract([iv(1, 2), iv(1.5, 3)], []) == (iv(1, 3),)
    assert subtract([], [iv(0, 1)]) == ()


def test_subtract_one_removal_spanning_several_intervals():
    left = [iv(0, 2), iv(3, 5), iv(6, 8)]
    assert subtract(left, [iv(1, 7)]) == (iv(0, 1), iv(7, 8))


def test_subtract_and_intersect_partition_left():
    left = [iv(0, 3), iv(4, 9), iv(10, 12)]
    right = [iv(1, 5), iv(8, 11)]
    kept = subtract(left, right)
    removed = intersect(left, right)
    assert merge([*kept, *removed]).intervals == merge(left).intervals
    assert total_duration(kept) + total_duration(removed) == total_duration(left)
    assert intersect(kept, removed) == ()


def test_subtract_rejects_invalid_elements():
    with pytest.raises(IntervalError, match=r"right\[1\] must be an Interval"):
        subtract([iv(0, 1)], [iv(0, 1), None])
    with pytest.raises(IntervalError, match="iterable of Interval"):
        subtract("abc", [])
