from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d30a_interval_merge_199 import (
    Interval,
    IntervalError,
    IntervalReport,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
)


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 3, 1, hour, minute, tzinfo=timezone.utc)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(ts(start_hour), ts(end_hour))


def rec(start: str, end: str) -> dict[str, str]:
    return {"start": start, "end": end}


# parse_timestamp


def test_parse_timestamp_accepts_z_and_offset_forms():
    expected = datetime(2024, 2, 29, 23, 59, 59, tzinfo=timezone.utc)
    assert parse_timestamp("2024-02-29T23:59:59Z") == expected
    assert parse_timestamp("2024-02-29T23:59:59+00:00") == expected


def test_parse_timestamp_fraction_is_exact():
    assert parse_timestamp("2024-01-01T00:00:00.5Z").microsecond == 500000
    assert parse_timestamp("2024-01-01T00:00:00.000001Z").microsecond == 1


def test_parse_timestamp_boundaries():
    assert parse_timestamp("0001-01-01T00:00:00Z") == datetime.min.replace(tzinfo=timezone.utc)
    assert parse_timestamp("9999-12-31T23:59:59.999999Z") == datetime.max.replace(
        tzinfo=timezone.utc
    )


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01",
        "2024-01-01T00:00:00",
        "2024-01-01T00:00:00Z\n",
        " 2024-01-01T00:00:00Z",
        "2024-01-01 00:00:00Z",
        "2024-01-01T00:00:00z",
        "2024-01-01T00:00:00+01:00",
        "2024-01-01T00:00:00-00:00",
        "2024-01-01T00:00:00.Z",
        "2024-01-01T00:00:00.1234567Z",
        "2024-1-01T00:00:00Z",
        "2024-13-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-04-31T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T00:60:00Z",
        "2024-01-01T00:00:60Z",
        "0000-01-01T00:00:00Z",
        "٢٠٢٤-01-01T00:00:00Z",
    ],
)
def test_parse_timestamp_rejects_malformed(text):
    with pytest.raises(IntervalError):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 1700000000, b"2024-01-01T00:00:00Z"])
def test_parse_timestamp_rejects_non_strings(value):
    with pytest.raises(IntervalError, match="must be a string"):
        parse_timestamp(value)


# Interval


def test_interval_duration_and_normalises_zero_offset():
    zero = timezone(timedelta(0), "UTC+0")
    interval = Interval(datetime(2024, 1, 1, tzinfo=zero), datetime(2024, 1, 2, tzinfo=zero))
    assert interval.duration == timedelta(days=1)
    assert interval.start.tzinfo is timezone.utc


@pytest.mark.parametrize(
    "start, end, message",
    [
        (ts(2), ts(2), "before end"),
        (ts(3), ts(2), "before end"),
        (datetime(2024, 1, 1), ts(2), "timezone-aware"),
        (ts(1), datetime(2024, 3, 1, 2, tzinfo=timezone(timedelta(hours=1))), "timezone-aware"),
        ("2024-01-01T00:00:00Z", ts(2), "must be a datetime"),
        (ts(1), None, "must be a datetime"),
    ],
)
def test_interval_rejects_invalid(start, end, message):
    with pytest.raises(IntervalError, match=message):
        Interval(start, end)


def test_interval_error_is_value_error():
    assert issubclass(IntervalError, ValueError)


# parse_interval


def test_parse_interval_from_mapping_and_passthrough():
    interval = parse_interval(rec("2024-03-01T01:00:00Z", "2024-03-01T02:00:00Z"))
    assert interval == iv(1, 2)
    assert parse_interval(interval) is interval


@pytest.mark.parametrize(
    "record, message",
    [
        ({"start": "2024-03-01T01:00:00Z"}, "missing \\['end'\\]"),
        ({**rec("2024-03-01T01:00:00Z", "2024-03-01T02:00:00Z"), "id": 1}, "extra"),
        ({}, "missing"),
        (("2024-03-01T01:00:00Z", "2024-03-01T02:00:00Z"), "Interval or mapping"),
        ("2024-03-01T01:00:00Z", "Interval or mapping"),
        (None, "Interval or mapping"),
        (rec("2024-03-01T01:00:00Z", 5), "must be a string"),
        (rec("2024-03-01T02:00:00Z", "2024-03-01T01:00:00Z"), "before end"),
        (rec("2024-03-01T01:00:00Z", "2024-03-01T01:00:00Z"), "before end"),
    ],
)
def test_parse_interval_rejects_malformed_records(record, message):
    with pytest.raises(IntervalError, match=message):
        parse_interval(record)


# merge_intervals


def test_merge_empty_input():
    assert merge_intervals([]) == IntervalReport((), (), timedelta(0))


def test_merge_single_interval():
    report = merge_intervals([iv(1, 2)])
    assert report.intervals == (iv(1, 2),)
    assert report.gaps == ()
    assert report.total == timedelta(hours=1)
    assert report.gap_total == timedelta(0)


def test_merge_overlapping_touching_and_contained():
    report = merge_intervals([iv(5, 6), iv(1, 3), iv(2, 4), iv(4, 5), iv(8, 10), iv(8, 9)])
    assert report.intervals == (iv(1, 6), iv(8, 10))
    assert report.gaps == (iv(6, 8),)
    assert report.total == timedelta(hours=7)
    assert report.gap_total == timedelta(hours=2)


def test_merge_reports_exact_gaps_with_microseconds():
    records = [
        rec("2024-03-01T00:00:00Z", "2024-03-01T00:00:00.000001Z"),
        rec("2024-03-01T00:00:00.000002Z", "2024-03-01T00:00:01Z"),
    ]
    report = merge_intervals(records)
    assert len(report.intervals) == 2
    assert report.gaps == (
        Interval(
            parse_timestamp("2024-03-01T00:00:00.000001Z"),
            parse_timestamp("2024-03-01T00:00:00.000002Z"),
        ),
    )
    assert report.gap_total == timedelta(microseconds=1)
    assert report.total == timedelta(seconds=1, microseconds=-1)


def test_merge_is_order_independent_and_accepts_generators():
    items = [iv(7, 9), iv(1, 2), iv(3, 5), iv(4, 6), iv(1, 2)]
    expected = merge_intervals(items)
    assert merge_intervals(reversed(items)) == expected
    assert merge_intervals(item for item in items) == expected
    assert expected.intervals == (iv(1, 2), iv(3, 6), iv(7, 9))
    assert expected.gaps == (iv(2, 3), iv(6, 7))


def test_merge_mixes_records_and_intervals():
    report = merge_intervals([rec("2024-03-01T01:00:00Z", "2024-03-01T03:00:00+00:00"), iv(2, 4)])
    assert report.intervals == (iv(1, 4),)


def test_merge_spans_datetime_extremes():
    low = datetime.min.replace(tzinfo=timezone.utc)
    high = datetime.max.replace(tzinfo=timezone.utc)
    report = merge_intervals([Interval(low, high)])
    assert report.total == high - low


@pytest.mark.parametrize("records", ["2024", b"x", {"start": "a", "end": "b"}, None, 3])
def test_merge_rejects_non_iterable_collections(records):
    with pytest.raises(IntervalError, match="iterable of records"):
        merge_intervals(records)


def test_merge_error_names_record_index():
    with pytest.raises(IntervalError, match="record 1: invalid UTC timestamp"):
        merge_intervals([iv(1, 2), rec("2024-03-01T01:00:00Z", "nope")])


# intersect_intervals


def test_intersect_empty_inputs():
    assert intersect_intervals([], [iv(1, 2)]).intervals == ()
    assert intersect_intervals([iv(1, 2)], []).intervals == ()
    assert intersect_intervals([], []) == IntervalReport((), (), timedelta(0))


def test_intersect_overlaps_and_gaps():
    report = intersect_intervals([iv(1, 5), iv(7, 12)], [iv(0, 2), iv(4, 8), iv(10, 11)])
    assert report.intervals == (iv(1, 2), iv(4, 5), iv(7, 8), iv(10, 11))
    assert report.gaps == (iv(2, 4), iv(5, 7), iv(8, 10))
    assert report.total == timedelta(hours=4)


def test_intersect_touching_intervals_share_nothing():
    assert intersect_intervals([iv(1, 2)], [iv(2, 3)]).intervals == ()


def test_intersect_is_symmetric_and_merges_inputs_first():
    left = [iv(3, 6), iv(1, 4)]
    right = [iv(2, 3), iv(3, 5)]
    assert intersect_intervals(left, right) == intersect_intervals(right, left)
    assert intersect_intervals(left, right).intervals == (iv(2, 5),)


def test_intersect_validates_both_sides():
    with pytest.raises(IntervalError, match="record 0"):
        intersect_intervals([iv(1, 2)], [{"start": "x"}])
    with pytest.raises(IntervalError, match="iterable of records"):
        intersect_intervals("bad", [iv(1, 2)])


# subtract_intervals


def test_subtract_empty_inputs():
    assert subtract_intervals([], [iv(1, 2)]).intervals == ()
    assert subtract_intervals([iv(1, 2)], []).intervals == (iv(1, 2),)


def test_subtract_splits_and_trims():
    report = subtract_intervals([iv(0, 10), iv(12, 14)], [iv(2, 3), iv(5, 7), iv(9, 13)])
    assert report.intervals == (iv(0, 2), iv(3, 5), iv(7, 9), iv(13, 14))
    assert report.gaps == (iv(2, 3), iv(5, 7), iv(9, 13))
    assert report.total == timedelta(hours=7)


def test_subtract_half_open_boundaries():
    assert subtract_intervals([iv(1, 3)], [iv(0, 1), iv(3, 4)]).intervals == (iv(1, 3),)
    assert subtract_intervals([iv(1, 3)], [iv(1, 3)]).intervals == ()
    assert subtract_intervals([iv(1, 3)], [iv(0, 4)]).total == timedelta(0)


def test_subtract_overlapping_removals_and_order_independence():
    base = [iv(4, 8), iv(0, 5)]
    remove = [iv(2, 4), iv(3, 6)]
    report = subtract_intervals(base, remove)
    assert report.intervals == (iv(0, 2), iv(6, 8))
    assert subtract_intervals(reversed(base), reversed(remove)) == report


def test_subtract_and_intersect_partition_the_base():
    base = [iv(0, 6), iv(8, 12)]
    other = [iv(1, 2), iv(5, 9), iv(11, 20)]
    kept = subtract_intervals(base, other)
    shared = intersect_intervals(base, other)
    assert kept.total + shared.total == merge_intervals(base).total
    assert intersect_intervals(kept.intervals, shared.intervals).intervals == ()


def test_subtract_validates_both_sides():
    with pytest.raises(IntervalError, match="record 0"):
        subtract_intervals([42], [iv(1, 2)])
    with pytest.raises(IntervalError, match="iterable of records"):
        subtract_intervals([iv(1, 2)], None)
