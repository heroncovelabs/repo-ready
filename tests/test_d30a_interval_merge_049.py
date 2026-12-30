from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d30a_interval_merge_049 import (
    Interval,
    IntervalError,
    IntervalReport,
    gaps,
    intersect,
    merge,
    parse_interval,
    parse_intervals,
    parse_timestamp,
    subtract,
    summarize,
    total_duration,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


# --- Interval -----------------------------------------------------------------


def test_interval_duration_is_exact():
    interval = Interval(at(9), at(10, 30))
    assert interval.duration == timedelta(hours=1, minutes=30)


def test_interval_normalizes_zero_offset_to_utc():
    zero = timezone(timedelta(0), "Z0")
    interval = Interval(datetime(2024, 1, 1, 9, tzinfo=zero), at(10))
    assert interval.start.tzinfo is timezone.utc
    assert interval == iv(9, 10)


def test_interval_smallest_positive_length_is_allowed():
    start = at(9)
    interval = Interval(start, start + timedelta(microseconds=1))
    assert interval.duration == timedelta(microseconds=1)


@pytest.mark.parametrize(
    "start, end",
    [
        (at(10), at(10)),
        (at(11), at(10)),
    ],
)
def test_interval_rejects_empty_or_reversed(start, end):
    with pytest.raises(IntervalError, match="before"):
        Interval(start, end)


@pytest.mark.parametrize(
    "start, end, message",
    [
        (datetime(2024, 1, 1, 9), at(10), "timezone-aware"),
        (at(9), datetime(2024, 1, 1, 10), "timezone-aware"),
        (datetime(2024, 1, 1, 9, tzinfo=timezone(timedelta(hours=1))), at(10), "UTC"),
        (at(9), datetime(2024, 1, 1, 10, tzinfo=timezone(timedelta(hours=-5))), "UTC"),
        ("2024-01-01T09:00:00Z", at(10), "datetime"),
        (at(9), 1704103200, "datetime"),
        (None, at(10), "datetime"),
    ],
)
def test_interval_rejects_bad_bounds(start, end, message):
    with pytest.raises(IntervalError, match=message):
        Interval(start, end)


def test_interval_is_immutable():
    interval = iv(9, 10)
    with pytest.raises(AttributeError):
        interval.start = at(8)  # type: ignore[misc]


# --- parse_timestamp ----------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2024-01-01T09:00:00Z", at(9)),
        ("2024-01-01T09:00:00+00:00", at(9)),
        ("2024-01-01T09:00:00.5Z", at(9) + timedelta(microseconds=500000)),
        ("2024-01-01T09:00:00.000001Z", at(9) + timedelta(microseconds=1)),
        ("2024-02-29T23:59:59Z", datetime(2024, 2, 29, 23, 59, 59, tzinfo=timezone.utc)),
        ("0001-01-01T00:00:00Z", datetime(1, 1, 1, tzinfo=timezone.utc)),
        (
            "9999-12-31T23:59:59.999999Z",
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        ),
    ],
)
def test_parse_timestamp_accepts_strict_utc(text, expected):
    parsed = parse_timestamp(text)
    assert parsed == expected
    assert parsed.tzinfo is timezone.utc


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01",
        "2024-01-01T09:00:00",
        "2024-01-01 09:00:00Z",
        "2024-01-01T09:00Z",
        "2024-01-01T09:00:00z",
        "2024-01-01T09:00:00+01:00",
        "2024-01-01T09:00:00-00:00",
        "2024-01-01T09:00:00.Z",
        "2024-01-01T09:00:00.1234567Z",
        "2024-1-01T09:00:00Z",
        " 2024-01-01T09:00:00Z",
        "2024-01-01T09:00:00Z ",
        "2024-01-01T09:00:00Z\n",
        "2024-01-01T09:00:00ZZ",
        "٢024-01-01T09:00:00Z",
    ],
)
def test_parse_timestamp_rejects_malformed(text):
    with pytest.raises(IntervalError, match="YYYY"):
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
def test_parse_timestamp_rejects_out_of_range(text):
    with pytest.raises(IntervalError, match="out of range"):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 0, b"2024-01-01T09:00:00Z", at(9)])
def test_parse_timestamp_rejects_non_strings(value):
    with pytest.raises(IntervalError, match="string"):
        parse_timestamp(value)


# --- parse_interval / parse_intervals -----------------------------------------


def test_parse_interval_accepts_strings_and_datetimes():
    assert parse_interval({"start": "2024-01-01T09:00:00Z", "end": at(10)}) == iv(9, 10)


@pytest.mark.parametrize(
    "record, message",
    [
        ([at(9), at(10)], "mapping"),
        ("start,end", "mapping"),
        ({"start": "2024-01-01T09:00:00Z"}, "exactly"),
        ({"end": "2024-01-01T09:00:00Z"}, "exactly"),
        ({}, "exactly"),
        (
            {"start": "2024-01-01T09:00:00Z", "end": "2024-01-01T10:00:00Z", "x": 1},
            "exactly",
        ),
        ({"start": "2024-01-01T10:00:00Z", "end": "2024-01-01T09:00:00Z"}, "before"),
        ({"start": "2024-01-01T09:00:00Z", "end": "2024-01-01T09:00:00Z"}, "before"),
        ({"start": "bogus", "end": "2024-01-01T09:00:00Z"}, "YYYY"),
        ({"start": "2024-01-01T09:00:00Z", "end": 5}, "datetime"),
        ({"start": datetime(2024, 1, 1, 9), "end": at(10)}, "timezone-aware"),
    ],
)
def test_parse_interval_rejects_malformed_records(record, message):
    with pytest.raises(IntervalError, match=message):
        parse_interval(record)


def test_parse_intervals_preserves_order_and_handles_empty():
    records = [
        {"start": "2024-01-01T11:00:00Z", "end": "2024-01-01T12:00:00Z"},
        {"start": "2024-01-01T09:00:00Z", "end": "2024-01-01T10:00:00Z"},
    ]
    assert parse_intervals(records) == [iv(11, 12), iv(9, 10)]
    assert parse_intervals([]) == []


def test_parse_intervals_reports_failing_index():
    records = [
        {"start": "2024-01-01T09:00:00Z", "end": "2024-01-01T10:00:00Z"},
        {"start": "2024-01-01T09:00:00Z", "end": "nope"},
    ]
    with pytest.raises(IntervalError, match=r"^record 1: "):
        parse_intervals(records)


@pytest.mark.parametrize("records", [None, "abc", {"start": "x", "end": "y"}, 3])
def test_parse_intervals_rejects_non_sequences(records):
    with pytest.raises(IntervalError, match="sequence"):
        parse_intervals(records)


# --- merge --------------------------------------------------------------------


def test_merge_empty():
    assert merge([]) == []


def test_merge_overlapping_touching_and_contained():
    result = merge([iv(13, 14), iv(9, 11), iv(10, 12), iv(12, 13), iv(9, 10), iv(16, 17)])
    assert result == [iv(9, 14), iv(16, 17)]


def test_merge_keeps_one_microsecond_gap():
    start = at(9)
    first = Interval(start, at(10))
    second = Interval(at(10) + timedelta(microseconds=1), at(11))
    assert merge([second, first]) == [first, second]


def test_merge_is_order_independent():
    items = [iv(15, 16), iv(9, 10), iv(9, 12), iv(11, 13), iv(14, 15)]
    expected = [iv(9, 13), iv(14, 16)]
    assert merge(items) == expected
    assert merge(reversed(items)) == expected
    assert merge(sorted(items)) == expected


def test_merge_accepts_generators_and_does_not_mutate_input():
    items = [iv(10, 11), iv(9, 10)]
    snapshot = list(items)
    assert merge(item for item in items) == [iv(9, 11)]
    assert items == snapshot


@pytest.mark.parametrize(
    "value, message",
    [
        (None, "iterable"),
        ("intervals", "iterable"),
        (iv(9, 10), "iterable"),
        ({"start": at(9), "end": at(10)}, "iterable"),
        ([iv(9, 10), (at(10), at(11))], r"intervals\[1\]"),
        ([None], r"intervals\[0\]"),
    ],
)
def test_merge_rejects_bad_input(value, message):
    with pytest.raises(IntervalError, match=message):
        merge(value)


# --- intersect ----------------------------------------------------------------


def test_intersect_basic():
    left = [iv(9, 12), iv(14, 18)]
    right = [iv(11, 15), iv(17, 20)]
    assert intersect(left, right) == [iv(11, 12), iv(14, 15), iv(17, 18)]


def test_intersect_is_symmetric_and_merges_inputs_first():
    left = [iv(10, 12), iv(9, 11)]
    right = [iv(8, 10), iv(10, 13)]
    assert intersect(left, right) == [iv(9, 12)]
    assert intersect(right, left) == [iv(9, 12)]


def test_intersect_touching_intervals_do_not_overlap():
    assert intersect([iv(9, 10)], [iv(10, 11)]) == []


def test_intersect_empty_sides():
    assert intersect([], [iv(9, 10)]) == []
    assert intersect([iv(9, 10)], []) == []
    assert intersect([], []) == []


def test_intersect_rejects_bad_right_side():
    with pytest.raises(IntervalError, match=r"right\[0\]"):
        intersect([iv(9, 10)], ["x"])


# --- subtract -----------------------------------------------------------------


def test_subtract_splits_interval():
    assert subtract([iv(9, 17)], [iv(10, 11), iv(13, 14)]) == [
        iv(9, 10),
        iv(11, 13),
        iv(14, 17),
    ]


def test_subtract_trims_ends_and_removes_covered():
    assert subtract([iv(9, 12)], [iv(8, 10), iv(11, 13)]) == [iv(10, 11)]
    assert subtract([iv(9, 12)], [iv(8, 13)]) == []
    assert subtract([iv(9, 12)], [iv(9, 12)]) == []


def test_subtract_one_cut_spanning_several_intervals():
    left = [iv(9, 10), iv(11, 12), iv(13, 15)]
    assert subtract(left, [iv(9, 14)]) == [iv(14, 15)]


def test_subtract_cut_extending_into_next_interval():
    left = [iv(9, 11), iv(12, 14)]
    assert subtract(left, [iv(10, 13)]) == [iv(9, 10), iv(13, 14)]


def test_subtract_touching_cut_leaves_interval_intact():
    assert subtract([iv(9, 10)], [iv(10, 11), iv(8, 9)]) == [iv(9, 10)]


def test_subtract_empty_sides():
    assert subtract([], [iv(9, 10)]) == []
    assert subtract([iv(10, 11), iv(9, 10)], []) == [iv(9, 11)]


def test_subtract_rejects_bad_left_side():
    with pytest.raises(IntervalError, match="left"):
        subtract(None, [])


# --- gaps ---------------------------------------------------------------------


def test_gaps_between_merged_intervals():
    items = [iv(14, 15), iv(9, 10), iv(10, 11), iv(12, 13)]
    assert gaps(items) == [iv(11, 12), iv(13, 14)]


def test_gaps_empty_and_single():
    assert gaps([]) == []
    assert gaps([iv(9, 10)]) == []


def test_gaps_within_window_include_leading_and_trailing():
    items = [iv(10, 11), iv(12, 13)]
    assert gaps(items, within=iv(9, 14)) == [iv(9, 10), iv(11, 12), iv(13, 14)]


def test_gaps_within_window_clips_and_handles_full_or_no_coverage():
    assert gaps([iv(8, 10), iv(13, 20)], within=iv(9, 14)) == [iv(10, 13)]
    assert gaps([iv(8, 20)], within=iv(9, 14)) == []
    assert gaps([], within=iv(9, 14)) == [iv(9, 14)]


def test_gaps_report_exact_microsecond_gap():
    first = Interval(at(9), at(10))
    second = Interval(at(10) + timedelta(microseconds=1), at(11))
    (gap,) = gaps([first, second])
    assert gap.duration == timedelta(microseconds=1)


def test_gaps_rejects_bad_window():
    with pytest.raises(IntervalError, match="within"):
        gaps([iv(9, 10)], within=(at(9), at(10)))  # type: ignore[arg-type]


# --- totals and summary -------------------------------------------------------


def test_total_duration_counts_overlaps_once():
    assert total_duration([iv(9, 11), iv(10, 12), iv(14, 15)]) == timedelta(hours=4)
    assert total_duration([]) == timedelta(0)


def test_total_duration_is_exact_to_the_microsecond():
    start = at(9)
    items = [Interval(start, start + timedelta(microseconds=1)) for _ in range(3)]
    items.append(Interval(at(10), at(10) + timedelta(seconds=1, microseconds=7)))
    assert total_duration(items) == timedelta(seconds=1, microseconds=8)


def test_summarize_reports_everything():
    report = summarize([iv(13, 15), iv(9, 10), iv(9, 11)])
    assert report == IntervalReport(
        merged=(iv(9, 11), iv(13, 15)),
        gaps=(iv(11, 13),),
        total=timedelta(hours=4),
        gap_total=timedelta(hours=2),
        span=iv(9, 15),
    )
    assert report.total + report.gap_total == report.span.duration


def test_summarize_empty():
    assert summarize([]) == IntervalReport(
        merged=(), gaps=(), total=timedelta(0), gap_total=timedelta(0), span=None
    )


def test_end_to_end_from_records_across_midnight():
    records = [
        {"start": "2024-12-31T23:30:00Z", "end": "2025-01-01T00:15:00Z"},
        {"start": "2025-01-01T00:15:00Z", "end": "2025-01-01T00:45:00.5Z"},
        {"start": "2025-01-01T01:00:00+00:00", "end": "2025-01-01T02:00:00Z"},
    ]
    report = summarize(parse_intervals(records))
    assert [(i.start.isoformat(), i.end.isoformat()) for i in report.merged] == [
        ("2024-12-31T23:30:00+00:00", "2025-01-01T00:45:00.500000+00:00"),
        ("2025-01-01T01:00:00+00:00", "2025-01-01T02:00:00+00:00"),
    ]
    assert report.gap_total == timedelta(minutes=14, seconds=59, microseconds=500000)
    assert report.total == timedelta(hours=2, minutes=15, microseconds=500000)
