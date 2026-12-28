from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d28f_interval_merge_029 import (
    Interval,
    IntervalError,
    MergeReport,
    gaps,
    intersect,
    merge,
    parse_interval,
    subtract,
    summarize,
    total_duration,
)

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def at(minutes: int) -> datetime:
    return BASE + timedelta(minutes=minutes)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


# Interval construction


def test_interval_duration():
    assert iv(0, 90).duration == timedelta(minutes=90)


def test_interval_normalizes_zero_offset_zone_to_utc():
    zero = timezone(timedelta(0), "Z0")
    interval = Interval(BASE.replace(tzinfo=zero), at(1).replace(tzinfo=zero))
    assert interval.start.tzinfo is timezone.utc
    assert interval == iv(0, 1)


def test_interval_smallest_positive_span_is_valid():
    interval = Interval(BASE, BASE + timedelta(microseconds=1))
    assert interval.duration == timedelta(microseconds=1)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (BASE, BASE),
        (at(5), at(1)),
    ],
)
def test_interval_rejects_empty_or_reversed(start, end):
    with pytest.raises(IntervalError, match="strictly before"):
        Interval(start, end)


def test_interval_rejects_naive_datetime():
    with pytest.raises(IntervalError, match="timezone-aware"):
        Interval(datetime(2024, 1, 1), at(1))


def test_interval_rejects_non_utc_offset():
    plus_one = timezone(timedelta(hours=1))
    with pytest.raises(IntervalError, match="end must be in UTC"):
        Interval(BASE, datetime(2024, 1, 1, 5, tzinfo=plus_one))


@pytest.mark.parametrize("bad", ["2024-01-01T00:00:00Z", 0, None, date(2024, 1, 1)])
def test_interval_rejects_non_datetime(bad):
    with pytest.raises(IntervalError, match="start must be a datetime"):
        Interval(bad, at(1))


def test_interval_error_is_value_error():
    assert issubclass(IntervalError, ValueError)


# parse_interval


def test_parse_interval_from_iso_strings():
    record = {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T00:30:00+00:00"}
    assert parse_interval(record) == iv(0, 30)


def test_parse_interval_accepts_datetimes():
    assert parse_interval({"start": at(0), "end": at(5)}) == iv(0, 5)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ([at(0), at(1)], "must be a mapping"),
        ({"start": "2024-01-01T00:00:00Z"}, "exactly the keys"),
        ({"start": at(0), "end": at(1), "label": "x"}, "exactly the keys"),
        ({"start": "yesterday", "end": "2024-01-01T00:00:00Z"}, "start is not an ISO-8601"),
        ({"start": "2024-01-01T00:00:00", "end": "2024-01-01T01:00:00Z"}, "timezone-aware"),
        ({"start": "2024-01-01T00:00:00+02:00", "end": "2024-01-01T01:00:00Z"}, "in UTC"),
        ({"start": 1704067200, "end": 1704070800}, "must be a datetime"),
        ({"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T00:00:00Z"}, "strictly before"),
    ],
)
def test_parse_interval_rejects_malformed_records(record, message):
    with pytest.raises(IntervalError, match=message):
        parse_interval(record)


def test_parse_interval_error_does_not_echo_input():
    with pytest.raises(IntervalError) as excinfo:
        parse_interval({"start": "hunter2", "end": "2024-01-01T00:00:00Z"})
    assert "hunter2" not in str(excinfo.value)


# merge


def test_merge_empty():
    assert merge([]) == ()


def test_merge_overlapping_and_touching():
    assert merge([iv(0, 10), iv(5, 15), iv(15, 20), iv(30, 40)]) == (iv(0, 20), iv(30, 40))


def test_merge_contained_interval_is_absorbed():
    assert merge([iv(0, 60), iv(10, 20)]) == (iv(0, 60),)


def test_merge_duplicates_collapse():
    assert merge([iv(0, 5), iv(0, 5)]) == (iv(0, 5),)


def test_merge_is_independent_of_input_order():
    items = [iv(30, 40), iv(0, 10), iv(9, 12), iv(50, 51), iv(40, 45)]
    expected = (iv(0, 12), iv(30, 45), iv(50, 51))
    assert merge(items) == expected
    assert merge(reversed(items)) == expected


def test_merge_accepts_generator():
    assert merge(iv(i, i + 1) for i in range(3)) == (iv(0, 3),)


def test_merge_keeps_one_microsecond_gap():
    a = Interval(BASE, at(1))
    b = Interval(at(1) + timedelta(microseconds=1), at(2))
    assert merge([b, a]) == (a, b)


@pytest.mark.parametrize("bad", [None, "intervals", {"start": BASE}, 5])
def test_merge_rejects_non_iterable_input(bad):
    with pytest.raises(IntervalError, match="iterable of Interval"):
        merge(bad)


def test_merge_rejects_non_interval_items():
    with pytest.raises(IntervalError, match="only Interval instances"):
        merge([iv(0, 1), (at(1), at(2))])


# intersect


def test_intersect_empty_inputs():
    assert intersect([], [iv(0, 1)]) == ()
    assert intersect([iv(0, 1)], []) == ()


def test_intersect_overlaps():
    left = [iv(0, 10), iv(20, 30)]
    right = [iv(5, 25), iv(28, 40)]
    assert intersect(left, right) == (iv(5, 10), iv(20, 25), iv(28, 30))


def test_intersect_touching_intervals_do_not_overlap():
    assert intersect([iv(0, 10)], [iv(10, 20)]) == ()


def test_intersect_is_symmetric():
    left = [iv(0, 10), iv(20, 30)]
    right = [iv(5, 25)]
    assert intersect(left, right) == intersect(right, left)


def test_intersect_validates_both_sides():
    with pytest.raises(IntervalError):
        intersect([iv(0, 1)], ["x"])


# subtract


def test_subtract_nothing_removed_returns_merged_base():
    assert subtract([iv(5, 10), iv(0, 6)], []) == (iv(0, 10),)


def test_subtract_from_empty_base():
    assert subtract([], [iv(0, 10)]) == ()


def test_subtract_splits_interval():
    assert subtract([iv(0, 60)], [iv(10, 20), iv(30, 40)]) == (iv(0, 10), iv(20, 30), iv(40, 60))


def test_subtract_trims_edges():
    assert subtract([iv(10, 50)], [iv(0, 20), iv(40, 60)]) == (iv(20, 40),)


def test_subtract_covering_removal_leaves_nothing():
    assert subtract([iv(10, 20), iv(30, 40)], [iv(0, 100)]) == ()


def test_subtract_touching_removal_has_no_effect():
    assert subtract([iv(10, 20)], [iv(0, 10), iv(20, 30)]) == (iv(10, 20),)


def test_subtract_one_cut_spanning_two_base_intervals():
    assert subtract([iv(0, 10), iv(20, 30)], [iv(5, 25)]) == (iv(0, 5), iv(25, 30))


# gaps


def test_gaps_empty_and_single():
    assert gaps([]) == ()
    assert gaps([iv(0, 10)]) == ()


def test_gaps_between_merged_intervals():
    assert gaps([iv(30, 40), iv(0, 10), iv(5, 15)]) == (iv(15, 30),)


def test_gaps_touching_intervals_have_no_gap():
    assert gaps([iv(0, 10), iv(10, 20)]) == ()


def test_gaps_within_window_include_leading_and_trailing():
    window = iv(0, 100)
    assert gaps([iv(10, 20), iv(50, 60)], window) == (iv(0, 10), iv(20, 50), iv(60, 100))


def test_gaps_within_window_ignore_coverage_outside_window():
    assert gaps([iv(-50, 5), iv(95, 200)], iv(0, 100)) == (iv(5, 95),)


def test_gaps_empty_coverage_within_window_is_whole_window():
    assert gaps([], iv(0, 100)) == (iv(0, 100),)


def test_gaps_rejects_bad_window():
    with pytest.raises(IntervalError, match="window must be an Interval"):
        gaps([iv(0, 1)], (at(0), at(1)))


# total_duration


def test_total_duration_empty_is_zero():
    assert total_duration([]) == timedelta(0)


def test_total_duration_counts_overlap_once():
    assert total_duration([iv(0, 10), iv(5, 15), iv(20, 25)]) == timedelta(minutes=20)


def test_total_duration_is_exact_to_microseconds():
    items = [Interval(BASE, BASE + timedelta(microseconds=3)), Interval(at(1), at(1) + timedelta(microseconds=4))]
    assert total_duration(items) == timedelta(microseconds=7)


# summarize


def test_summarize_without_window():
    report = summarize([iv(20, 30), iv(0, 10), iv(5, 12)])
    assert report == MergeReport(
        merged=(iv(0, 12), iv(20, 30)),
        gaps=(iv(12, 20),),
        covered=timedelta(minutes=22),
        uncovered=timedelta(minutes=8),
    )


def test_summarize_with_window_clips_coverage():
    window = iv(5, 25)
    report = summarize([iv(0, 10), iv(20, 30)], window)
    assert report.merged == (iv(5, 10), iv(20, 25))
    assert report.gaps == (iv(10, 20),)
    assert report.covered + report.uncovered == window.duration


def test_summarize_empty():
    assert summarize([]) == MergeReport(merged=(), gaps=(), covered=timedelta(0), uncovered=timedelta(0))


def test_summarize_empty_with_window():
    report = summarize([], iv(0, 60))
    assert report.gaps == (iv(0, 60),)
    assert report.covered == timedelta(0)
    assert report.uncovered == timedelta(hours=1)


def test_summarize_rejects_bad_window():
    with pytest.raises(IntervalError, match="window must be an Interval"):
        summarize([iv(0, 1)], "2024")
