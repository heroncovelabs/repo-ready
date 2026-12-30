from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d30a_interval_merge_229 import (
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

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def iv(start_min: int, end_min: int) -> Interval:
    """Interval measured in minutes from BASE."""
    return Interval(BASE + timedelta(minutes=start_min), BASE + timedelta(minutes=end_min))


# --- parse_timestamp -------------------------------------------------------


def test_parse_timestamp_basic() -> None:
    assert parse_timestamp("2024-01-01T00:00:00Z") == BASE


def test_parse_timestamp_fraction_padding() -> None:
    parsed = parse_timestamp("2024-01-01T00:00:00.5Z")
    assert parsed.microsecond == 500000
    assert parse_timestamp("2024-01-01T00:00:00.000001Z").microsecond == 1


def test_parse_timestamp_is_utc_aware() -> None:
    assert parse_timestamp("2024-06-30T12:34:56Z").tzinfo is timezone.utc


@pytest.mark.parametrize(
    "text",
    [
        "0001-01-01T00:00:00Z",
        "9999-12-31T23:59:59.999999Z",
        "2024-02-29T00:00:00Z",
    ],
)
def test_parse_timestamp_boundaries(text: str) -> None:
    parse_timestamp(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01T00:00:00",
        "2024-01-01T00:00:00Z\n",
        " 2024-01-01T00:00:00Z",
        "2024-01-01 00:00:00Z",
        "2024-01-01T00:00:00+00:00",
        "2024-01-01T00:00:00z",
        "2024-1-01T00:00:00Z",
        "2024-01-01T00:00Z",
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
def test_parse_timestamp_rejects_malformed(text: str) -> None:
    with pytest.raises(IntervalError):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 0, b"2024-01-01T00:00:00Z", BASE])
def test_parse_timestamp_rejects_non_string(value: object) -> None:
    with pytest.raises(IntervalError, match="must be a string"):
        parse_timestamp(value)  # type: ignore[arg-type]


# --- Interval --------------------------------------------------------------


def test_interval_duration() -> None:
    assert iv(0, 90).duration == timedelta(minutes=90)


def test_interval_normalizes_zero_offset_timezone() -> None:
    zero = timezone(timedelta(0), "Zulu")
    item = Interval(datetime(2024, 1, 1, tzinfo=zero), datetime(2024, 1, 2, tzinfo=zero))
    assert item.start.tzinfo is timezone.utc
    assert item == Interval(BASE, BASE + timedelta(days=1))


def test_interval_is_frozen() -> None:
    item = iv(0, 1)
    with pytest.raises(AttributeError):
        item.start = BASE  # type: ignore[misc]


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        (BASE, BASE, "before end"),
        (BASE + timedelta(seconds=1), BASE, "before end"),
        (datetime(2024, 1, 1), BASE, "naive"),
        (BASE, datetime(2024, 1, 2), "naive"),
        (datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=1))), BASE, "must be UTC"),
        ("2024-01-01T00:00:00Z", BASE, "must be a datetime"),
        (date(2024, 1, 1), BASE, "must be a datetime"),
        (BASE, None, "must be a datetime"),
    ],
)
def test_interval_rejects_invalid(start: object, end: object, message: str) -> None:
    with pytest.raises(IntervalError, match=message):
        Interval(start, end)  # type: ignore[arg-type]


# --- parse_interval / parse_intervals --------------------------------------


def test_parse_interval_happy_path() -> None:
    item = parse_interval({"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"})
    assert item == iv(0, 60)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"], "must be a mapping"),
        (None, "must be a mapping"),
        ({}, "missing keys: end, start"),
        ({"start": "2024-01-01T00:00:00Z"}, "missing keys: end"),
        (
            {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z", "note": "x"},
            "unexpected keys: 'note'",
        ),
        ({"start": "2024-01-01T00:00:00Z", "end": "nope"}, "invalid UTC timestamp"),
        ({"start": "2024-01-01T00:00:00Z", "end": 5}, "must be a string"),
        ({"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T01:00:00Z"}, "before end"),
    ],
)
def test_parse_interval_rejects_malformed(record: object, message: str) -> None:
    with pytest.raises(IntervalError, match=message):
        parse_interval(record)


def test_parse_intervals_reports_index() -> None:
    records = [
        {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"},
        {"start": "2024-01-01T02:00:00Z"},
    ]
    with pytest.raises(IntervalError, match=r"^record 1: "):
        parse_intervals(records)


def test_parse_intervals_empty_and_order_preserved() -> None:
    assert parse_intervals([]) == []
    records = [
        {"start": "2024-01-01T02:00:00Z", "end": "2024-01-01T03:00:00Z"},
        {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"},
    ]
    assert parse_intervals(records) == [iv(120, 180), iv(0, 60)]


@pytest.mark.parametrize("records", ["abc", {"start": "x", "end": "y"}, None, 3])
def test_parse_intervals_rejects_non_iterable(records: object) -> None:
    with pytest.raises(IntervalError, match="iterable"):
        parse_intervals(records)  # type: ignore[arg-type]


# --- merge / gaps / total_duration ----------------------------------------


def test_merge_empty() -> None:
    assert merge([]) == []
    assert gaps([]) == []
    assert total_duration([]) == timedelta(0)


def test_merge_overlapping_touching_and_disjoint() -> None:
    assert merge([iv(0, 10), iv(5, 15), iv(15, 20), iv(30, 40)]) == [iv(0, 20), iv(30, 40)]


def test_merge_contained_and_duplicate() -> None:
    assert merge([iv(0, 100), iv(10, 20), iv(10, 20), iv(0, 100)]) == [iv(0, 100)]


def test_merge_is_order_independent() -> None:
    items = [iv(50, 60), iv(0, 10), iv(8, 12), iv(30, 31), iv(12, 13)]
    expected = [iv(0, 13), iv(30, 31), iv(50, 60)]
    assert merge(items) == expected
    assert merge(reversed(items)) == expected
    assert merge(iter(items)) == expected


def test_merge_microsecond_gap_is_kept() -> None:
    a = Interval(BASE, BASE + timedelta(seconds=1))
    b = Interval(BASE + timedelta(seconds=1, microseconds=1), BASE + timedelta(seconds=2))
    assert merge([b, a]) == [a, b]
    assert gaps([a, b]) == [Interval(a.end, b.start)]


def test_gaps_exact() -> None:
    assert gaps([iv(40, 50), iv(0, 10), iv(5, 20)]) == [iv(20, 40)]
    assert gaps([iv(0, 10), iv(10, 20)]) == []


def test_total_duration_counts_overlap_once() -> None:
    assert total_duration([iv(0, 10), iv(5, 15), iv(20, 25)]) == timedelta(minutes=20)


@pytest.mark.parametrize(
    "bad",
    [
        "2024-01-01T00:00:00Z",
        iv(0, 1),
        {"start": "a", "end": "b"},
        None,
        [iv(0, 1), (BASE, BASE + timedelta(1))],
        [None],
    ],
)
def test_operations_reject_bad_collections(bad: object) -> None:
    for func in (merge, gaps, total_duration, summarize):
        with pytest.raises(IntervalError):
            func(bad)  # type: ignore[arg-type]
    with pytest.raises(IntervalError):
        intersect([iv(0, 1)], bad)  # type: ignore[arg-type]
    with pytest.raises(IntervalError):
        subtract(bad, [iv(0, 1)])  # type: ignore[arg-type]


# --- intersect -------------------------------------------------------------


def test_intersect_empty_sides() -> None:
    assert intersect([], [iv(0, 10)]) == []
    assert intersect([iv(0, 10)], []) == []


def test_intersect_overlaps() -> None:
    left = [iv(0, 10), iv(20, 30)]
    right = [iv(5, 25), iv(28, 40)]
    assert intersect(left, right) == [iv(5, 10), iv(20, 25), iv(28, 30)]
    assert intersect(right, left) == intersect(left, right)


def test_intersect_touching_is_empty() -> None:
    assert intersect([iv(0, 10)], [iv(10, 20)]) == []


def test_intersect_merges_inputs_first() -> None:
    assert intersect([iv(0, 5), iv(5, 10)], [iv(3, 7)]) == [iv(3, 7)]


# --- subtract --------------------------------------------------------------


def test_subtract_empty() -> None:
    assert subtract([], [iv(0, 10)]) == []
    assert subtract([iv(0, 10)], []) == [iv(0, 10)]


def test_subtract_middle_and_edges() -> None:
    assert subtract([iv(0, 100)], [iv(10, 20), iv(50, 60)]) == [
        iv(0, 10),
        iv(20, 50),
        iv(60, 100),
    ]
    assert subtract([iv(0, 100)], [iv(0, 10), iv(90, 100)]) == [iv(10, 90)]


def test_subtract_full_cover_and_disjoint() -> None:
    assert subtract([iv(10, 20)], [iv(0, 30)]) == []
    assert subtract([iv(10, 20)], [iv(0, 10), iv(20, 30)]) == [iv(10, 20)]


def test_subtract_cut_spanning_multiple_base_intervals() -> None:
    base = [iv(0, 10), iv(20, 30), iv(40, 50)]
    assert subtract(base, [iv(5, 45)]) == [iv(0, 5), iv(45, 50)]


def test_subtract_and_intersect_partition_base() -> None:
    base = [iv(0, 30), iv(50, 70)]
    other = [iv(10, 55), iv(65, 90)]
    kept = subtract(base, other)
    common = intersect(base, other)
    assert merge(kept + common) == merge(base)
    assert total_duration(kept) + total_duration(common) == total_duration(base)


# --- summarize -------------------------------------------------------------


def test_summarize_empty() -> None:
    report = summarize([])
    assert report == IntervalReport(merged=(), gaps=(), covered=timedelta(0), gap_total=timedelta(0))
    assert report.span is None


def test_summarize_reports_gaps_and_totals() -> None:
    report = summarize([iv(60, 90), iv(0, 30), iv(20, 40)])
    assert report.merged == (iv(0, 40), iv(60, 90))
    assert report.gaps == (iv(40, 60),)
    assert report.covered == timedelta(minutes=70)
    assert report.gap_total == timedelta(minutes=20)
    assert report.span == iv(0, 90)
    assert report.covered + report.gap_total == report.span.duration


def test_summarize_is_deterministic() -> None:
    items = [iv(5, 6), iv(1, 2), iv(3, 4)]
    assert summarize(items) == summarize(list(reversed(items)))
