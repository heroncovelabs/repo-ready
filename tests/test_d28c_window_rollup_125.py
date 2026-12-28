from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28c_window_rollup_125 import (
    EPOCH,
    Sample,
    WindowStats,
    parse_sample,
    percentile,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)
MINUTE = timedelta(minutes=1)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


# parse_sample


def test_parse_sample_accepts_mapping_and_epoch_seconds():
    sample = parse_sample({"timestamp": 60, "value": 3})
    assert sample == Sample(EPOCH + MINUTE, 3.0)
    assert isinstance(sample.value, float)


def test_parse_sample_converts_aware_datetime_to_utc():
    plus_two = timezone(timedelta(hours=2))
    sample = parse_sample(Sample(datetime(2026, 1, 1, 2, tzinfo=plus_two), 1.5))
    assert sample.timestamp == T0
    assert sample.timestamp.tzinfo is UTC


@pytest.mark.parametrize(
    ("record", "error"),
    [
        ({"value": 1}, ValueError),
        ({"timestamp": 0}, ValueError),
        ({"timestamp": datetime(2026, 1, 1), "value": 1}, ValueError),
        ({"timestamp": "2026-01-01", "value": 1}, TypeError),
        ({"timestamp": True, "value": 1}, TypeError),
        ({"timestamp": float("nan"), "value": 1}, ValueError),
        ({"timestamp": 1e300, "value": 1}, ValueError),
        ({"timestamp": 0, "value": "1"}, TypeError),
        ({"timestamp": 0, "value": False}, TypeError),
        ({"timestamp": 0, "value": float("inf")}, ValueError),
        ((0, 1), TypeError),
        (None, TypeError),
    ],
)
def test_parse_sample_rejects_malformed_records(record, error):
    with pytest.raises(error):
        parse_sample(record)


# percentile


def test_percentile_interpolates_linearly():
    values = [4.0, 1.0, 3.0, 2.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 4.0
    assert percentile([float(n) for n in range(1, 21)], 95) == pytest.approx(19.05)


def test_percentile_single_value():
    assert percentile([7.0], 50) == 7.0
    assert percentile([7.0], 95) == 7.0


@pytest.mark.parametrize("q", [-1, 101, True, "50", float("nan")])
def test_percentile_rejects_bad_q(q):
    with pytest.raises(ValueError):
        percentile([1.0], q)


def test_percentile_rejects_empty():
    with pytest.raises(ValueError):
        percentile([], 50)


# rollup_fixed


def test_rollup_fixed_summarizes_half_open_window():
    records = [
        {"timestamp": at(0), "value": 1},
        {"timestamp": at(30), "value": 3},
        Sample(at(59.999), 2),
        {"timestamp": at(60), "value": 100},  # end is exclusive
        {"timestamp": at(-1), "value": 100},
    ]
    stats = rollup_fixed(records, at(0), at(60))
    assert stats == WindowStats(
        start=at(0),
        end=at(60),
        count=3,
        total=6.0,
        minimum=1.0,
        maximum=3.0,
        mean=2.0,
        p50=2.0,
        p95=pytest.approx(2.9),
    )
    assert not stats.is_gap


def test_rollup_fixed_empty_input_is_gap():
    stats = rollup_fixed([], at(0), at(60))
    assert stats.is_gap
    assert stats.count == 0
    assert stats.total == 0.0
    assert stats.p50 is None and stats.p95 is None and stats.mean is None


def test_rollup_fixed_rejects_inverted_window():
    with pytest.raises(ValueError, match="end must be after start"):
        rollup_fixed([], at(60), at(60))


def test_rollup_fixed_reports_malformed_record_index():
    with pytest.raises(TypeError, match="record 1"):
        rollup_fixed([{"timestamp": at(0), "value": 1}, {"timestamp": at(1), "value": None}], at(0), at(60))


@pytest.mark.parametrize("records", ["abc", {"timestamp": 0, "value": 1}, 5])
def test_rollup_fixed_rejects_non_iterable_records(records):
    with pytest.raises(TypeError):
        rollup_fixed(records, at(0), at(60))


# rollup_tumbling


def test_rollup_tumbling_buckets_and_fills_gaps_in_order():
    records = [
        Sample(at(185), 10),
        Sample(at(5), 1),
        Sample(at(59), 3),
        Sample(at(60), 5),
    ]
    windows = rollup_tumbling(records, MINUTE)
    assert [w.start for w in windows] == [at(0), at(60), at(120), at(180)]
    assert [w.end for w in windows] == [at(60), at(120), at(180), at(240)]
    assert [w.count for w in windows] == [2, 1, 0, 1]
    assert windows[0].p50 == 2.0
    assert windows[1].p95 == 5.0
    assert windows[2].is_gap and windows[2].minimum is None
    assert windows[3].total == 10.0


def test_rollup_tumbling_without_gap_filling():
    records = [Sample(at(0), 1), Sample(at(180), 2)]
    windows = rollup_tumbling(records, MINUTE, fill_gaps=False)
    assert [w.start for w in windows] == [at(0), at(180)]


def test_rollup_tumbling_is_independent_of_input_order():
    records = [Sample(at(n * 17), float(n)) for n in range(20)]
    assert rollup_tumbling(records, MINUTE) == rollup_tumbling(list(reversed(records)), MINUTE)


def test_rollup_tumbling_empty_input_without_range():
    assert rollup_tumbling([], MINUTE) == []
    assert rollup_tumbling([], MINUTE, start=at(0)) == []


def test_rollup_tumbling_explicit_range_snaps_outward_and_filters():
    records = [Sample(at(-30), 9), Sample(at(70), 1), Sample(at(200), 9)]
    windows = rollup_tumbling(records, MINUTE, start=at(10), end=at(130))
    assert [w.start for w in windows] == [at(0), at(60), at(120)]
    assert [w.count for w in windows] == [0, 1, 0]


def test_rollup_tumbling_range_end_on_boundary_is_exclusive():
    windows = rollup_tumbling([], MINUTE, start=at(0), end=at(120))
    assert [w.start for w in windows] == [at(0), at(60)]
    assert all(w.is_gap for w in windows)


def test_rollup_tumbling_respects_origin_alignment():
    origin = at(15)
    windows = rollup_tumbling([Sample(at(10), 1), Sample(at(20), 2)], MINUTE, origin=origin)
    assert [(w.start, w.count) for w in windows] == [(at(-45), 1), (at(15), 1)]


def test_rollup_tumbling_accepts_epoch_seconds_and_non_utc_offsets():
    plus_five = timezone(timedelta(hours=5))
    records = [
        {"timestamp": 3600, "value": 1},
        {"timestamp": datetime(1970, 1, 1, 6, 30, tzinfo=plus_five), "value": 2},
    ]
    windows = rollup_tumbling(records, timedelta(hours=1))
    assert [(w.start, w.count) for w in windows] == [(EPOCH + timedelta(hours=1), 2)]
    assert windows[0].start.tzinfo is UTC


def test_rollup_tumbling_enforces_max_buckets():
    records = [Sample(at(0), 1), Sample(at(600), 1)]
    assert len(rollup_tumbling(records, MINUTE, max_buckets=11)) == 11
    with pytest.raises(ValueError, match="max_buckets"):
        rollup_tumbling(records, MINUTE, max_buckets=10)
    assert len(rollup_tumbling(records, MINUTE, fill_gaps=False, max_buckets=2)) == 2


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"width": 60}, TypeError),
        ({"width": timedelta(0)}, ValueError),
        ({"width": -MINUTE}, ValueError),
        ({"width": MINUTE, "max_buckets": 0}, ValueError),
        ({"width": MINUTE, "max_buckets": True}, TypeError),
        ({"width": MINUTE, "origin": datetime(2026, 1, 1)}, ValueError),
        ({"width": MINUTE, "start": at(60), "end": at(0)}, ValueError),
        ({"width": MINUTE, "start": "yesterday"}, TypeError),
    ],
)
def test_rollup_tumbling_rejects_invalid_arguments(kwargs, error):
    with pytest.raises(error):
        rollup_tumbling([], **kwargs)


def test_rollup_tumbling_reports_malformed_record_index():
    with pytest.raises(ValueError, match="record 2: record is missing field"):
        rollup_tumbling([Sample(at(0), 1), Sample(at(1), 2), {"value": 3}], MINUTE)
