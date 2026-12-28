from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28c_window_rollup_145 import (
    MAX_BUCKETS,
    MetricPoint,
    WindowBucket,
    percentile,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def point(seconds: float, value: float) -> MetricPoint:
    return MetricPoint(timestamp=at(seconds), value=value)


# percentile


def test_percentile_nearest_rank():
    values = list(range(1, 21))
    assert percentile(values, 50) == 10
    assert percentile(values, 95) == 19
    assert percentile(values, 100) == 20


def test_percentile_single_value_and_unsorted_input():
    assert percentile([7.0], 50) == 7.0
    assert percentile([3, 1, 2], 50) == 2


@pytest.mark.parametrize("pct", [0, -1, 100.5])
def test_percentile_rejects_out_of_range(pct):
    with pytest.raises(ValueError):
        percentile([1.0], pct)


def test_percentile_rejects_bad_inputs():
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(TypeError):
        percentile([1.0], True)


# rollup_tumbling


def test_tumbling_empty_input():
    assert rollup_tumbling([], 60) == []


def test_tumbling_summarizes_single_window():
    buckets = rollup_tumbling([point(5, 3), point(10, 1), point(59, 2)], 60)
    assert buckets == [
        WindowBucket(
            start=T0,
            end=at(60),
            count=3,
            total=6.0,
            minimum=1.0,
            maximum=3.0,
            mean=2.0,
            p50=2.0,
            p95=3.0,
        )
    ]
    assert not buckets[0].is_gap


def test_tumbling_aligns_to_epoch_and_boundary_starts_new_window():
    buckets = rollup_tumbling([point(90, 1), point(120, 2)], 60)
    assert [(b.start, b.end, b.count) for b in buckets] == [
        (at(60), at(120), 1),
        (at(120), at(180), 1),
    ]


def test_tumbling_fills_gaps():
    buckets = rollup_tumbling([point(0, 1), point(185, 4)], 60)
    assert [b.start for b in buckets] == [T0, at(60), at(120), at(180)]
    gap = buckets[1]
    assert gap.is_gap
    assert gap.count == 0
    assert gap.total == 0.0
    assert gap.minimum is gap.maximum is gap.mean is gap.p50 is gap.p95 is None


def test_tumbling_without_gap_filling():
    buckets = rollup_tumbling([point(0, 1), point(185, 4)], 60, fill_gaps=False)
    assert [b.start for b in buckets] == [T0, at(180)]


def test_tumbling_output_is_order_independent():
    records = [point(s, v) for s, v in [(130, 5), (2, 1), (70, 3), (65, 2), (1, 9)]]
    assert rollup_tumbling(records, 60) == rollup_tumbling(records[::-1], 60)


def test_tumbling_accepts_mappings_epoch_seconds_and_offsets():
    epoch = T0.timestamp()
    plus_two = timezone(timedelta(hours=2))
    records = [
        {"timestamp": int(epoch), "value": 1},
        {"timestamp": epoch + 30.5, "value": 2.5},
        {"timestamp": datetime(2026, 1, 1, 2, 0, 45, tzinfo=plus_two), "value": 3},
    ]
    buckets = rollup_tumbling(records, 60)
    assert len(buckets) == 1
    assert buckets[0].start == T0
    assert buckets[0].start.tzinfo == UTC
    assert buckets[0].count == 3
    assert buckets[0].total == 6.5


def test_tumbling_p95_over_many_values():
    records = [point(i % 60, float(i)) for i in range(1, 101)]
    (bucket,) = rollup_tumbling(records, 60)
    assert bucket.count == 100
    assert bucket.p50 == 50.0
    assert bucket.p95 == 95.0
    assert bucket.mean == 50.5


def test_tumbling_accepts_generator():
    buckets = rollup_tumbling((point(s, 1) for s in (0, 1, 2)), 1)
    assert [b.count for b in buckets] == [1, 1, 1]


def test_tumbling_rejects_too_many_buckets():
    with pytest.raises(ValueError, match="buckets"):
        rollup_tumbling([point(0, 1), point(MAX_BUCKETS + 1, 1)], 1)


# rollup_fixed


def test_fixed_emits_every_window_in_range():
    buckets = rollup_fixed([point(70, 2)], 60, start=T0, end=at(180))
    assert [(b.start, b.count) for b in buckets] == [(T0, 0), (at(60), 1), (at(120), 0)]


def test_fixed_empty_input_fills_all_gaps():
    buckets = rollup_fixed([], 60, start=T0, end=at(120))
    assert len(buckets) == 2
    assert all(b.is_gap for b in buckets)


def test_fixed_empty_input_without_gap_filling():
    assert rollup_fixed([], 60, start=T0, end=at(120), fill_gaps=False) == []


def test_fixed_is_anchored_at_start_not_epoch():
    start = at(15)
    buckets = rollup_fixed([point(20, 1), point(80, 2)], 60, start=start, end=at(135))
    assert [(b.start, b.end, b.count) for b in buckets] == [
        (at(15), at(75), 1),
        (at(75), at(135), 1),
    ]


def test_fixed_range_is_half_open():
    records = [point(-1, 100), point(0, 1), point(119.999999, 2), point(120, 100)]
    buckets = rollup_fixed(records, 60, start=T0, end=at(120))
    assert [b.count for b in buckets] == [1, 1]
    assert buckets[1].maximum == 2.0


@pytest.mark.parametrize(
    "start, end, exc",
    [
        (T0, T0, ValueError),
        (at(60), T0, ValueError),
        (T0, at(90), ValueError),
        (datetime(2026, 1, 1), at(60), ValueError),
        (T0, "2026-01-01T00:01:00Z", TypeError),
    ],
)
def test_fixed_rejects_bad_range(start, end, exc):
    with pytest.raises(exc):
        rollup_fixed([], 60, start=start, end=end)


# validation


@pytest.mark.parametrize(
    "width, exc",
    [
        (0, ValueError),
        (-5, ValueError),
        (1.5, TypeError),
        (True, TypeError),
        ("60", TypeError),
    ],
)
def test_rejects_bad_width(width, exc):
    with pytest.raises(exc):
        rollup_tumbling([], width)
    with pytest.raises(exc):
        rollup_fixed([], width, start=T0, end=at(60))


@pytest.mark.parametrize("records", ["abc", b"abc", {"timestamp": 0, "value": 1}])
def test_rejects_non_iterable_records(records):
    with pytest.raises(TypeError):
        rollup_tumbling(records, 60)


@pytest.mark.parametrize(
    "record, exc, message",
    [
        ({"value": 1}, ValueError, "missing timestamp"),
        ({"timestamp": 0}, ValueError, "missing value"),
        ({}, ValueError, "missing timestamp, value"),
        (("2026", 1), TypeError, "MetricPoint or mapping"),
        ({"timestamp": "2026-01-01", "value": 1}, TypeError, "timestamp"),
        ({"timestamp": True, "value": 1}, TypeError, "timestamp"),
        ({"timestamp": float("nan"), "value": 1}, ValueError, "finite"),
        ({"timestamp": float("inf"), "value": 1}, ValueError, "finite"),
        ({"timestamp": datetime(2026, 1, 1), "value": 1}, ValueError, "timezone-aware"),
        ({"timestamp": 0, "value": "1"}, TypeError, "value"),
        ({"timestamp": 0, "value": None}, TypeError, "value"),
        ({"timestamp": 0, "value": False}, TypeError, "value"),
        ({"timestamp": 0, "value": float("nan")}, ValueError, "finite"),
        ({"timestamp": 0, "value": float("-inf")}, ValueError, "finite"),
        ({"timestamp": 0, "value": 10**400}, ValueError, "finite"),
    ],
)
def test_rejects_malformed_records(record, exc, message):
    with pytest.raises(exc, match=message):
        rollup_tumbling([point(0, 1), record], 60)


def test_error_names_record_index():
    with pytest.raises(TypeError, match="record 1 "):
        rollup_tumbling([point(0, 1), {"timestamp": 0, "value": "x"}], 60)


def test_rejects_malformed_metric_point():
    with pytest.raises(ValueError, match="timezone-aware"):
        rollup_fixed([MetricPoint(datetime(2026, 1, 1), 1.0)], 60, start=T0, end=at(60))
