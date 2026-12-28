from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28c_window_rollup_215 import (
    EPOCH,
    MetricSample,
    RollupResult,
    WindowRollupError,
    fixed_rollup,
    percentile,
    tumbling_rollup,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T0_S = int((T0 - EPOCH).total_seconds())


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


# --- percentile -------------------------------------------------------------


def test_percentile_nearest_rank():
    values = [float(v) for v in range(1, 21)]
    assert percentile(values, 50) == 10.0
    assert percentile(values, 95) == 19.0
    assert percentile(values, 100) == 20.0
    assert percentile(values, 0) == 1.0


def test_percentile_single_value_and_unsorted_input():
    assert percentile([7.0], 95) == 7.0
    assert percentile([3.0, 1.0, 2.0], 50) == 2.0


@pytest.mark.parametrize("pct", [-1, 100.5, True, "50"])
def test_percentile_rejects_bad_pct(pct):
    with pytest.raises(WindowRollupError):
        percentile([1.0], pct)


def test_percentile_rejects_empty():
    with pytest.raises(WindowRollupError):
        percentile([], 50)


# --- tumbling_rollup --------------------------------------------------------


def test_tumbling_happy_path_with_stats():
    samples = [
        {"timestamp": at(0), "value": 1},
        {"timestamp": at(10), "value": 3},
        {"timestamp": at(59), "value": 2},
        {"timestamp": at(60), "value": 10},
    ]
    result = tumbling_rollup(samples, 60)
    assert isinstance(result, RollupResult)
    assert result.window_s == 60
    assert result.dropped == 0
    assert result.sample_count == 4
    first, second = result.buckets
    assert (first.start, first.end) == (at(0), at(60))
    assert first.count == 3
    assert first.total == 6.0
    assert (first.minimum, first.maximum, first.mean) == (1.0, 3.0, 2.0)
    assert (first.p50, first.p95) == (2.0, 3.0)
    assert (second.start, second.count, second.p50, second.p95) == (at(60), 1, 10.0, 10.0)


def test_tumbling_fills_missing_buckets():
    samples = [MetricSample(at(0), 1.0), MetricSample(at(185), 4.0)]
    result = tumbling_rollup(samples, 60)
    assert [b.start for b in result.buckets] == [at(0), at(60), at(120), at(180)]
    assert [b.count for b in result.buckets] == [1, 0, 0, 1]
    gap = result.buckets[1]
    assert gap.is_gap
    assert gap.total == 0.0
    assert gap.minimum is gap.maximum is gap.mean is gap.p50 is gap.p95 is None


def test_tumbling_without_gap_filling_skips_empty_windows():
    samples = [MetricSample(at(0), 1.0), MetricSample(at(185), 4.0)]
    result = tumbling_rollup(samples, 60, fill_gaps=False)
    assert [b.start for b in result.buckets] == [at(0), at(180)]
    assert not any(b.is_gap for b in result.buckets)


def test_tumbling_empty_input_yields_no_buckets():
    result = tumbling_rollup([], 60)
    assert result.buckets == ()
    assert result.sample_count == 0


def test_tumbling_output_is_independent_of_input_order():
    samples = [MetricSample(at(s), float(s)) for s in (0, 30, 61, 125, 299)]
    forward = tumbling_rollup(samples, 60)
    backward = tumbling_rollup(list(reversed(samples)), 60)
    assert forward == backward
    starts = [b.start for b in forward.buckets]
    assert starts == sorted(starts)


def test_tumbling_accepts_epoch_seconds_and_aligns_to_epoch():
    result = tumbling_rollup([{"timestamp": T0_S + 90, "value": 5}], 60)
    (bucket,) = result.buckets
    assert bucket.start == at(60)
    assert bucket.start.tzinfo == timezone.utc


def test_tumbling_custom_origin_shifts_alignment():
    result = tumbling_rollup([MetricSample(at(10), 1.0)], 60, origin=at(30))
    (bucket,) = result.buckets
    assert (bucket.start, bucket.end) == (at(-30), at(30))


def test_tumbling_converts_non_utc_timestamps():
    plus_two = timezone(timedelta(hours=2))
    local = datetime(2026, 1, 1, 2, 0, 30, tzinfo=plus_two)
    (bucket,) = tumbling_rollup([MetricSample(local, 1.0)], 60).buckets
    assert bucket.start == T0
    assert bucket.start.utcoffset() == timedelta(0)


def test_tumbling_boundary_timestamp_starts_new_window():
    result = tumbling_rollup([MetricSample(at(59.999), 1.0), MetricSample(at(60), 2.0)], 60)
    assert [b.count for b in result.buckets] == [1, 1]


def test_tumbling_handles_pre_epoch_timestamps():
    (bucket,) = tumbling_rollup([{"timestamp": -1, "value": 1}], 60).buckets
    assert bucket.start == EPOCH - timedelta(seconds=60)


def test_tumbling_max_buckets_guard():
    samples = [MetricSample(at(0), 1.0), MetricSample(at(600), 1.0)]
    with pytest.raises(WindowRollupError, match="max_buckets"):
        tumbling_rollup(samples, 60, max_buckets=10)
    assert len(tumbling_rollup(samples, 60, max_buckets=11).buckets) == 11


# --- fixed_rollup -----------------------------------------------------------


def test_fixed_covers_whole_range_and_counts_dropped():
    samples = [
        MetricSample(at(-1), 99.0),
        MetricSample(at(0), 1.0),
        MetricSample(at(150), 2.0),
        MetricSample(at(180), 99.0),
    ]
    result = fixed_rollup(samples, 60, start=at(0), end=at(180))
    assert [b.start for b in result.buckets] == [at(0), at(60), at(120)]
    assert [b.count for b in result.buckets] == [1, 0, 1]
    assert result.dropped == 2
    assert result.sample_count == 2
    assert result.buckets[-1].end == at(180)


def test_fixed_empty_input_fills_every_window():
    result = fixed_rollup([], 60, start=at(0), end=at(120))
    assert len(result.buckets) == 2
    assert all(b.is_gap for b in result.buckets)


def test_fixed_without_gap_filling():
    samples = [MetricSample(at(130), 2.0)]
    result = fixed_rollup(samples, 60, start=at(0), end=at(180), fill_gaps=False)
    assert [b.start for b in result.buckets] == [at(120)]
    assert fixed_rollup([], 60, start=at(0), end=at(180), fill_gaps=False).buckets == ()


def test_fixed_accepts_epoch_bounds():
    result = fixed_rollup([{"timestamp": T0_S + 5, "value": 1}], 60, start=T0_S, end=T0_S + 60)
    assert result.buckets[0].start == T0
    assert result.buckets[0].count == 1


def test_fixed_p95_over_many_samples():
    samples = [MetricSample(at(i), float(i + 1)) for i in range(100)]
    (bucket,) = fixed_rollup(samples, 100, start=at(0), end=at(100)).buckets
    assert (bucket.p50, bucket.p95, bucket.count) == (50.0, 95.0, 100)
    assert math.isclose(bucket.mean, 50.5)


@pytest.mark.parametrize(
    ("start", "end", "match"),
    [
        (at(60), at(60), "after start"),
        (at(60), at(0), "after start"),
        (at(0), at(90), "multiple"),
    ],
)
def test_fixed_rejects_bad_ranges(start, end, match):
    with pytest.raises(WindowRollupError, match=match):
        fixed_rollup([], 60, start=start, end=end)


def test_fixed_max_buckets_guard():
    with pytest.raises(WindowRollupError, match="max_buckets"):
        fixed_rollup([], 1, start=at(0), end=at(11), max_buckets=10)


def test_fixed_rejects_naive_bounds():
    with pytest.raises(WindowRollupError, match="timezone-aware"):
        fixed_rollup([], 60, start=datetime(2026, 1, 1), end=at(60))


# --- invalid input ----------------------------------------------------------


@pytest.mark.parametrize("window_s", [0, -60, 1.5, True, "60", None])
def test_rejects_bad_window(window_s):
    with pytest.raises(WindowRollupError, match="window_s"):
        tumbling_rollup([], window_s)
    with pytest.raises(WindowRollupError, match="window_s"):
        fixed_rollup([], window_s, start=at(0), end=at(60))


@pytest.mark.parametrize("max_buckets", [0, -1, 2.0, False])
def test_rejects_bad_max_buckets(max_buckets):
    with pytest.raises(WindowRollupError, match="max_buckets"):
        tumbling_rollup([], 60, max_buckets=max_buckets)


@pytest.mark.parametrize("samples", [None, "abc", {"timestamp": 0, "value": 1}, 42])
def test_rejects_non_iterable_samples(samples):
    with pytest.raises(WindowRollupError, match="iterable"):
        tumbling_rollup(samples, 60)


@pytest.mark.parametrize(
    ("record", "match"),
    [
        ({"value": 1}, "needs 'timestamp' and 'value'"),
        ({"timestamp": 0}, "needs 'timestamp' and 'value'"),
        ((0, 1), "MetricSample or mapping"),
        ({"timestamp": datetime(2026, 1, 1), "value": 1}, "timezone-aware"),
        ({"timestamp": "2026-01-01", "value": 1}, "datetime or epoch"),
        ({"timestamp": True, "value": 1}, "datetime or epoch"),
        ({"timestamp": math.nan, "value": 1}, "finite"),
        ({"timestamp": 0, "value": "1"}, "value must be a number"),
        ({"timestamp": 0, "value": None}, "value must be a number"),
        ({"timestamp": 0, "value": False}, "value must be a number"),
        ({"timestamp": 0, "value": math.inf}, "value must be finite"),
        (MetricSample(0, math.nan), "value must be finite"),
    ],
)
def test_rejects_malformed_records_with_index(record, match):
    samples = [{"timestamp": 0, "value": 1}, record]
    with pytest.raises(WindowRollupError, match=match) as excinfo:
        tumbling_rollup(samples, 60)
    assert "record 1" in str(excinfo.value)


def test_rejects_bad_origin():
    with pytest.raises(WindowRollupError, match="origin"):
        tumbling_rollup([], 60, origin=math.inf)


def test_error_is_value_error():
    assert issubclass(WindowRollupError, ValueError)
