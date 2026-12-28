from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28c_window_rollup_025 import (
    Sample,
    WindowBucket,
    WindowMode,
    percentile,
    rollup_windows,
    samples_from_records,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, second, tzinfo=UTC)


def sample(hour: int, minute: int, value: float) -> Sample:
    return Sample(at(hour, minute), value)


# --- percentile -------------------------------------------------------------


def test_percentile_interpolates_between_ranks():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([4, 1, 3, 2], 95) == pytest.approx(3.85)


def test_percentile_bounds_and_single_value():
    assert percentile([5, 1, 9], 0) == 1.0
    assert percentile([5, 1, 9], 100) == 9.0
    assert percentile([7.5], 95) == 7.5


@pytest.mark.parametrize("q", [-1, 100.5, True, "50"])
def test_percentile_rejects_bad_q(q):
    with pytest.raises(ValueError):
        percentile([1.0], q)


def test_percentile_rejects_empty():
    with pytest.raises(ValueError):
        percentile([], 50)


# --- Sample -----------------------------------------------------------------


def test_sample_normalises_to_utc_float():
    plus_two = timezone(timedelta(hours=2))
    s = Sample(datetime(2026, 1, 1, 12, tzinfo=plus_two), 3)
    assert s.timestamp == at(10)
    assert s.timestamp.tzinfo is UTC
    assert isinstance(s.value, float)


def test_sample_rejects_naive_timestamp():
    with pytest.raises(ValueError):
        Sample(datetime(2026, 1, 1), 1.0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_sample_rejects_non_finite_value(value):
    with pytest.raises(ValueError):
        Sample(at(0), value)


@pytest.mark.parametrize("value", [True, "1", None])
def test_sample_rejects_non_numeric_value(value):
    with pytest.raises(TypeError):
        Sample(at(0), value)


def test_sample_rejects_non_datetime_timestamp():
    with pytest.raises(TypeError):
        Sample("2026-01-01T00:00:00Z", 1.0)


# --- samples_from_records ---------------------------------------------------


def test_samples_from_records_accepts_supported_timestamp_forms():
    records = [
        {"timestamp": "2026-01-01T00:00:00Z", "value": 1},
        {"timestamp": "2026-01-01T02:00:00+02:00", "value": 2.5},
        {"timestamp": at(0).timestamp(), "value": 3},
        {"timestamp": at(0), "value": 4},
    ]
    samples = samples_from_records(records)
    assert [s.timestamp for s in samples] == [at(0)] * 4
    assert [s.value for s in samples] == [1.0, 2.5, 3.0, 4.0]


def test_samples_from_records_empty():
    assert samples_from_records([]) == ()


@pytest.mark.parametrize(
    "record, message",
    [
        ("not a mapping", "mapping"),
        ({"value": 1}, "missing keys: timestamp"),
        ({}, "missing keys: timestamp, value"),
        ({"timestamp": "yesterday", "value": 1}, "ISO-8601"),
        ({"timestamp": "2026-01-01T00:00:00", "value": 1}, "UTC offset"),
        ({"timestamp": float("nan"), "value": 1}, "finite"),
        ({"timestamp": 1e20, "value": 1}, "out of range"),
        ({"timestamp": None, "value": 1}, "number"),
        ({"timestamp": 0, "value": "x"}, "number"),
        ({"timestamp": 0, "value": float("inf")}, "finite"),
    ],
)
def test_samples_from_records_rejects_malformed(record, message):
    with pytest.raises(ValueError, match=r"record 1: .*" + message):
        samples_from_records([{"timestamp": 0, "value": 0}, record])


# --- rollup_windows: fixed --------------------------------------------------


def test_fixed_windows_align_to_epoch_and_summarise():
    samples = [
        sample(0, 10, 1.0),
        sample(0, 50, 3.0),
        sample(0, 20, 2.0),
        sample(1, 5, 10.0),
    ]
    buckets = rollup_windows(samples, window_s=3600)
    assert buckets == (
        WindowBucket(at(0), at(1), 3, 6.0, 1.0, 3.0, 2.0, 2.0, pytest.approx(2.9)),
        WindowBucket(at(1), at(2), 1, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0),
    )


def test_fixed_windows_fill_gaps():
    buckets = rollup_windows([sample(0, 0, 1.0), sample(3, 0, 2.0)], window_s=3600)
    assert [b.start for b in buckets] == [at(0), at(1), at(2), at(3)]
    assert [b.is_gap for b in buckets] == [False, True, True, False]
    gap = buckets[1]
    assert gap == WindowBucket(at(1), at(2), 0, 0.0, None, None, None, None, None)


def test_fill_missing_false_omits_gaps():
    buckets = rollup_windows(
        [sample(3, 0, 2.0), sample(0, 0, 1.0)], window_s=3600, fill_missing=False
    )
    assert [b.start for b in buckets] == [at(0), at(3)]


def test_sample_on_boundary_belongs_to_next_window():
    buckets = rollup_windows([sample(0, 59, 1.0), sample(1, 0, 2.0)], window_s=3600)
    assert [(b.start, b.count) for b in buckets] == [(at(0), 1), (at(1), 1)]


def test_range_bounds_filter_samples_and_fill_whole_range():
    samples = [sample(0, 30, 1.0), sample(2, 30, 2.0), sample(4, 0, 3.0)]
    buckets = rollup_windows(samples, window_s=3600, start=at(1), end=at(4))
    assert [b.start for b in buckets] == [at(1), at(2), at(3)]
    assert [b.count for b in buckets] == [0, 1, 0]


def test_unaligned_range_emits_overlapping_fixed_windows():
    buckets = rollup_windows([], window_s=3600, start=at(0, 30), end=at(2, 15))
    assert [b.start for b in buckets] == [at(0), at(1), at(2)]
    assert all(b.is_gap for b in buckets)


def test_empty_input_without_bounds_returns_empty():
    assert rollup_windows([], window_s=60) == ()
    assert rollup_windows([], window_s=60, start=at(0)) == ()


def test_empty_after_filtering_with_only_end_bound():
    assert rollup_windows([sample(5, 0, 1.0)], window_s=60, end=at(1)) == ()


def test_output_is_independent_of_input_order():
    samples = [sample(0, m, float(m)) for m in range(0, 60, 7)]
    forward = rollup_windows(samples, window_s=900)
    assert rollup_windows(list(reversed(samples)), window_s=900) == forward


def test_pre_epoch_timestamps_are_bucketed_correctly():
    before = datetime(1969, 12, 31, 23, 30, tzinfo=UTC)
    buckets = rollup_windows([Sample(before, 1.0)], window_s=3600)
    assert buckets[0].start == datetime(1969, 12, 31, 23, tzinfo=UTC)
    assert buckets[0].end == datetime(1970, 1, 1, tzinfo=UTC)


def test_non_utc_bounds_are_normalised():
    plus_one = timezone(timedelta(hours=1))
    buckets = rollup_windows(
        [], window_s=3600, start=datetime(2026, 1, 1, 1, tzinfo=plus_one), end=at(1)
    )
    assert [b.start for b in buckets] == [at(0)]
    assert buckets[0].start.tzinfo is UTC


# --- rollup_windows: tumbling -----------------------------------------------


def test_tumbling_windows_align_to_first_sample():
    samples = [sample(0, 7, 1.0), sample(0, 20, 2.0), sample(0, 40, 3.0)]
    buckets = rollup_windows(samples, window_s=900, mode=WindowMode.TUMBLING)
    assert [(b.start, b.end, b.count) for b in buckets] == [
        (at(0, 7), at(0, 22), 2),
        (at(0, 22), at(0, 37), 0),
        (at(0, 37), at(0, 52), 1),
    ]


def test_tumbling_windows_align_to_explicit_start():
    buckets = rollup_windows(
        [sample(0, 10, 5.0)], window_s=600, mode="tumbling", start=at(0, 3), end=at(0, 20)
    )
    assert [(b.start, b.count) for b in buckets] == [(at(0, 3), 1), (at(0, 13), 0)]


def test_tumbling_single_sample():
    buckets = rollup_windows([sample(0, 0, 4.0)], window_s=60, mode=WindowMode.TUMBLING)
    assert buckets == (WindowBucket(at(0), at(0, 1), 1, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0),)


def test_p50_p95_over_many_values():
    samples = [Sample(at(0, 0, s), float(s)) for s in range(1, 21)]
    (bucket,) = rollup_windows(samples, window_s=60)
    assert bucket.count == 20
    assert bucket.p50 == pytest.approx(10.5)
    assert bucket.p95 == pytest.approx(19.05)
    assert bucket.mean == pytest.approx(10.5)


# --- rollup_windows: validation ---------------------------------------------


@pytest.mark.parametrize("window_s", [0, -60, 1.5, True, "60", None])
def test_rejects_invalid_window(window_s):
    with pytest.raises(ValueError, match="window_s"):
        rollup_windows([], window_s=window_s)


def test_rejects_unknown_mode():
    with pytest.raises(ValueError):
        rollup_windows([], window_s=60, mode="sliding")


def test_rejects_non_sample_items():
    with pytest.raises(TypeError, match=r"samples\[1\]"):
        rollup_windows([sample(0, 0, 1.0), (at(0), 1.0)], window_s=60)


def test_rejects_inverted_or_empty_range():
    with pytest.raises(ValueError, match="earlier"):
        rollup_windows([], window_s=60, start=at(1), end=at(1))
    with pytest.raises(ValueError, match="earlier"):
        rollup_windows([], window_s=60, start=at(2), end=at(1))


def test_rejects_naive_or_non_datetime_bounds():
    with pytest.raises(ValueError, match="start"):
        rollup_windows([], window_s=60, start=datetime(2026, 1, 1))
    with pytest.raises(TypeError, match="end"):
        rollup_windows([], window_s=60, end="2026-01-01")


def test_rejects_non_bool_fill_missing():
    with pytest.raises(TypeError, match="fill_missing"):
        rollup_windows([], window_s=60, fill_missing=1)
