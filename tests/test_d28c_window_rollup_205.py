from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28c_window_rollup_205 import (
    MAX_BUCKETS,
    RollupReport,
    WindowBucket,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)
MINUTE = timedelta(minutes=1)


def rec(metric, value, offset_s):
    return {"metric": metric, "value": value, "timestamp": T0 + timedelta(seconds=offset_s)}


# --- rollup_fixed -----------------------------------------------------------


def test_fixed_summarizes_each_metric_in_window():
    records = [rec("lat", float(v), v) for v in range(1, 11)] + [rec("err", 1, 5)]
    report = rollup_fixed(records, start=T0, end=T0 + MINUTE)

    assert [b.metric for b in report.buckets] == ["err", "lat"]
    lat = report.buckets[1]
    assert lat == WindowBucket(
        metric="lat",
        start=T0,
        end=T0 + MINUTE,
        count=10,
        total=55.0,
        minimum=1.0,
        maximum=10.0,
        mean=5.5,
        p50=5.5,
        p95=pytest.approx(9.55),
    )
    assert report.accepted == 11
    assert report.skipped == 0
    assert report.out_of_range == 0


def test_fixed_window_is_half_open():
    records = [rec("m", 1, -1), rec("m", 2, 0), rec("m", 3, 59), rec("m", 4, 60)]
    report = rollup_fixed(records, start=T0, end=T0 + MINUTE)

    assert report.buckets[0].count == 2
    assert report.buckets[0].total == 5.0
    assert report.accepted == 2
    assert report.out_of_range == 2


def test_fixed_empty_input():
    assert rollup_fixed([], start=T0, end=T0 + MINUTE) == RollupReport((), 0, 0, 0)


def test_fixed_converts_bounds_and_timestamps_to_utc():
    plus_two = timezone(timedelta(hours=2))
    start = datetime(2026, 1, 1, 2, tzinfo=plus_two)
    records = [{"metric": "m", "value": 1, "timestamp": T0.timestamp() + 30}]
    report = rollup_fixed(records, start=start, end=start + MINUTE)

    assert report.buckets[0].start == T0
    assert report.buckets[0].start.tzinfo == UTC
    assert report.buckets[0].count == 1


def test_fixed_single_value_percentiles():
    report = rollup_fixed([rec("m", 7, 0)], start=T0, end=T0 + MINUTE)
    bucket = report.buckets[0]
    assert (bucket.p50, bucket.p95, bucket.minimum, bucket.maximum) == (7.0, 7.0, 7.0, 7.0)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"start": T0, "end": T0}, ValueError),
        ({"start": T0 + MINUTE, "end": T0}, ValueError),
        ({"start": datetime(2026, 1, 1), "end": T0 + MINUTE}, TypeError),
        ({"start": T0, "end": "2026-01-02"}, TypeError),
    ],
)
def test_fixed_rejects_invalid_bounds(kwargs, error):
    with pytest.raises(error):
        rollup_fixed([], **kwargs)


@pytest.mark.parametrize("records", ["abc", b"abc", None, {"metric": "m"}, 5])
def test_rejects_non_sequence_records(records):
    with pytest.raises(TypeError):
        rollup_fixed(records, start=T0, end=T0 + MINUTE)
    with pytest.raises(TypeError):
        rollup_tumbling(records, width=MINUTE)


# --- malformed records ------------------------------------------------------


@pytest.mark.parametrize(
    "record",
    [
        "not a mapping",
        None,
        {"value": 1, "timestamp": T0},
        {"metric": "", "value": 1, "timestamp": T0},
        {"metric": "   ", "value": 1, "timestamp": T0},
        {"metric": 3, "value": 1, "timestamp": T0},
        {"metric": "m", "timestamp": T0},
        {"metric": "m", "value": True, "timestamp": T0},
        {"metric": "m", "value": "1", "timestamp": T0},
        {"metric": "m", "value": float("nan"), "timestamp": T0},
        {"metric": "m", "value": float("inf"), "timestamp": T0},
        {"metric": "m", "value": 1},
        {"metric": "m", "value": 1, "timestamp": datetime(2026, 1, 1)},
        {"metric": "m", "value": 1, "timestamp": "2026-01-01T00:00:00Z"},
        {"metric": "m", "value": 1, "timestamp": True},
        {"metric": "m", "value": 1, "timestamp": float("nan")},
        {"metric": "m", "value": 1, "timestamp": 10**20},
    ],
)
def test_malformed_records_are_skipped(record):
    records = [record, rec("ok", 1, 0)]
    fixed = rollup_fixed(records, start=T0, end=T0 + MINUTE)
    tumbling = rollup_tumbling(records, width=MINUTE)

    for report in (fixed, tumbling):
        assert report.skipped == 1
        assert report.accepted == 1
        assert [b.metric for b in report.buckets] == ["ok"]


def test_metric_names_are_stripped():
    report = rollup_fixed([rec(" m ", 1, 0), rec("m", 2, 1)], start=T0, end=T0 + MINUTE)
    assert [(b.metric, b.count) for b in report.buckets] == [("m", 2)]


# --- rollup_tumbling --------------------------------------------------------


def test_tumbling_fills_missing_buckets():
    records = [rec("m", 1, 0), rec("m", 3, 10), rec("m", 5, 185)]
    report = rollup_tumbling(records, width=MINUTE)

    assert [b.start for b in report.buckets] == [T0 + MINUTE * i for i in range(4)]
    assert [b.count for b in report.buckets] == [2, 0, 0, 1]
    assert report.buckets[0].mean == 2.0
    gap = report.buckets[1]
    assert gap == WindowBucket("m", T0 + MINUTE, T0 + 2 * MINUTE, 0, 0.0, None, None, None, None, None)
    assert report.accepted == 3


def test_tumbling_aligns_to_epoch():
    records = [{"metric": "m", "value": 1, "timestamp": 125.5}]
    report = rollup_tumbling(records, width=MINUTE)

    bucket = report.buckets[0]
    assert bucket.start == datetime(1970, 1, 1, 0, 2, tzinfo=UTC)
    assert bucket.end == datetime(1970, 1, 1, 0, 3, tzinfo=UTC)


def test_tumbling_boundary_value_starts_new_bucket():
    report = rollup_tumbling([rec("m", 1, 59), rec("m", 2, 60)], width=MINUTE)
    assert [(b.start, b.count) for b in report.buckets] == [(T0, 1), (T0 + MINUTE, 1)]


def test_tumbling_shares_range_across_metrics_and_orders_output():
    records = [rec("b", 1, 120), rec("a", 2, 0)]
    report = rollup_tumbling(records, width=MINUTE)

    assert [(b.metric, b.start, b.count) for b in report.buckets] == [
        ("a", T0, 1),
        ("a", T0 + MINUTE, 0),
        ("a", T0 + 2 * MINUTE, 0),
        ("b", T0, 0),
        ("b", T0 + MINUTE, 0),
        ("b", T0 + 2 * MINUTE, 1),
    ]


def test_tumbling_is_independent_of_input_order():
    records = [rec("m", v, v * 7) for v in range(20)] + [rec("n", 4, 33)]
    forward = rollup_tumbling(records, width=MINUTE)
    backward = rollup_tumbling(list(reversed(records)), width=MINUTE)
    assert forward == backward


def test_tumbling_percentiles_per_bucket():
    records = [rec("m", float(v), v) for v in range(1, 21)]
    bucket = rollup_tumbling(records, width=MINUTE).buckets[0]
    assert bucket.p50 == pytest.approx(10.5)
    assert bucket.p95 == pytest.approx(19.05)


def test_tumbling_explicit_range_fills_and_counts_out_of_range():
    records = [rec("m", 1, -1), rec("m", 2, 61), rec("m", 3, 180)]
    report = rollup_tumbling(records, width=MINUTE, start=T0, end=T0 + 3 * MINUTE)

    assert [(b.start, b.count) for b in report.buckets] == [
        (T0, 0),
        (T0 + MINUTE, 1),
        (T0 + 2 * MINUTE, 0),
    ]
    assert report.accepted == 1
    assert report.out_of_range == 2


def test_tumbling_explicit_range_without_in_range_records():
    report = rollup_tumbling([rec("m", 1, 600)], width=MINUTE, start=T0, end=T0 + MINUTE)
    assert report == RollupReport((), 0, 0, 1)


def test_tumbling_empty_input():
    assert rollup_tumbling([], width=MINUTE) == RollupReport((), 0, 0, 0)
    assert rollup_tumbling(["bad"], width=MINUTE) == RollupReport((), 0, 1, 0)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"width": 60}, TypeError),
        ({"width": timedelta(0)}, ValueError),
        ({"width": -MINUTE}, ValueError),
        ({"width": MINUTE, "start": T0}, ValueError),
        ({"width": MINUTE, "end": T0}, ValueError),
        ({"width": MINUTE, "start": T0, "end": T0}, ValueError),
        ({"width": MINUTE, "start": T0 + timedelta(seconds=1), "end": T0 + MINUTE}, ValueError),
        ({"width": MINUTE, "start": T0, "end": T0 + timedelta(seconds=90)}, ValueError),
        ({"width": MINUTE, "start": datetime(2026, 1, 1), "end": T0 + MINUTE}, TypeError),
        (
            {"width": timedelta(seconds=1), "start": T0, "end": T0 + timedelta(seconds=MAX_BUCKETS + 1)},
            ValueError,
        ),
    ],
)
def test_tumbling_rejects_invalid_parameters(kwargs, error):
    with pytest.raises(error):
        rollup_tumbling([], **kwargs)


def test_tumbling_rejects_data_range_over_bucket_limit():
    records = [rec("m", 1, 0), rec("m", 1, MAX_BUCKETS)]
    with pytest.raises(ValueError):
        rollup_tumbling(records, width=timedelta(seconds=1))
