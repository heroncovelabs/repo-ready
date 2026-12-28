import json
import math

import pytest

from repo_ready.d28d_metric_hist_023 import (
    Histogram,
    HistogramError,
    build_histogram,
    from_dict,
    from_json,
    merge_histograms,
    percentile,
    to_dict,
    to_json,
)

BOUNDS = (10.0, 50.0, 100.0)


def test_build_buckets_samples_with_le_semantics():
    hist = build_histogram([0, 10, 10.5, 50, 100, 100.01, 500], BOUNDS)
    assert hist.bounds == BOUNDS
    assert hist.counts == (2, 2, 1, 2)
    assert hist.count == 7
    assert hist.minimum == 0.0
    assert hist.maximum == 500.0
    assert hist.total == pytest.approx(770.51)


def test_build_is_independent_of_sample_order():
    samples = [0.1, 0.2, 0.3, 75.0, 12.5, 999.0, 3.0]
    forward = build_histogram(samples, BOUNDS)
    backward = build_histogram(list(reversed(samples)), BOUNDS)
    assert forward == backward
    assert to_json(forward) == to_json(backward)


def test_build_accepts_generators_and_int_bounds():
    hist = build_histogram((value for value in [1, 2, 60]), [5, 20, 80])
    assert hist.bounds == (5.0, 20.0, 80.0)
    assert hist.counts == (2, 0, 1, 0)


def test_empty_histogram():
    hist = build_histogram([], BOUNDS)
    assert hist.counts == (0, 0, 0, 0)
    assert hist.count == 0
    assert hist.total == 0.0
    assert hist.minimum is None and hist.maximum is None
    assert percentile(hist, 50) is None


@pytest.mark.parametrize(
    "bounds",
    [[], "10", None, [10, 10], [50, 10], [-1, 10], [1, math.inf], [1, math.nan], [True]],
)
def test_invalid_bounds_raise(bounds):
    with pytest.raises(HistogramError):
        build_histogram([1.0], bounds)


@pytest.mark.parametrize(
    "sample", [-0.5, math.nan, math.inf, "5", None, True, [1]]
)
def test_invalid_samples_raise(sample):
    with pytest.raises(HistogramError):
        build_histogram([1.0, sample], BOUNDS)


@pytest.mark.parametrize("samples", ["123", None, 5, {"a": 1}])
def test_non_iterable_samples_raise(samples):
    with pytest.raises(HistogramError):
        build_histogram(samples, BOUNDS)


def test_percentile_interpolates_within_bucket():
    hist = build_histogram([3.0, 12.0, 80.0], BOUNDS)
    # rank 1.5 falls halfway through the (10, 50] bucket.
    assert percentile(hist, 50) == pytest.approx(30.0)


def test_percentile_extremes_return_min_and_max():
    hist = build_histogram([3.0, 12.0, 80.0], BOUNDS)
    assert percentile(hist, 0) == 3.0
    assert percentile(hist, 100) == 80.0


def test_percentile_is_clamped_to_observed_range():
    hist = build_histogram([7.0, 8.0], BOUNDS)
    # Raw interpolation over (0, 10] would give 0.1 and 9.9.
    assert percentile(hist, 1) == 7.0
    assert percentile(hist, 99) == 8.0


def test_percentile_in_overflow_bucket_uses_maximum_as_upper_edge():
    hist = build_histogram([200.0, 300.0], BOUNDS)
    # Interpolates between the last bound (100) and the max (300), then clamps.
    assert percentile(hist, 50) == 200.0
    assert percentile(hist, 75) == pytest.approx(250.0)


def test_percentile_is_monotonic():
    hist = build_histogram([1, 5, 9, 15, 25, 45, 60, 90, 150], BOUNDS)
    values = [percentile(hist, q) for q in range(0, 101, 5)]
    assert values == sorted(values)


@pytest.mark.parametrize("q", [-1, 100.5, math.nan, math.inf, "50", None, True])
def test_percentile_rejects_invalid_q(q):
    hist = build_histogram([1.0], BOUNDS)
    with pytest.raises(HistogramError):
        percentile(hist, q)


def test_merge_combines_counts_sum_min_max():
    left = build_histogram([1.0, 20.0], BOUNDS)
    right = build_histogram([60.0, 400.0, 0.5], BOUNDS)
    merged = merge_histograms(left, right)
    assert merged.counts == (2, 1, 1, 1)
    assert merged.total == pytest.approx(481.5)
    assert merged.minimum == 0.5
    assert merged.maximum == 400.0
    assert merged == build_histogram([1.0, 20.0, 60.0, 400.0, 0.5], BOUNDS)


def test_merge_is_order_independent_and_handles_empty():
    empty = build_histogram([], BOUNDS)
    filled = build_histogram([5.0, 75.0], BOUNDS)
    assert merge_histograms(empty, filled) == merge_histograms(filled, empty)
    assert merge_histograms(empty, filled) == filled
    assert merge_histograms(empty, empty) == empty
    assert merge_histograms(filled) == filled


def test_merge_rejects_mismatched_bounds_and_bad_input():
    with pytest.raises(HistogramError):
        merge_histograms()
    with pytest.raises(HistogramError):
        merge_histograms(build_histogram([], BOUNDS), build_histogram([], (10.0, 50.0)))
    with pytest.raises(HistogramError):
        merge_histograms(build_histogram([], BOUNDS), {"counts": [0, 0, 0, 0]})


def test_to_dict_and_json_export():
    hist = build_histogram([3.0, 12.0, 120.0], BOUNDS)
    assert to_dict(hist) == {
        "buckets": [
            {"le": 10.0, "count": 1},
            {"le": 50.0, "count": 1},
            {"le": 100.0, "count": 0},
            {"le": "+Inf", "count": 1},
        ],
        "count": 3,
        "max": 120.0,
        "min": 3.0,
        "sum": 135.0,
    }
    text = to_json(hist)
    assert text == (
        '{"buckets":[{"count":1,"le":10.0},{"count":1,"le":50.0},'
        '{"count":0,"le":100.0},{"count":1,"le":"+Inf"}],'
        '"count":3,"max":120.0,"min":3.0,"sum":135.0}'
    )
    assert json.loads(text) == to_dict(hist)


def test_empty_json_export_uses_null_min_max():
    data = json.loads(to_json(build_histogram([], BOUNDS)))
    assert data["min"] is None and data["max"] is None
    assert data["count"] == 0


@pytest.mark.parametrize("samples", [[], [3.0, 12.0, 120.0], [0.0, 100.0]])
def test_json_round_trip(samples):
    hist = build_histogram(samples, BOUNDS)
    assert from_json(to_json(hist)) == hist
    assert from_dict(to_dict(hist)) == hist


def _valid_record():
    return to_dict(build_histogram([3.0, 12.0], BOUNDS))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("buckets"),
        lambda r: r.update(buckets="oops"),
        lambda r: r.update(buckets=[{"le": "+Inf", "count": 2}]),
        lambda r: r["buckets"][-1].update(le=1000.0),
        lambda r: r["buckets"][0].pop("count"),
        lambda r: r["buckets"][0].update(extra=1),
        lambda r: r["buckets"].__setitem__(1, "bucket"),
        lambda r: r["buckets"][0].update(count=-1),
        lambda r: r["buckets"][0].update(count=1.5),
        lambda r: r["buckets"][1].update(le=5.0),
        lambda r: r.update(count=99),
        lambda r: r.update(sum=-1.0),
        lambda r: r.update(sum=None),
        lambda r: r.update(min=None),
        lambda r: r.update(min=50.0),
    ],
)
def test_from_dict_rejects_malformed_records(mutate):
    record = _valid_record()
    mutate(record)
    with pytest.raises(HistogramError):
        from_dict(record)


def test_from_dict_rejects_empty_with_min_max():
    record = to_dict(build_histogram([], BOUNDS))
    record["min"] = 1.0
    record["max"] = 1.0
    with pytest.raises(HistogramError):
        from_dict(record)


@pytest.mark.parametrize("text", ["{not json", b"{}", "[]", "null"])
def test_from_json_rejects_malformed_input(text):
    with pytest.raises(HistogramError):
        from_json(text)


def test_histogram_constructor_validates_counts_length():
    with pytest.raises(HistogramError):
        Histogram(bounds=BOUNDS, counts=(1, 0, 0), total=1.0, minimum=1.0, maximum=1.0)


def test_histogram_is_immutable():
    hist = build_histogram([1.0], BOUNDS)
    with pytest.raises(AttributeError):
        hist.counts = (0, 0, 0, 0)  # type: ignore[misc]
