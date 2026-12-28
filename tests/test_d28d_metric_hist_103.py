import json
import math

import pytest

from repo_ready.d28d_metric_hist_103 import (
    HistogramError,
    LatencyHistogram,
    build_histogram,
    histogram_from_dict,
    histogram_from_json,
    histogram_to_dict,
    histogram_to_json,
    merge_histograms,
    percentile,
)

BOUNDS = (10, 20, 50)
SAMPLES = [5, 15, 15, 25, 40, 100]


@pytest.fixture
def hist() -> LatencyHistogram:
    return build_histogram(BOUNDS, SAMPLES)


# --- building ---------------------------------------------------------------


def test_build_counts_buckets_and_stats(hist):
    assert hist.bounds == (10.0, 20.0, 50.0)
    assert hist.counts == (1, 2, 2, 1)
    assert hist.count == 6
    assert hist.total == 200.0
    assert hist.minimum == 5.0
    assert hist.maximum == 100.0


def test_boundary_values_are_inclusive_upper_bounds():
    h = build_histogram(BOUNDS, [0, 10, 10.000001, 20, 50, 50.5])
    assert h.counts == (2, 2, 1, 1)


def test_empty_samples_give_empty_histogram():
    h = build_histogram(BOUNDS)
    assert h.counts == (0, 0, 0, 0)
    assert h.count == 0
    assert h.total == 0.0
    assert h.minimum is None and h.maximum is None


def test_build_accepts_generator_and_is_order_independent():
    a = build_histogram(BOUNDS, (s for s in SAMPLES))
    b = build_histogram(BOUNDS, list(reversed(SAMPLES)))
    assert a == b


@pytest.mark.parametrize(
    "bounds",
    [
        [],
        (),
        "10,20",
        None,
        [10, 10],
        [20, 10],
        [-1, 5],
        [1, math.inf],
        [math.nan],
        [True, 5],
        ["10"],
    ],
)
def test_invalid_bounds_rejected(bounds):
    with pytest.raises(HistogramError):
        build_histogram(bounds, [])


@pytest.mark.parametrize("sample", [-0.5, math.nan, math.inf, "3", None, False])
def test_invalid_samples_rejected(sample):
    with pytest.raises(HistogramError, match=r"samples\[1\]"):
        build_histogram(BOUNDS, [1, sample])


def test_histogram_error_is_value_error():
    assert issubclass(HistogramError, ValueError)


def test_direct_construction_validates_consistency():
    with pytest.raises(HistogramError):
        LatencyHistogram(bounds=(10.0,), counts=(1,))
    with pytest.raises(HistogramError):
        LatencyHistogram(bounds=(10.0,), counts=(1, -1), total=1.0, minimum=1.0, maximum=1.0)
    with pytest.raises(HistogramError):
        LatencyHistogram(bounds=(10.0,), counts=(1, 0))
    with pytest.raises(HistogramError):
        LatencyHistogram(bounds=(10.0,), counts=(0, 0), total=1.0)
    with pytest.raises(HistogramError):
        LatencyHistogram(bounds=(10.0,), counts=(1, 0), total=5.0, minimum=8.0, maximum=3.0)
    with pytest.raises(HistogramError):
        LatencyHistogram(bounds=(10.0,), counts=(1, 0), total=50.0, minimum=50.0, maximum=50.0)


def test_histogram_is_frozen(hist):
    with pytest.raises(AttributeError):
        hist.total = 1.0  # type: ignore[misc]


# --- percentiles ------------------------------------------------------------


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        (0, 5.0),
        (10, 8.0),
        (25, 12.5),
        (50, 20.0),
        (75, 42.5),
        (90, 70.0),
        (100, 100.0),
    ],
)
def test_percentile_interpolation(hist, q, expected):
    assert percentile(hist, q) == pytest.approx(expected)


def test_percentile_is_monotonic(hist):
    values = [percentile(hist, q) for q in range(101)]
    assert values == sorted(values)
    assert all(hist.minimum <= v <= hist.maximum for v in values)


def test_percentile_single_sample_is_exact():
    h = build_histogram(BOUNDS, [17])
    assert {percentile(h, q) for q in (0, 1, 50, 99.9, 100)} == {17.0}


def test_percentile_skips_leading_empty_buckets():
    h = build_histogram(BOUNDS, [30, 40])
    assert percentile(h, 50) == pytest.approx(35.0)


def test_percentile_of_empty_histogram_raises():
    with pytest.raises(HistogramError, match="empty"):
        percentile(build_histogram(BOUNDS), 50)


@pytest.mark.parametrize("q", [-1, 100.5, math.nan, math.inf, "50", None, True])
def test_percentile_invalid_q(hist, q):
    with pytest.raises(HistogramError):
        percentile(hist, q)


# --- merge ------------------------------------------------------------------


def test_merge_matches_building_from_combined_samples():
    left = build_histogram(BOUNDS, SAMPLES[:3])
    right = build_histogram(BOUNDS, SAMPLES[3:])
    assert merge_histograms(left, right) == build_histogram(BOUNDS, SAMPLES)


def test_merge_is_commutative(hist):
    other = build_histogram(BOUNDS, [1, 60])
    assert merge_histograms(hist, other) == merge_histograms(other, hist)


def test_merge_with_empty_is_identity(hist):
    empty = build_histogram(BOUNDS)
    assert merge_histograms(hist, empty) == hist
    assert merge_histograms(empty, hist) == hist
    assert merge_histograms(empty, empty) == empty


def test_merge_rejects_mismatched_bounds(hist):
    with pytest.raises(HistogramError, match="different bounds"):
        merge_histograms(hist, build_histogram((10, 20), [1]))


# --- JSON export / import ---------------------------------------------------


def test_to_json_is_canonical(hist):
    text = histogram_to_json(hist)
    assert text == (
        '{"bounds":[10.0,20.0,50.0],"count":6,"counts":[1,2,2,1],'
        '"max":100.0,"min":5.0,"sum":200.0,"variant":"d28d-103"}'
    )
    assert histogram_to_json(build_histogram(BOUNDS, reversed(SAMPLES))) == text


def test_empty_histogram_json():
    data = json.loads(histogram_to_json(build_histogram(BOUNDS)))
    assert data["count"] == 0
    assert data["min"] is None and data["max"] is None


def test_json_round_trip(hist):
    assert histogram_from_json(histogram_to_json(hist)) == hist
    empty = build_histogram(BOUNDS)
    assert histogram_from_json(histogram_to_json(empty)) == empty


def test_to_dict_is_a_fresh_copy(hist):
    data = histogram_to_dict(hist)
    data["counts"].append(99)
    assert hist.counts == (1, 2, 2, 1)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("counts"),
        lambda d: d.update(extra=1),
        lambda d: d.update(variant="other"),
        lambda d: d.update(count=7),
        lambda d: d.update(count=True),
        lambda d: d.update(count=6.0),
        lambda d: d.update(counts=[1, 2, 2]),
        lambda d: d.update(counts=[1, 2, 2, -1]),
        lambda d: d.update(counts=[1, 2, 2, 1.0]),
        lambda d: d.update(counts="1221"),
        lambda d: d.update(bounds=[10, 50, 20]),
        lambda d: d.update(min=None),
        lambda d: d.update(sum=-1),
        lambda d: d.update(max="100"),
    ],
)
def test_malformed_records_rejected(hist, mutate):
    data = histogram_to_dict(hist)
    mutate(data)
    with pytest.raises(HistogramError):
        histogram_from_dict(data)


@pytest.mark.parametrize("text", ["", "{not json", "[]", "null", b"{}"])
def test_malformed_json_rejected(text):
    with pytest.raises(HistogramError):
        histogram_from_json(text)
