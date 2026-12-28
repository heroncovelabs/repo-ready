"""Deterministic unit tests for repo_ready.d28c_window_rollup_065."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28c_window_rollup_065 import (
    MAX_WINDOWS,
    Sample,
    WindowSummary,
    percentile,
    window_rollup,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


# --- Sample validation -----------------------------------------------------


def test_sample_normalises_aware_timestamp_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    local = datetime(2026, 1, 1, 2, 0, 0, tzinfo=plus_two)
    sample = Sample(local, 3)
    assert sample.timestamp == T0
    assert sample.timestamp.utcoffset() == timedelta(0)
    assert sample.value == 3.0 and isinstance(sample.value, float)


def test_sample_is_frozen() -> None:
    sample = Sample(T0, 1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.value = 2.0  # type: ignore[misc]


def test_sample_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        Sample(datetime(2026, 1, 1), 1.0)


@pytest.mark.parametrize("bad", ["2026-01-01", 0, None, 1.5])
def test_sample_rejects_non_datetime_timestamp(bad: object) -> None:
    with pytest.raises(TypeError, match="timestamp must be a datetime"):
        Sample(bad, 1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, False, "1", None, [1.0]])
def test_sample_rejects_non_numeric_value(bad: object) -> None:
    with pytest.raises(TypeError, match="value must be a real number"):
        Sample(T0, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_sample_rejects_non_finite_value(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        Sample(T0, bad)


def test_sample_rejects_integer_too_large_for_float() -> None:
    with pytest.raises(ValueError, match="out of range"):
        Sample(T0, 10**400)


# --- percentile ------------------------------------------------------------


def test_percentile_nearest_rank_values() -> None:
    values = [4, 1, 3, 2]
    assert percentile(values, 50) == 2
    assert percentile(values, 95) == 4
    assert percentile(values, 100) == 4
    assert percentile(values, 0.0001) == 1


def test_percentile_single_value() -> None:
    assert percentile([7.5], 50) == 7.5
    assert percentile([7.5], 95) == 7.5


def test_percentile_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        percentile([], 50)


@pytest.mark.parametrize("bad", [0, -1, 100.5, float("nan")])
def test_percentile_rejects_out_of_range_pct(bad: float) -> None:
    with pytest.raises(ValueError, match="pct"):
        percentile([1.0], bad)


@pytest.mark.parametrize("bad", [True, "50", None])
def test_percentile_rejects_non_numeric_pct(bad: object) -> None:
    with pytest.raises(TypeError, match="pct"):
        percentile([1.0], bad)  # type: ignore[arg-type]


def test_percentile_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        percentile([1.0, float("nan")], 50)


# --- window_rollup happy paths ---------------------------------------------


def test_empty_input_returns_empty_list() -> None:
    assert window_rollup([], 60) == []
    assert window_rollup([], 60, mode="tumbling") == []
    assert window_rollup([], 60, origin=T0, fill_gaps=False) == []


def test_single_sample_single_window() -> None:
    result = window_rollup([Sample(at(10), 5.0)], 60, origin=T0)
    assert result == [
        WindowSummary(
            window_start=at(0),
            window_end=at(60),
            count=1,
            total=5.0,
            minimum=5.0,
            maximum=5.0,
            p50=5.0,
            p95=5.0,
        )
    ]


def test_fixed_mode_aligns_to_epoch() -> None:
    result = window_rollup([Sample(datetime(2026, 1, 1, 0, 1, 30, tzinfo=UTC), 1.0)], 60)
    assert result[0].window_start == datetime(2026, 1, 1, 0, 1, tzinfo=UTC)
    assert result[0].window_end == datetime(2026, 1, 1, 0, 2, tzinfo=UTC)


def test_fixed_mode_default_origin_is_epoch_multiple() -> None:
    sample = Sample(datetime(1970, 1, 1, 0, 0, 59, tzinfo=UTC), 1.0)
    result = window_rollup([sample], 60)
    assert result[0].window_start == datetime(1970, 1, 1, tzinfo=UTC)


def test_tumbling_mode_anchors_to_earliest_sample() -> None:
    samples = [Sample(at(30), 1.0), Sample(at(100), 2.0)]
    result = window_rollup(samples, 60, mode="tumbling")
    assert [w.window_start for w in result] == [at(30), at(90)]
    assert [w.count for w in result] == [1, 1]


def test_tumbling_mode_with_explicit_origin() -> None:
    samples = [Sample(at(30), 1.0)]
    result = window_rollup(samples, 60, mode="tumbling", origin=at(10))
    assert result[0].window_start == at(10)
    assert result[0].window_end == at(70)


def test_boundary_start_inclusive_end_exclusive() -> None:
    samples = [Sample(at(0), 1.0), Sample(at(59.999999), 2.0), Sample(at(60), 3.0)]
    result = window_rollup(samples, 60, origin=T0)
    assert [w.count for w in result] == [2, 1]
    assert result[0].window_start == at(0)
    assert result[1].window_start == at(60)


def test_summary_statistics() -> None:
    samples = [Sample(at(i), float(v)) for i, v in enumerate([10, 20, 30, 40])]
    (window,) = window_rollup(samples, 60, origin=T0)
    assert window.count == 4
    assert window.total == 100.0
    assert window.minimum == 10.0
    assert window.maximum == 40.0
    assert window.p50 == 20.0
    assert window.p95 == 40.0


def test_output_is_sorted_and_independent_of_input_order() -> None:
    ordered = [Sample(at(i * 30), float(i)) for i in range(6)]
    shuffled = [ordered[3], ordered[0], ordered[5], ordered[1], ordered[4], ordered[2]]
    expected = window_rollup(ordered, 60, origin=T0)
    actual = window_rollup(shuffled, 60, origin=T0)
    assert actual == expected
    starts = [w.window_start for w in actual]
    assert starts == sorted(starts)


def test_percentiles_are_order_independent_within_window() -> None:
    forward = [Sample(at(i), float(i)) for i in range(20)]
    backward = list(reversed(forward))
    assert window_rollup(forward, 60, origin=T0) == window_rollup(backward, 60, origin=T0)


def test_non_utc_timestamps_bucket_by_utc_time() -> None:
    minus_five = timezone(timedelta(hours=-5))
    sample = Sample(datetime(2025, 12, 31, 19, 0, 30, tzinfo=minus_five), 1.0)
    result = window_rollup([sample], 60)
    assert result[0].window_start == datetime(2026, 1, 1, 0, 0, tzinfo=UTC)


def test_negative_offset_before_origin_is_bucketed_correctly() -> None:
    samples = [Sample(at(-1), 1.0), Sample(at(0), 2.0)]
    result = window_rollup(samples, 60, origin=T0)
    assert [w.window_start for w in result] == [at(-60), at(0)]
    assert [w.count for w in result] == [1, 1]


def test_gap_filling_emits_empty_windows() -> None:
    samples = [Sample(at(10), 1.0), Sample(at(200), 2.0)]
    result = window_rollup(samples, 60, origin=T0)
    assert [w.window_start for w in result] == [at(0), at(60), at(120), at(180)]
    assert [w.count for w in result] == [1, 0, 0, 1]
    empty = result[1]
    assert empty.total == 0.0
    assert empty.minimum is None
    assert empty.maximum is None
    assert empty.p50 is None
    assert empty.p95 is None


def test_no_gap_filling_skips_empty_windows() -> None:
    samples = [Sample(at(10), 1.0), Sample(at(200), 2.0)]
    result = window_rollup(samples, 60, origin=T0, fill_gaps=False)
    assert [w.window_start for w in result] == [at(0), at(180)]
    assert all(w.count == 1 for w in result)


def test_gap_filling_default_is_enabled() -> None:
    samples = [Sample(at(0), 1.0), Sample(at(120), 1.0)]
    assert len(window_rollup(samples, 60, origin=T0)) == 3


def test_window_end_is_exclusive_for_gap_neighbour() -> None:
    samples = [Sample(at(0), 1.0), Sample(at(120), 1.0)]
    result = window_rollup(samples, 60, origin=T0)
    assert result[0].window_end == result[1].window_start


def test_large_window_contains_everything() -> None:
    samples = [Sample(at(i * 10), float(i)) for i in range(10)]
    (window,) = window_rollup(samples, 86_400, origin=T0)
    assert window.count == 10
    assert window.total == 45.0


def test_one_second_windows() -> None:
    samples = [Sample(at(0), 1.0), Sample(at(1), 2.0)]
    result = window_rollup(samples, 1, origin=T0)
    assert [w.count for w in result] == [1, 1]


def test_summary_is_frozen_dataclass() -> None:
    (window,) = window_rollup([Sample(at(0), 1.0)], 60, origin=T0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        window.count = 5  # type: ignore[misc]


# --- window_rollup validation ----------------------------------------------


@pytest.mark.parametrize("bad", [0, -60])
def test_non_positive_window_raises(bad: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        window_rollup([], bad)


@pytest.mark.parametrize("bad", [1.0, "60", None, True])
def test_non_int_window_raises(bad: object) -> None:
    with pytest.raises(TypeError, match="window_seconds"):
        window_rollup([], bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["hourly", "", "FIXED", None])
def test_unknown_mode_raises(bad: object) -> None:
    with pytest.raises(ValueError, match="mode"):
        window_rollup([], 60, mode=bad)  # type: ignore[arg-type]


def test_fill_gaps_must_be_bool() -> None:
    with pytest.raises(TypeError, match="fill_gaps"):
        window_rollup([], 60, fill_gaps=1)  # type: ignore[arg-type]


def test_non_sample_record_raises() -> None:
    with pytest.raises(TypeError, match="Sample"):
        window_rollup([(T0, 1.0)], 60)  # type: ignore[list-item]


def test_none_record_raises() -> None:
    with pytest.raises(TypeError, match="Sample"):
        window_rollup([Sample(T0, 1.0), None], 60)  # type: ignore[list-item]


def test_naive_origin_raises() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        window_rollup([Sample(T0, 1.0)], 60, origin=datetime(2026, 1, 1))


def test_non_datetime_origin_raises() -> None:
    with pytest.raises(TypeError, match="origin"):
        window_rollup([Sample(T0, 1.0)], 60, origin="2026-01-01")  # type: ignore[arg-type]


def test_non_iterable_samples_raises() -> None:
    with pytest.raises(TypeError):
        window_rollup(42, 60)  # type: ignore[arg-type]


def test_gap_fill_limit_is_enforced() -> None:
    samples = [Sample(at(0), 1.0), Sample(at(MAX_WINDOWS * 60 + 60), 1.0)]
    with pytest.raises(ValueError, match="limit"):
        window_rollup(samples, 60, origin=T0)


def test_gap_fill_limit_not_applied_without_gap_filling() -> None:
    samples = [Sample(at(0), 1.0), Sample(at(MAX_WINDOWS * 60 + 60), 1.0)]
    result = window_rollup(samples, 60, origin=T0, fill_gaps=False)
    assert len(result) == 2


def test_exactly_at_gap_fill_limit_is_allowed() -> None:
    samples = [Sample(at(0), 1.0), Sample(at((MAX_WINDOWS - 1) * 60), 1.0)]
    result = window_rollup(samples, 60, origin=T0)
    assert len(result) == MAX_WINDOWS
