"""Tests for the cumulative histogram bucket aggregator."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from repo_ready.histogram_bucket_aggregator_a23p1 import (
    HistogramBucket,
    HistogramSummary,
    aggregate_histogram,
)


def _counts(summary: HistogramSummary) -> list[int]:
    return [bucket.cumulative_count for bucket in summary.buckets]


def test_cumulative_buckets_and_statistics() -> None:
    summary = aggregate_histogram([7, 1, 3, 12, 3], [2, 5, 10])

    assert summary == HistogramSummary(
        buckets=(
            HistogramBucket(2, 1),
            HistogramBucket(5, 3),
            HistogramBucket(10, 4),
            HistogramBucket(math.inf, 5),
        ),
        count=5,
        sum=Fraction(26),
        min=Fraction(1),
        max=Fraction(12),
    )


def test_bounds_are_inclusive() -> None:
    summary = aggregate_histogram([1, 2.0, 2.5], [1.0, 2])

    assert _counts(summary) == [1, 2, 3]


def test_empty_observations() -> None:
    summary = aggregate_histogram([], [1, 2])

    assert _counts(summary) == [0, 0, 0]
    assert summary.count == 0
    assert summary.sum == 0
    assert summary.min is None
    assert summary.max is None


def test_empty_bounds_leaves_overflow_bucket() -> None:
    summary = aggregate_histogram([4, -4], [])

    assert summary.buckets == (HistogramBucket(math.inf, 2),)
    assert summary.sum == 0


def test_negative_values_and_bounds() -> None:
    summary = aggregate_histogram([-10, -5, 0], (-5, 0))

    assert _counts(summary) == [2, 3, 3]
    assert summary.min == -10
    assert summary.max == 0


def test_sum_is_exact_where_float_addition_is_not() -> None:
    summary = aggregate_histogram([1e16, 1.0, -1e16], [0])

    assert summary.sum == 1


def test_sum_holds_exact_binary_value_of_floats() -> None:
    summary = aggregate_histogram([0.1, 0.2], [1])

    assert summary.sum == Fraction(0.1) + Fraction(0.2)
    assert summary.sum != Fraction(3, 10)


def test_huge_values_do_not_overflow() -> None:
    huge = 10**400
    summary = aggregate_histogram([huge, huge, 1e308, 1e308], [1e308])

    assert _counts(summary) == [2, 4]
    assert summary.sum == 2 * huge + 2 * Fraction(1e308)
    assert summary.max == huge


def test_output_is_independent_of_observation_order() -> None:
    values = [1, 1.0, 0.0, -0.0, 3.5]

    forward = aggregate_histogram(values, [0, 1])
    backward = aggregate_histogram(values[::-1], [0, 1])

    assert repr(forward) == repr(backward)


def test_accepts_one_shot_iterable() -> None:
    summary = aggregate_histogram((value for value in range(4)), [1])

    assert _counts(summary) == [2, 4]
    assert summary.sum == 6


def test_inputs_are_not_mutated() -> None:
    values = [3, 1, 2]
    bounds = [1, 2]

    aggregate_histogram(values, bounds)

    assert values == [3, 1, 2]
    assert bounds == [1, 2]


@pytest.mark.parametrize("bounds", [None, 5, "12", b"12", {1, 2}, {1: 2}])
def test_rejects_non_sequence_bounds(bounds: object) -> None:
    with pytest.raises(TypeError, match="bounds must be a sequence"):
        aggregate_histogram([1], bounds)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "observations", [None, 5, "12", b"12", bytearray(b"12"), {1: 2}]
)
def test_rejects_invalid_observations_container(observations: object) -> None:
    with pytest.raises(TypeError, match="observations must be an iterable"):
        aggregate_histogram(observations, [1])  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, None, "1", Fraction(1, 2), 1j])
def test_rejects_non_numeric_elements(bad: object) -> None:
    with pytest.raises(TypeError, match=r"observations\[1\]"):
        aggregate_histogram([1, bad], [1])  # type: ignore[list-item]
    with pytest.raises(TypeError, match=r"bounds\[1\]"):
        aggregate_histogram([1], [0, bad])  # type: ignore[list-item]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite_elements(bad: float) -> None:
    with pytest.raises(ValueError, match=r"observations\[0\] must be finite"):
        aggregate_histogram([bad], [1])
    with pytest.raises(ValueError, match=r"bounds\[0\] must be finite"):
        aggregate_histogram([1], [bad])


@pytest.mark.parametrize("bounds", [[2, 1], [1, 1], [1, 1.0], [0, 2, 1]])
def test_rejects_bounds_not_strictly_increasing(bounds: list[float]) -> None:
    with pytest.raises(ValueError, match="greater than the previous bound"):
        aggregate_histogram([], bounds)
