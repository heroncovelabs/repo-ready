"""Tests for exact cumulative histogram aggregation."""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready.histogram_bucket_aggregator_n23p1 import (
    Bucket,
    Histogram,
    aggregate_histogram,
)


def _counts(histogram: Histogram) -> list[int]:
    return [bucket.count for bucket in histogram.buckets]


def test_cumulative_buckets_and_summary() -> None:
    result = aggregate_histogram([7, 1, 3, 12, 5], [2, 5, 10])

    assert result == Histogram(
        buckets=(Bucket(2, 1), Bucket(5, 3), Bucket(10, 4)),
        count=5,
        total=Fraction(28),
        minimum=1,
        maximum=12,
    )


def test_value_equal_to_bound_is_included() -> None:
    assert _counts(aggregate_histogram([1, 2, 3], [1, 2, 3])) == [1, 2, 3]


def test_empty_observations() -> None:
    result = aggregate_histogram([], [1, 2])

    assert result == Histogram(
        buckets=(Bucket(1, 0), Bucket(2, 0)),
        count=0,
        total=Fraction(0),
        minimum=None,
        maximum=None,
    )


def test_negative_zero_and_overflow_values() -> None:
    result = aggregate_histogram([-5, 0, 100], [-1, 0])

    assert _counts(result) == [1, 2]
    assert (result.count, result.total) == (3, 95)
    assert (result.minimum, result.maximum) == (-5, 100)


def test_float_sum_has_no_rounding_error() -> None:
    result = aggregate_histogram([1e16, 1.0, -1e16], [0.0])

    assert result.total == 1
    assert _counts(result) == [1]


def test_float_contributes_exact_binary_value() -> None:
    result = aggregate_histogram([0.1, 0.1, 0.1], [1])

    assert result.total == 3 * Fraction(0.1)
    assert result.total != Fraction(3, 10)


def test_decimal_and_fraction_are_exact() -> None:
    result = aggregate_histogram(
        [Decimal("0.1"), Decimal("0.2"), Fraction(1, 3)], [Decimal("0.2"), 1]
    )

    assert result.total == Fraction(19, 30)
    assert _counts(result) == [2, 3]
    assert result.minimum == Decimal("0.1")
    assert result.maximum == Fraction(1, 3)


def test_huge_integers_stay_exact() -> None:
    big = 10**400
    result = aggregate_histogram([big, 1], [big])

    assert result.total == big + 1
    assert _counts(result) == [2]


def test_infinite_bounds_are_allowed() -> None:
    result = aggregate_histogram([1, 2], [-math.inf, 1, math.inf])

    assert _counts(result) == [0, 1, 2]


def test_first_of_equal_extremes_is_kept() -> None:
    result = aggregate_histogram([1.0, 1], [1])

    assert type(result.minimum) is float
    assert type(result.maximum) is float


def test_generator_input_and_order_independence() -> None:
    forward = aggregate_histogram((value for value in [1, 2, 3]), (2,))
    backward = aggregate_histogram([3, 2, 1], [2])

    assert forward == backward


@pytest.mark.parametrize("bounds", [None, 5, "12", b"12", {1, 2}])
def test_bounds_container_type_errors(bounds: object) -> None:
    with pytest.raises(TypeError, match="bounds must be a sequence"):
        aggregate_histogram([1], bounds)  # type: ignore[arg-type]


@pytest.mark.parametrize("observations", [None, 5, "12", b"12", {1: 2}])
def test_observations_container_type_errors(observations: object) -> None:
    with pytest.raises(TypeError, match="observations must be an iterable"):
        aggregate_histogram(observations, [1])  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, None, "1", 1j])
def test_non_numeric_elements(bad: object) -> None:
    with pytest.raises(TypeError, match=r"observations\[1\]"):
        aggregate_histogram([1, bad], [1])  # type: ignore[list-item]
    with pytest.raises(TypeError, match=r"bounds\[0\]"):
        aggregate_histogram([1], [bad])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "bad",
    [math.nan, math.inf, -math.inf, Decimal("NaN"), Decimal("sNaN"), Decimal("Inf")],
)
def test_non_finite_observations(bad: float | Decimal) -> None:
    with pytest.raises(ValueError, match=r"observations\[0\] must be finite"):
        aggregate_histogram([bad], [1])


@pytest.mark.parametrize("bad", [math.nan, Decimal("NaN"), Decimal("sNaN")])
def test_nan_bound(bad: float | Decimal) -> None:
    with pytest.raises(ValueError, match=r"bounds\[1\] must not be NaN"):
        aggregate_histogram([], [1, bad])


def test_empty_bounds() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        aggregate_histogram([1], [])


@pytest.mark.parametrize("bounds", [[2, 1], [1, 1], [1, 1.0], [1, 3, 2]])
def test_bounds_must_strictly_increase(bounds: list[float]) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        aggregate_histogram([], bounds)
