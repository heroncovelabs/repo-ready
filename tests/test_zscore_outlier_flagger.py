import math

import pytest

from repo_ready.zscore_outlier_flagger import (
    DEFAULT_THRESHOLD,
    ZScoreReport,
    analyze_series,
    flag_outliers,
    population_mean,
    population_stdev,
    zscores,
)

TEXTBOOK = [2, 4, 4, 4, 5, 5, 7, 9]  # population mean 5, stdev 2


def test_population_mean_and_stdev_textbook_series() -> None:
    assert population_mean(TEXTBOOK) == 5.0
    assert population_stdev(TEXTBOOK) == 2.0


def test_mean_and_stdev_accept_tuples_and_mixed_int_float() -> None:
    assert population_mean((1, 2.5, 3.5)) == pytest.approx(7 / 3)
    assert population_stdev((1.0, 3)) == 1.0


def test_negative_values() -> None:
    assert population_mean([-3, -1]) == -2.0
    assert population_stdev([-3, -1]) == 1.0


def test_mean_uses_exact_summation() -> None:
    assert population_mean([1e16, 1.0, -1e16, 1.0]) == 0.5


def test_zscores_textbook_series() -> None:
    assert zscores(TEXTBOOK) == [-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0]


def test_flag_outliers_default_threshold() -> None:
    series = [0] * 15 + [16]
    assert flag_outliers(series) == [False] * 15 + [True]


def test_flag_outliers_is_strictly_greater_than_threshold() -> None:
    # |z| of 2 is exactly 1.5, so only 9 (z = 2.0) is flagged.
    assert flag_outliers(TEXTBOOK, threshold=1.5) == [False] * 7 + [True]
    # Ten values with mean 19 and stdev 27: z of 100 is exactly 3.0.
    assert flag_outliers([10] * 9 + [100]) == [False] * 10


def test_flag_outliers_negative_side_and_int_threshold() -> None:
    assert flag_outliers([-16] + [0] * 15, threshold=3) == [True] + [False] * 15


def test_analyze_series_report() -> None:
    report = analyze_series(TEXTBOOK, threshold=1.2)
    assert isinstance(report, ZScoreReport)
    assert report.count == 8
    assert report.mean == 5.0
    assert report.stdev == 2.0
    assert report.threshold == 1.2
    assert report.zscores == (-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0)
    assert report.flags == (True, False, False, False, False, False, False, True)
    assert report.outlier_indices == (0, 7)
    assert report.zero_variance is False


def test_analyze_series_default_threshold() -> None:
    report = analyze_series(TEXTBOOK)
    assert report.threshold == DEFAULT_THRESHOLD == 3.0
    assert report.outlier_indices == ()


def test_report_to_dict() -> None:
    assert analyze_series([1, 3], threshold=0.5).to_dict() == {
        "count": 2,
        "mean": 2.0,
        "stdev": 1.0,
        "threshold": 0.5,
        "zero_variance": False,
        "zscores": [-1.0, 1.0],
        "flags": [True, True],
        "outlier_indices": [0, 1],
    }


@pytest.mark.parametrize("series", [[7], [4, 4, 4], [0.1] * 10, [-2.5, -2.5]])
def test_zero_variance_series(series: list[float]) -> None:
    report = analyze_series(series, threshold=0.001)
    assert report.mean == series[0]
    assert report.stdev == 0.0
    assert report.zero_variance is True
    assert report.zscores == (0.0,) * len(series)
    assert report.flags == (False,) * len(series)
    assert report.outlier_indices == ()
    assert population_stdev(series) == 0.0
    assert zscores(series) == [0.0] * len(series)
    assert flag_outliers(series) == [False] * len(series)


def test_two_distinct_values_never_exceed_unit_zscore() -> None:
    assert zscores([0, 10]) == [-1.0, 1.0]
    assert flag_outliers([0, 10], threshold=1) == [False, False]


def test_results_are_deterministic_and_input_is_not_mutated() -> None:
    series = [3.2, -1.0, 8.5, 0.0, 2.25]
    snapshot = list(series)
    first = analyze_series(series, threshold=1.0)
    second = analyze_series(series, threshold=1.0)
    assert first == second
    assert series == snapshot
    assert sum(first.zscores) == pytest.approx(0.0, abs=1e-12)
    assert math.fsum(z * z for z in first.zscores) / len(series) == pytest.approx(1.0)


@pytest.mark.parametrize("func", [population_mean, population_stdev, zscores, flag_outliers, analyze_series])
def test_empty_series_rejected(func) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        func([])


@pytest.mark.parametrize("values", ["123", b"123", {1, 2}, iter([1, 2]), None, 5])
def test_non_sequence_rejected(values) -> None:
    with pytest.raises(TypeError, match="sequence of numbers"):
        analyze_series(values)


@pytest.mark.parametrize("bad", [True, "1", None, [1], complex(1, 0)])
def test_non_numeric_element_rejected(bad) -> None:
    with pytest.raises(TypeError, match=r"values\[1\] must be an int or float"):
        population_mean([1, bad, 3])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_element_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match=r"values\[2\] must be finite"):
        zscores([1, 2, bad])


@pytest.mark.parametrize("threshold", [True, "3", None])
def test_threshold_type_rejected(threshold) -> None:
    with pytest.raises(TypeError, match="threshold must be an int or float"):
        flag_outliers([1, 2, 3], threshold=threshold)


@pytest.mark.parametrize("threshold", [0, -1.0, math.nan, math.inf])
def test_threshold_value_rejected(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold must be finite and positive"):
        analyze_series([1, 2, 3], threshold=threshold)
