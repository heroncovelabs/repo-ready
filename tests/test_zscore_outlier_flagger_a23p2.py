import pytest

from repo_ready.zscore_outlier_flagger_a23p2 import (
    OutlierFlag,
    SeriesSummary,
    flag_outliers,
    mean,
    population_stdev,
    summarize,
    z_scores,
)

# Classic textbook series: mean 5, population stdev exactly 2.
CLASSIC = [2, 4, 4, 4, 5, 5, 7, 9]

# Nine 10s and one 100: mean 19, population stdev exactly 27.
# z(100) = 81 / 27 = 3.0 exactly, which sits on the strict threshold.
SPIKE = [10] * 9 + [100]


def test_mean_of_classic_series() -> None:
    assert mean(CLASSIC) == 5.0


def test_population_stdev_divides_by_n() -> None:
    assert population_stdev(CLASSIC) == 2.0


def test_single_value_has_zero_stdev_and_zero_z() -> None:
    assert mean([7]) == 7.0
    assert population_stdev([7]) == 0.0
    assert z_scores([7]) == [0.0]


def test_mean_accepts_floats_and_negatives() -> None:
    assert mean([-1.5, 1.5, 0.0, 3.0]) == 0.75


def test_z_scores_exact_for_classic_series() -> None:
    scores = z_scores(CLASSIC)
    assert scores == [-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0]


def test_z_scores_have_zero_mean_and_unit_population_stdev() -> None:
    scores = z_scores([1.0, 2.5, 3.0, 8.0, -4.0])
    assert abs(mean(scores)) < 1e-12
    assert abs(population_stdev(scores) - 1.0) < 1e-12


def test_zero_variance_integers() -> None:
    values = [5, 5, 5]
    assert mean(values) == 5.0
    assert population_stdev(values) == 0.0
    assert z_scores(values) == [0.0, 0.0, 0.0]
    summary = summarize(values)
    assert summary.zero_variance is True
    assert summary.outlier_indices == ()


def test_zero_variance_repeated_float_is_exactly_zero() -> None:
    values = [0.1] * 7
    assert population_stdev(values) == 0.0
    assert z_scores(values) == [0.0] * 7
    assert flag_outliers(values, threshold=0.5) == [
        OutlierFlag(index=i, value=0.1, z_score=0.0, is_outlier=False) for i in range(7)
    ]


def test_zero_variance_never_flags_even_with_tiny_threshold() -> None:
    assert summarize([-2.0, -2.0], threshold=1e-9).outlier_indices == ()


def test_flags_exact_boundary_is_not_an_outlier() -> None:
    flags = flag_outliers(SPIKE)
    assert flags[-1] == OutlierFlag(index=9, value=100.0, z_score=3.0, is_outlier=False)
    assert all(not f.is_outlier for f in flags)


def test_flags_just_below_boundary_threshold() -> None:
    summary = summarize(SPIKE, threshold=2.9)
    assert summary.outlier_indices == (9,)


def test_flag_outliers_default_threshold_is_three() -> None:
    flags = flag_outliers(SPIKE)
    assert [f.is_outlier for f in flags] == [False] * 9 + [False]
    assert flag_outliers(SPIKE, threshold=3.0) == flags


def test_flag_outliers_preserves_input_order_and_values() -> None:
    flags = flag_outliers(CLASSIC, threshold=1.9)
    assert [f.index for f in flags] == list(range(8))
    assert [f.value for f in flags] == [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    assert [f.is_outlier for f in flags] == [False] * 7 + [True]
    assert flags[-1] == OutlierFlag(index=7, value=9.0, z_score=2.0, is_outlier=True)


def test_negative_outlier_is_flagged_by_absolute_z() -> None:
    values = [-100] + [10] * 9
    summary = summarize(values, threshold=2.9)
    assert summary.outlier_indices == (0,)


def test_summarize_full_result() -> None:
    summary = summarize(CLASSIC, threshold=1.9)
    assert summary == SeriesSummary(
        count=8,
        mean=5.0,
        stdev=2.0,
        zero_variance=False,
        outlier_indices=(7,),
    )


def test_summarize_accepts_generator() -> None:
    summary = summarize(x for x in CLASSIC)
    assert summary.count == 8
    assert summary.mean == 5.0


def test_summarize_no_outliers_when_all_within_threshold() -> None:
    summary = summarize([1, 2, 3])
    assert summary.outlier_indices == ()
    assert summary.zero_variance is False


def test_iterable_input_accepted_for_tuples() -> None:
    assert mean((1, 2, 3)) == 2.0


@pytest.mark.parametrize("bad", ["123", b"12", 5, None])
def test_non_iterable_or_text_values_raise_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        mean(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [[1, "2"], [None], [1.0, [2]], [True, 1]])
def test_non_numeric_elements_raise_type_error(bad: list[object]) -> None:
    with pytest.raises(TypeError):
        z_scores(bad)


@pytest.mark.parametrize("bad", [[], iter([])])
def test_empty_series_raises_value_error(bad: object) -> None:
    with pytest.raises(ValueError):
        mean(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        summarize(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_raise_value_error(bad: float) -> None:
    with pytest.raises(ValueError):
        population_stdev([1.0, bad])


@pytest.mark.parametrize("bad", [0, -1, 0.0, float("nan"), float("inf")])
def test_invalid_threshold_raises_value_error(bad: float) -> None:
    with pytest.raises(ValueError):
        flag_outliers(CLASSIC, threshold=bad)
    with pytest.raises(ValueError):
        summarize(CLASSIC, threshold=bad)


@pytest.mark.parametrize("bad", ["3", None, True])
def test_non_numeric_threshold_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        flag_outliers(CLASSIC, threshold=bad)  # type: ignore[arg-type]


def test_results_are_deterministic() -> None:
    assert summarize(SPIKE) == summarize(list(SPIKE))
    assert z_scores(CLASSIC) == z_scores(CLASSIC)
