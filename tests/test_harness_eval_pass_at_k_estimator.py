from __future__ import annotations

import math

import pytest

from repo_ready.harness_eval_pass_at_k_estimator import (
    PassAtKSummary,
    pass_at_k,
    render_summary,
    summarize_outcomes,
    wilson_interval,
)


def _naive_pass_at_k(n: int, c: int, k: int) -> float:
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


# --- pass_at_k ---------------------------------------------------------------


def test_pass_at_1_equals_acceptance_rate() -> None:
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)


def test_pass_at_k_matches_closed_form() -> None:
    for n, c, k in [(10, 3, 2), (10, 3, 5), (20, 1, 10), (7, 4, 3)]:
        assert pass_at_k(n, c, k) == pytest.approx(_naive_pass_at_k(n, c, k))


def test_pass_at_k_known_exact_value() -> None:
    # 1 - C(2, 2) / C(4, 2) = 1 - 1/6
    assert pass_at_k(4, 2, 2) == pytest.approx(5 / 6)


def test_pass_at_k_zero_accepted_is_zero() -> None:
    assert pass_at_k(5, 0, 3) == 0.0


def test_pass_at_k_all_accepted_is_one() -> None:
    assert pass_at_k(5, 5, 1) == 1.0


def test_pass_at_k_is_one_when_too_few_rejections() -> None:
    assert pass_at_k(5, 3, 3) == 1.0


def test_pass_at_k_monotonic_in_k() -> None:
    values = [pass_at_k(10, 2, k) for k in range(1, 11)]
    assert values == sorted(values)
    assert values[-1] == 1.0


def test_pass_at_k_large_n_is_exact_and_finite() -> None:
    value = pass_at_k(2000, 1, 1000)
    assert value == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("n", "c", "k"),
    [(0, 0, 1), (5, -1, 1), (5, 6, 1), (5, 2, 0), (5, 2, 6)],
)
def test_pass_at_k_rejects_out_of_range(n: int, c: int, k: int) -> None:
    with pytest.raises(ValueError):
        pass_at_k(n, c, k)


@pytest.mark.parametrize(
    ("n", "c", "k"),
    [(5.0, 2, 1), (5, True, 1), (5, 2, "1")],
)
def test_pass_at_k_rejects_non_int(n: object, c: object, k: object) -> None:
    with pytest.raises(TypeError):
        pass_at_k(n, c, k)  # type: ignore[arg-type]


# --- wilson_interval ---------------------------------------------------------


def test_wilson_interval_known_value() -> None:
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4901625, abs=1e-6)
    assert high == pytest.approx(0.9433178, abs=1e-6)


def test_wilson_interval_contains_point_estimate() -> None:
    low, high = wilson_interval(37, 120)
    assert low < 37 / 120 < high


def test_wilson_interval_bounds_at_extremes() -> None:
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert 0.0 < high < 1.0
    low, high = wilson_interval(10, 10)
    assert high == 1.0
    assert 0.0 < low < 1.0


def test_wilson_interval_is_symmetric() -> None:
    low, high = wilson_interval(3, 20)
    mirror_low, mirror_high = wilson_interval(17, 20)
    assert low == pytest.approx(1.0 - mirror_high)
    assert high == pytest.approx(1.0 - mirror_low)


def test_wilson_interval_widens_with_confidence() -> None:
    narrow = wilson_interval(30, 50, confidence=0.8)
    wide = wilson_interval(30, 50, confidence=0.99)
    assert wide[0] < narrow[0]
    assert wide[1] > narrow[1]


def test_wilson_interval_narrows_with_more_trials() -> None:
    small = wilson_interval(5, 10)
    large = wilson_interval(500, 1000)
    assert large[1] - large[0] < small[1] - small[0]


def test_wilson_interval_is_deterministic() -> None:
    assert wilson_interval(13, 41, 0.9) == wilson_interval(13, 41, 0.9)


@pytest.mark.parametrize(
    ("successes", "trials", "confidence"),
    [(0, 0, 0.95), (-1, 5, 0.95), (6, 5, 0.95), (2, 5, 0.0), (2, 5, 1.0)],
)
def test_wilson_interval_rejects_out_of_range(
    successes: int, trials: int, confidence: float
) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, trials, confidence)


@pytest.mark.parametrize(
    ("successes", "trials", "confidence"),
    [(2.0, 5, 0.95), (2, False, 0.95), (2, 5, "0.95"), (2, 5, True)],
)
def test_wilson_interval_rejects_bad_types(
    successes: object, trials: object, confidence: object
) -> None:
    with pytest.raises(TypeError):
        wilson_interval(successes, trials, confidence)  # type: ignore[arg-type]


# --- summarize_outcomes ------------------------------------------------------

OUTCOMES = {
    "graded-task-b": [True, False, False, False],
    "graded-task-a": [True, True, False, True],
    "graded-task-c": [False, False, False, False],
}


def test_summarize_outcomes_averages_per_task() -> None:
    summary = summarize_outcomes(OUTCOMES, ks=(2, 1))
    assert isinstance(summary, PassAtKSummary)
    assert summary.visibility == "public repo"
    assert summary.tasks == 3
    assert summary.samples == 12
    assert summary.accepted == 4
    assert list(summary.pass_at_k) == [1, 2]
    assert summary.pass_at_k[1] == pytest.approx((0.75 + 0.25 + 0.0) / 3)
    expected_k2 = (pass_at_k(4, 3, 2) + pass_at_k(4, 1, 2) + 0.0) / 3
    assert summary.pass_at_k[2] == pytest.approx(expected_k2)
    assert summary.acceptance_rate == pytest.approx(1 / 3)
    assert summary.acceptance_interval == wilson_interval(4, 12)


def test_summarize_outcomes_private_repo_label() -> None:
    summary = summarize_outcomes(OUTCOMES, visibility="private", confidence=0.9)
    assert summary.visibility == "private repo"
    assert summary.confidence == 0.9
    assert summary.acceptance_interval == wilson_interval(4, 12, 0.9)


def test_summarize_outcomes_is_order_independent() -> None:
    reordered = dict(reversed(list(OUTCOMES.items())))
    assert summarize_outcomes(OUTCOMES, ks=(1, 3)) == summarize_outcomes(
        reordered, ks=(3, 1)
    )


def test_summarize_outcomes_accepts_tuples() -> None:
    summary = summarize_outcomes({"graded-task": (True, False)})
    assert summary.pass_at_k == {1: 0.5}


@pytest.mark.parametrize(
    ("outcomes", "kwargs"),
    [
        ({}, {}),
        ({"graded-task": []}, {}),
        ({"": [True]}, {}),
        ({"graded-task": [True, False]}, {"ks": (3,)}),
        ({"graded-task": [True]}, {"ks": ()}),
        ({"graded-task": [True]}, {"ks": (0,)}),
        ({"graded-task": [True]}, {"visibility": "internal"}),
        ({"graded-task": [True]}, {"confidence": 1.5}),
    ],
)
def test_summarize_outcomes_rejects_invalid_values(
    outcomes: dict[str, list[bool]], kwargs: dict[str, object]
) -> None:
    with pytest.raises(ValueError):
        summarize_outcomes(outcomes, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "outcomes",
    [
        [("graded-task", [True])],
        {"graded-task": "TF"},
        {"graded-task": [1, 0]},
        {"graded-task": {True}},
    ],
)
def test_summarize_outcomes_rejects_invalid_types(outcomes: object) -> None:
    with pytest.raises(TypeError):
        summarize_outcomes(outcomes)  # type: ignore[arg-type]


def test_summarize_outcomes_rejects_non_int_k() -> None:
    with pytest.raises(TypeError):
        summarize_outcomes({"graded-task": [True]}, ks=(1.0,))  # type: ignore[arg-type]


# --- render_summary ----------------------------------------------------------


def test_render_summary_is_deterministic_markdown() -> None:
    summary = summarize_outcomes(OUTCOMES, ks=(1, 2), visibility="private")
    low, high = summary.acceptance_interval
    expected = "\n".join(
        [
            "# Graded pass@k summary (private repo)",
            "",
            "- Tasks: 3",
            "- Samples: 12 (4 accepted)",
            f"- Acceptance rate: 0.3333 (95% Wilson interval {low:.4f}-{high:.4f})",
            "",
            "| k | pass@k |",
            "| --- | --- |",
            f"| 1 | {summary.pass_at_k[1]:.4f} |",
            f"| 2 | {summary.pass_at_k[2]:.4f} |",
            "",
            "-- The Ormas team",
            "",
        ]
    )
    assert render_summary(summary) == expected
    assert render_summary(summary) == render_summary(summary)
