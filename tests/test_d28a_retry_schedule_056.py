"""Deterministic unit tests for the d28a-056 retry schedule utility."""

from __future__ import annotations

import math

import pytest

from repo_ready.d28a_retry_schedule_056 import (
    RetryAttempt,
    RetrySchedule,
    build_retry_schedule,
)


def _delays(schedule: RetrySchedule) -> list[float]:
    return [a.nominal_s for a in schedule.attempts]


# --- happy paths -----------------------------------------------------------


def test_default_doubling_schedule() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=4)
    assert _delays(schedule) == [1.0, 2.0, 4.0, 8.0]
    assert [a.index for a in schedule.attempts] == [1, 2, 3, 4]
    assert schedule.retries == 4


def test_returns_typed_immutable_objects() -> None:
    schedule = build_retry_schedule(base_delay_s=0.5, max_retries=2)
    assert isinstance(schedule, RetrySchedule)
    assert isinstance(schedule.attempts, tuple)
    assert all(isinstance(a, RetryAttempt) for a in schedule.attempts)
    with pytest.raises(AttributeError):
        schedule.attempts = ()  # type: ignore[misc]


def test_cap_limits_every_delay() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=6, max_delay_s=5.0)
    assert _delays(schedule) == [1.0, 2.0, 4.0, 5.0, 5.0, 5.0]


def test_base_above_cap_is_capped_from_the_start() -> None:
    schedule = build_retry_schedule(base_delay_s=10.0, max_retries=3, max_delay_s=3.0)
    assert _delays(schedule) == [3.0, 3.0, 3.0]


def test_custom_multiplier() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=3, multiplier=3.0)
    assert _delays(schedule) == [1.0, 3.0, 9.0]


def test_multiplier_one_is_constant() -> None:
    schedule = build_retry_schedule(base_delay_s=2.0, max_retries=3, multiplier=1.0)
    assert _delays(schedule) == [2.0, 2.0, 2.0]


def test_jitter_bounds_are_relative_to_nominal() -> None:
    schedule = build_retry_schedule(
        base_delay_s=2.0, max_retries=2, multiplier=2.0, jitter_ratio=0.5
    )
    first, second = schedule.attempts
    assert (first.min_s, first.nominal_s, first.max_s) == (1.0, 2.0, 3.0)
    assert (second.min_s, second.nominal_s, second.max_s) == (2.0, 4.0, 6.0)


def test_jitter_upper_bound_respects_cap() -> None:
    schedule = build_retry_schedule(
        base_delay_s=4.0, max_retries=1, jitter_ratio=0.5, max_delay_s=5.0
    )
    attempt = schedule.attempts[0]
    assert attempt.nominal_s == 4.0
    assert attempt.min_s == 2.0
    assert attempt.max_s == 5.0


def test_zero_jitter_collapses_envelope() -> None:
    schedule = build_retry_schedule(base_delay_s=1.5, max_retries=3)
    for attempt in schedule.attempts:
        assert attempt.min_s == attempt.nominal_s == attempt.max_s


def test_full_jitter_lower_bound_is_zero() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=2, jitter_ratio=1.0)
    assert all(a.min_s == 0.0 for a in schedule.attempts)
    assert [a.max_s for a in schedule.attempts] == [2.0, 4.0]


def test_cumulative_totals_are_running_sums() -> None:
    schedule = build_retry_schedule(
        base_delay_s=1.0, max_retries=3, jitter_ratio=0.25
    )
    cum_min = 0.0
    cum_max = 0.0
    for attempt in schedule.attempts:
        cum_min += attempt.min_s
        cum_max += attempt.max_s
        assert attempt.cumulative_min_s == pytest.approx(cum_min)
        assert attempt.cumulative_max_s == pytest.approx(cum_max)
    assert schedule.best_case_total_s == pytest.approx(cum_min)
    assert schedule.worst_case_total_s == pytest.approx(cum_max)


def test_worst_case_total_for_plain_doubling() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=4)
    assert schedule.worst_case_total_s == 15.0
    assert schedule.best_case_total_s == 15.0


def test_output_is_deterministic() -> None:
    kwargs = dict(base_delay_s=0.3, max_retries=5, jitter_ratio=0.2, max_delay_s=2.0)
    assert build_retry_schedule(**kwargs) == build_retry_schedule(**kwargs)


def test_integer_inputs_are_accepted() -> None:
    schedule = build_retry_schedule(base_delay_s=1, max_retries=2, max_delay_s=10)
    assert _delays(schedule) == [1.0, 2.0]
    assert all(isinstance(a.nominal_s, float) for a in schedule.attempts)


def test_zero_base_delay_yields_zero_waits() -> None:
    schedule = build_retry_schedule(base_delay_s=0.0, max_retries=3, jitter_ratio=0.5)
    assert _delays(schedule) == [0.0, 0.0, 0.0]
    assert schedule.worst_case_total_s == 0.0


def test_large_retry_count_stays_finite_under_cap() -> None:
    schedule = build_retry_schedule(
        base_delay_s=1.0, max_retries=2000, max_delay_s=60.0
    )
    assert schedule.retries == 2000
    assert all(a.nominal_s <= 60.0 for a in schedule.attempts)
    assert schedule.attempts[-1].nominal_s == 60.0


def test_uncapped_large_growth_does_not_raise() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=2000)
    assert schedule.retries == 2000
    assert math.isinf(schedule.worst_case_total_s) or schedule.worst_case_total_s > 0


# --- empty and boundary inputs ---------------------------------------------


def test_zero_retries_gives_empty_schedule() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=0)
    assert schedule.attempts == ()
    assert schedule.retries == 0
    assert schedule.worst_case_total_s == 0.0
    assert schedule.best_case_total_s == 0.0


def test_empty_schedule_fits_zero_budget() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=0)
    assert schedule.fits_budget(0) is True
    assert schedule.fits_budget(0.0) is True


def test_single_retry() -> None:
    schedule = build_retry_schedule(base_delay_s=7.0, max_retries=1)
    assert _delays(schedule) == [7.0]


def test_max_delay_zero_forces_zero_waits() -> None:
    schedule = build_retry_schedule(base_delay_s=5.0, max_retries=3, max_delay_s=0)
    assert _delays(schedule) == [0.0, 0.0, 0.0]


def test_infinite_cap_is_allowed() -> None:
    schedule = build_retry_schedule(
        base_delay_s=1.0, max_retries=3, max_delay_s=math.inf
    )
    assert _delays(schedule) == [1.0, 2.0, 4.0]


# --- budget checks ---------------------------------------------------------


def test_fits_budget_exact_boundary_is_inclusive() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=3)  # 1+2+4=7
    assert schedule.fits_budget(7.0) is True
    assert schedule.fits_budget(6.999) is False


def test_fits_budget_uses_worst_case_with_jitter() -> None:
    schedule = build_retry_schedule(
        base_delay_s=1.0, max_retries=2, jitter_ratio=0.5
    )  # best 1+2=3, worst 1.5+3=4.5
    assert schedule.fits_budget(4.5) is True
    assert schedule.fits_budget(4.4) is False


def test_fits_budget_accepts_int_budget() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=2)
    assert schedule.fits_budget(3) is True


@pytest.mark.parametrize("budget", [-1.0, math.nan, -math.inf])
def test_fits_budget_rejects_invalid_budget(budget: float) -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=1)
    with pytest.raises(ValueError, match="budget_s"):
        schedule.fits_budget(budget)


def test_fits_budget_infinite_budget_means_unlimited() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=2)
    assert schedule.fits_budget(math.inf) is True


def test_fits_budget_rejects_bool_and_string() -> None:
    schedule = build_retry_schedule(base_delay_s=1.0, max_retries=1)
    with pytest.raises(TypeError, match="budget_s"):
        schedule.fits_budget(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="budget_s"):
        schedule.fits_budget("5")  # type: ignore[arg-type]


# --- invalid input error paths ---------------------------------------------


@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf])
def test_base_delay_must_be_finite_non_negative(value: float) -> None:
    with pytest.raises(ValueError, match="base_delay_s"):
        build_retry_schedule(base_delay_s=value, max_retries=1)


@pytest.mark.parametrize("value", [None, "1.0", True, [1.0]])
def test_base_delay_rejects_wrong_types(value: object) -> None:
    with pytest.raises(TypeError, match="base_delay_s"):
        build_retry_schedule(base_delay_s=value, max_retries=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-1, True, 1.0, "2", None])
def test_max_retries_must_be_non_negative_int(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="max_retries"):
        build_retry_schedule(base_delay_s=1.0, max_retries=value)  # type: ignore[arg-type]


def test_max_retries_negative_is_value_error() -> None:
    with pytest.raises(ValueError, match="max_retries"):
        build_retry_schedule(base_delay_s=1.0, max_retries=-1)


@pytest.mark.parametrize("value", [0.99, 0.0, -2.0, math.nan, math.inf])
def test_multiplier_must_be_finite_and_at_least_one(value: float) -> None:
    with pytest.raises(ValueError, match="multiplier"):
        build_retry_schedule(base_delay_s=1.0, max_retries=1, multiplier=value)


def test_multiplier_rejects_bool_and_string() -> None:
    with pytest.raises(TypeError, match="multiplier"):
        build_retry_schedule(base_delay_s=1.0, max_retries=1, multiplier=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="multiplier"):
        build_retry_schedule(base_delay_s=1.0, max_retries=1, multiplier="2")  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-1.0, math.nan])
def test_max_delay_must_be_non_negative_and_not_nan(value: float) -> None:
    with pytest.raises(ValueError, match="max_delay_s"):
        build_retry_schedule(base_delay_s=1.0, max_retries=1, max_delay_s=value)


def test_max_delay_rejects_wrong_type() -> None:
    with pytest.raises(TypeError, match="max_delay_s"):
        build_retry_schedule(base_delay_s=1.0, max_retries=1, max_delay_s=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-0.01, 1.01, math.nan, math.inf])
def test_jitter_ratio_must_be_in_unit_interval(value: float) -> None:
    with pytest.raises(ValueError, match="jitter_ratio"):
        build_retry_schedule(base_delay_s=1.0, max_retries=1, jitter_ratio=value)


def test_jitter_ratio_rejects_bool_and_string() -> None:
    with pytest.raises(TypeError, match="jitter_ratio"):
        build_retry_schedule(base_delay_s=1.0, max_retries=1, jitter_ratio=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="jitter_ratio"):
        build_retry_schedule(base_delay_s=1.0, max_retries=1, jitter_ratio="0.1")  # type: ignore[arg-type]


def test_error_messages_do_not_echo_values() -> None:
    with pytest.raises(ValueError) as excinfo:
        build_retry_schedule(base_delay_s=-123.456, max_retries=1)
    assert "123.456" not in str(excinfo.value)


def test_arguments_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        build_retry_schedule(1.0, 2)  # type: ignore[misc]


def test_required_arguments_are_enforced() -> None:
    with pytest.raises(TypeError):
        build_retry_schedule(base_delay_s=1.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        build_retry_schedule(max_retries=1)  # type: ignore[call-arg]
