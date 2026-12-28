from __future__ import annotations

from decimal import Decimal

import pytest

from repo_ready.d28b_sla_window_076 import (
    DOWN,
    UP,
    BreachWindow,
    RollingUptime,
    StatusEvent,
    breach_windows,
    downtime_budget_seconds,
    normalize_events,
    rolling_uptime,
    uptime_percentage,
)


def ev(ts: int, status: str) -> StatusEvent:
    return StatusEvent(timestamp=ts, status=status)


# --- StatusEvent validation -------------------------------------------------


def test_status_event_accepts_valid_values() -> None:
    event = ev(0, UP)
    assert event.timestamp == 0
    assert event.status == "up"
    assert ev(5, DOWN).status == "down"


@pytest.mark.parametrize("ts", [-1, 1.0, "3", None])
def test_status_event_rejects_bad_timestamp_type_or_negative(ts: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        StatusEvent(timestamp=ts, status=UP)  # type: ignore[arg-type]


def test_status_event_rejects_bool_timestamp() -> None:
    with pytest.raises(TypeError):
        StatusEvent(timestamp=True, status=UP)  # type: ignore[arg-type]


@pytest.mark.parametrize("status", ["UP", "degraded", "", None, 1])
def test_status_event_rejects_unknown_status(status: object) -> None:
    with pytest.raises(ValueError):
        StatusEvent(timestamp=0, status=status)  # type: ignore[arg-type]


# --- normalize_events -------------------------------------------------------


def test_normalize_events_sorts_by_timestamp() -> None:
    result = normalize_events([ev(30, UP), ev(10, DOWN), ev(20, UP)])
    assert [e.timestamp for e in result] == [10, 20, 30]


def test_normalize_events_empty_returns_empty_tuple() -> None:
    assert normalize_events([]) == ()


def test_normalize_events_rejects_duplicate_timestamp() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        normalize_events([ev(5, UP), ev(5, DOWN)])


def test_normalize_events_rejects_non_event() -> None:
    with pytest.raises(TypeError):
        normalize_events([ev(0, UP), ("0", "up")])  # type: ignore[list-item]


# --- uptime_percentage ------------------------------------------------------


def test_uptime_all_up_is_100() -> None:
    assert uptime_percentage([ev(0, UP)], 0, 100) == Decimal("100.0000")


def test_uptime_partial_downtime() -> None:
    events = [ev(0, UP), ev(25, DOWN), ev(50, UP)]
    assert uptime_percentage(events, 0, 100) == Decimal("75.0000")


def test_uptime_window_clipped_to_segments() -> None:
    events = [ev(0, UP), ev(10, DOWN), ev(20, UP)]
    # window [5, 15): 5s up, 5s down
    assert uptime_percentage(events, 5, 15) == Decimal("50.0000")


def test_uptime_last_status_holds_to_window_end() -> None:
    events = [ev(0, UP), ev(50, DOWN)]
    assert uptime_percentage(events, 0, 100) == Decimal("50.0000")


def test_uptime_all_down_is_zero() -> None:
    assert uptime_percentage([ev(0, DOWN)], 0, 10) == Decimal("0.0000")


def test_uptime_rounds_half_up_to_four_places() -> None:
    # 2 down of 3 seconds up -> 33.3333...; 1 down of 3 -> 66.6666...7
    assert uptime_percentage([ev(0, UP), ev(1, DOWN)], 0, 3) == Decimal("33.3333")
    assert uptime_percentage([ev(0, UP), ev(2, DOWN)], 0, 3) == Decimal("66.6667")


def test_uptime_accepts_unsorted_events() -> None:
    events = [ev(50, UP), ev(0, UP), ev(25, DOWN)]
    assert uptime_percentage(events, 0, 100) == Decimal("75.0000")


def test_uptime_empty_events_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        uptime_percentage([], 0, 10)


def test_uptime_end_not_after_start_raises() -> None:
    with pytest.raises(ValueError, match="greater than start"):
        uptime_percentage([ev(0, UP)], 10, 10)
    with pytest.raises(ValueError, match="greater than start"):
        uptime_percentage([ev(0, UP)], 10, 5)


def test_uptime_window_before_first_event_raises() -> None:
    with pytest.raises(ValueError, match="precedes"):
        uptime_percentage([ev(10, UP)], 5, 20)


def test_uptime_rejects_float_and_negative_bounds() -> None:
    with pytest.raises(TypeError):
        uptime_percentage([ev(0, UP)], 0.0, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        uptime_percentage([ev(0, UP)], -1, 10)


# --- downtime_budget_seconds ------------------------------------------------


def test_budget_99_9_over_30_days() -> None:
    assert downtime_budget_seconds(Decimal("99.9"), 30 * 24 * 3600) == 2592


def test_budget_full_slo_is_zero() -> None:
    assert downtime_budget_seconds(100, 1000) == 0


def test_budget_rounds_down() -> None:
    # 0.5% of 99 seconds = 0.495 -> 0
    assert downtime_budget_seconds(Decimal("99.5"), 99) == 0


def test_budget_accepts_int_slo_and_returns_int() -> None:
    result = downtime_budget_seconds(90, 1000)
    assert result == 100
    assert type(result) is int


@pytest.mark.parametrize("slo", [0, Decimal("0"), -1, Decimal("100.01"), Decimal("101")])
def test_budget_rejects_out_of_range_slo(slo: object) -> None:
    with pytest.raises(ValueError):
        downtime_budget_seconds(slo, 100)  # type: ignore[arg-type]


def test_budget_rejects_non_finite_slo() -> None:
    with pytest.raises(ValueError):
        downtime_budget_seconds(Decimal("NaN"), 100)


@pytest.mark.parametrize("slo", [99.9, "99.9", None, True])
def test_budget_rejects_wrong_slo_type(slo: object) -> None:
    with pytest.raises(TypeError):
        downtime_budget_seconds(slo, 100)  # type: ignore[arg-type]


@pytest.mark.parametrize("window", [0, -5])
def test_budget_rejects_non_positive_window(window: int) -> None:
    with pytest.raises(ValueError):
        downtime_budget_seconds(99, window)


def test_budget_rejects_float_window() -> None:
    with pytest.raises(TypeError):
        downtime_budget_seconds(99, 100.0)  # type: ignore[arg-type]


# --- rolling_uptime ---------------------------------------------------------


def test_rolling_uptime_windows_and_values() -> None:
    events = [ev(0, UP), ev(30, DOWN), ev(40, UP)]
    result = rolling_uptime(events, window_seconds=20, step_seconds=10, end=60)
    assert result == (
        RollingUptime(0, 20, Decimal("100.0000"), 0),
        RollingUptime(10, 30, Decimal("100.0000"), 0),
        RollingUptime(20, 40, Decimal("50.0000"), 10),
        RollingUptime(30, 50, Decimal("50.0000"), 10),
        RollingUptime(40, 60, Decimal("100.0000"), 0),
    )


def test_rolling_uptime_only_full_windows_before_end() -> None:
    result = rolling_uptime([ev(0, UP)], window_seconds=10, step_seconds=4, end=15)
    assert [(w.start, w.end) for w in result] == [(0, 10), (4, 14)]


def test_rolling_uptime_no_window_fits_returns_empty() -> None:
    assert rolling_uptime([ev(0, UP)], window_seconds=10, step_seconds=1, end=5) == ()


def test_rolling_uptime_window_exactly_fits() -> None:
    result = rolling_uptime([ev(0, UP)], window_seconds=10, step_seconds=1, end=10)
    assert [(w.start, w.end) for w in result] == [(0, 10)]


def test_rolling_uptime_starts_at_first_event_not_zero() -> None:
    result = rolling_uptime([ev(100, UP)], window_seconds=10, step_seconds=10, end=130)
    assert [w.start for w in result] == [100, 110, 120]


def test_rolling_uptime_empty_events_raises() -> None:
    with pytest.raises(ValueError):
        rolling_uptime([], window_seconds=10, step_seconds=1, end=20)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_seconds": 0, "step_seconds": 1, "end": 10},
        {"window_seconds": 10, "step_seconds": 0, "end": 10},
        {"window_seconds": 10, "step_seconds": 1, "end": -1},
    ],
)
def test_rolling_uptime_rejects_bad_numbers(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        rolling_uptime([ev(0, UP)], **kwargs)


def test_rolling_uptime_rejects_float_step() -> None:
    with pytest.raises(TypeError):
        rolling_uptime([ev(0, UP)], window_seconds=10, step_seconds=1.5, end=10)  # type: ignore[arg-type]


# --- breach_windows ---------------------------------------------------------


def test_breach_none_when_always_above_slo() -> None:
    assert (
        breach_windows(
            [ev(0, UP)], slo_percent=99, window_seconds=10, step_seconds=5, end=100
        )
        == ()
    )


def test_breach_single_span_merged() -> None:
    events = [ev(0, UP), ev(20, DOWN), ev(30, UP)]
    result = breach_windows(
        events, slo_percent=90, window_seconds=10, step_seconds=5, end=50
    )
    # windows [15,25) 50%, [20,30) 0%, [25,35) 50% breach; [10,20) 100% ok
    assert result == (
        BreachWindow(
            start=15,
            end=35,
            downtime_seconds=10,
            worst_uptime_percent=Decimal("0.0000"),
        ),
    )


def test_breach_separate_spans_when_gap() -> None:
    events = [ev(0, UP), ev(10, DOWN), ev(20, UP), ev(50, DOWN), ev(60, UP)]
    result = breach_windows(
        events, slo_percent=99, window_seconds=10, step_seconds=10, end=70
    )
    assert [(b.start, b.end) for b in result] == [(10, 20), (50, 60)]
    assert all(isinstance(b, BreachWindow) for b in result)


def test_breach_touching_windows_are_merged() -> None:
    events = [ev(0, DOWN), ev(20, UP)]
    result = breach_windows(
        events, slo_percent=50, window_seconds=10, step_seconds=10, end=40
    )
    assert [(b.start, b.end) for b in result] == [(0, 20)]


def test_breach_is_strict_at_slo_boundary() -> None:
    # exactly 90% uptime over 10s (1s down) must NOT breach a 90% SLO
    events = [ev(0, UP), ev(5, DOWN), ev(6, UP)]
    result = breach_windows(
        events, slo_percent=90, window_seconds=10, step_seconds=10, end=10
    )
    assert result == ()


def test_breach_just_below_boundary_breaches() -> None:
    events = [ev(0, UP), ev(5, DOWN), ev(7, UP)]
    result = breach_windows(
        events, slo_percent=90, window_seconds=10, step_seconds=10, end=10
    )
    assert len(result) == 1
    assert result[0].worst_uptime_percent == Decimal("80.0000")


def test_breach_no_windows_fit_returns_empty() -> None:
    assert (
        breach_windows(
            [ev(0, DOWN)], slo_percent=99, window_seconds=10, step_seconds=1, end=5
        )
        == ()
    )


def test_breach_validates_slo_and_events() -> None:
    with pytest.raises(ValueError):
        breach_windows(
            [ev(0, UP)], slo_percent=0, window_seconds=10, step_seconds=1, end=10
        )
    with pytest.raises(TypeError):
        breach_windows(
            [ev(0, UP)], slo_percent=99.0, window_seconds=10, step_seconds=1, end=10  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        breach_windows(
            [], slo_percent=99, window_seconds=10, step_seconds=1, end=10
        )


def test_breach_is_deterministic_regardless_of_input_order() -> None:
    events = [ev(20, DOWN), ev(0, UP), ev(30, UP)]
    shuffled = [ev(30, UP), ev(0, UP), ev(20, DOWN)]
    kwargs = {"slo_percent": 90, "window_seconds": 10, "step_seconds": 5, "end": 50}
    assert breach_windows(events, **kwargs) == breach_windows(shuffled, **kwargs)
