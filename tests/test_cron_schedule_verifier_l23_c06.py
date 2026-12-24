"""Tests for the cron parser and the schedule verifier."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    fire_times_between,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_c06 import (
    MaintenanceWindow,
    ScheduledJob,
    ScheduleError,
    simulate_occurrences,
    verify_schedule,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# --- parsing -----------------------------------------------------------------


def test_star_step_minutes_expand() -> None:
    spec = parse_cron("*/15 * * * *")
    assert spec.minutes == (0, 15, 30, 45)
    assert spec.hours == tuple(range(24))


def test_named_weekdays_range_is_monday_to_friday() -> None:
    spec = parse_cron("0 9 * * mon-fri")
    assert spec.days_of_week == (1, 2, 3, 4, 5)
    assert spec.hours == (9,)


def test_named_months_and_case_insensitive_names() -> None:
    spec = parse_cron("0 0 1 JAN,jul *")
    assert spec.months == (1, 7)


def test_sunday_is_zero_or_seven() -> None:
    assert parse_cron("0 0 * * 7").days_of_week == (0,)
    assert parse_cron("0 0 * * 0").days_of_week == (0,)


def test_list_with_range_and_step_combined() -> None:
    spec = parse_cron("1,10-12,20/5 * * * *")
    assert spec.minutes == (1, 10, 11, 12, 20, 25, 30, 35, 40, 45, 50, 55)


def test_value_with_step_runs_to_field_maximum() -> None:
    assert parse_cron("5/20 * * * *").minutes == (5, 25, 45)


@pytest.mark.parametrize(
    ("expression", "field"),
    [
        ("60 * * * *", "minute"),
        ("* 24 * * *", "hour"),
        ("* * 0 * *", "dom"),
        ("* * 32 * *", "dom"),
        ("* * * 13 *", "month"),
        ("* * * * 8", "dow"),
        ("5-1 * * * *", "minute"),
        ("*/0 * * * *", "minute"),
        ("1-5/0 * * * *", "minute"),
        ("*/x * * * *", "minute"),
        ("1-2-3 * * * *", "minute"),
        ("1,,2 * * * *", "minute"),
        ("-5 * * * *", "minute"),
        ("a * * * *", "minute"),
        ("* * * * mon-xyz", "dow"),
        ("* * * foo *", "month"),
    ],
)
def test_invalid_fields_raise_structured_errors(expression: str, field: str) -> None:
    with pytest.raises(CronParseError) as info:
        parse_cron(expression)
    assert info.value.field == field
    assert info.value.reason


def test_wrong_field_count_is_rejected() -> None:
    with pytest.raises(CronParseError) as info:
        parse_cron("* * * *")
    assert info.value.field == "expression"
    assert "expected 5 fields, got 4" in info.value.reason


def test_empty_and_non_string_expressions_are_rejected() -> None:
    with pytest.raises(CronParseError):
        parse_cron("")
    with pytest.raises(CronParseError):
        parse_cron(None)  # type: ignore[arg-type]


# --- fire-time iteration -----------------------------------------------------


def test_next_fire_times_hourly() -> None:
    spec = parse_cron("30 * * * *")
    fires = next_fire_times(spec, utc(2024, 1, 1, 0, 45), 2)
    assert fires == [utc(2024, 1, 1, 1, 30), utc(2024, 1, 1, 2, 30)]


def test_start_exactly_on_fire_time_is_excluded() -> None:
    spec = parse_cron("0 * * * *")
    assert next_fire_times(spec, utc(2024, 1, 1, 0, 0), 1) == [utc(2024, 1, 1, 1, 0)]


def test_leap_day_schedule_skips_non_leap_years() -> None:
    spec = parse_cron("0 0 29 2 *")
    fires = next_fire_times(spec, utc(2023, 1, 1), 2)
    assert fires == [utc(2024, 2, 29), utc(2028, 2, 29)]


def test_dom_and_dow_use_union_when_both_restricted() -> None:
    # 2024-01-05 is a Friday; 2024-01-13 is the 13th and a Saturday.
    spec = parse_cron("0 12 13 * fri")
    fires = next_fire_times(spec, utc(2024, 1, 1), 4)
    assert fires == [
        utc(2024, 1, 5, 12),
        utc(2024, 1, 12, 12),
        utc(2024, 1, 13, 12),
        utc(2024, 1, 19, 12),
    ]


def test_star_dom_with_weekday_restricts_to_that_weekday() -> None:
    # 2024-01-01 is a Monday, so the first Sunday is 2024-01-07.
    spec = parse_cron("0 0 * * sun")
    assert next_fire_times(spec, utc(2024, 1, 1), 1) == [utc(2024, 1, 7)]


def test_impossible_schedule_returns_empty_list() -> None:
    assert next_fire_times(parse_cron("0 0 31 2 *"), utc(2024, 1, 1), 3) == []


def test_zero_count_and_negative_count() -> None:
    spec = parse_cron("* * * * *")
    assert next_fire_times(spec, utc(2024, 1, 1), 0) == []
    with pytest.raises(ValueError):
        next_fire_times(spec, utc(2024, 1, 1), -1)


def test_naive_start_yields_naive_results() -> None:
    spec = parse_cron("0 6 * * *")
    fires = next_fire_times(spec, datetime(2024, 3, 1, 7, 0), 1)
    assert fires == [datetime(2024, 3, 2, 6, 0)]
    assert fires[0].tzinfo is None


def test_non_utc_aware_start_is_rejected() -> None:
    plus_one = timezone(timedelta(hours=1))
    with pytest.raises(ValueError):
        next_fire_times(parse_cron("0 0 * * *"), datetime(2024, 1, 1, tzinfo=plus_one), 1)


def test_fire_times_between_is_half_open() -> None:
    spec = parse_cron("0 * * * *")
    fires = fire_times_between(spec, utc(2024, 1, 1, 0), utc(2024, 1, 1, 2))
    assert fires == [utc(2024, 1, 1, 0), utc(2024, 1, 1, 1)]


def test_fire_times_between_empty_range() -> None:
    spec = parse_cron("0 * * * *")
    assert fire_times_between(spec, utc(2024, 1, 1, 2), utc(2024, 1, 1, 2)) == []


# --- verifier: concurrency ---------------------------------------------------


def test_overlapping_jobs_peak_concurrency() -> None:
    jobs = [
        ScheduledJob("a", "0 * * * *", 30),
        ScheduledJob("b", "15 * * * *", 30),
    ]
    report = verify_schedule(jobs, [], utc(2024, 1, 1, 0), utc(2024, 1, 1, 2))
    assert report.peak_concurrency == 2
    assert report.peak_at == utc(2024, 1, 1, 0, 15)
    assert len(report.occurrences) == 4


def test_back_to_back_runs_do_not_count_as_overlap() -> None:
    jobs = [ScheduledJob("a", "0 * * * *", 60)]
    report = verify_schedule(jobs, [], utc(2024, 1, 1, 0), utc(2024, 1, 1, 5))
    assert report.peak_concurrency == 1
    assert report.ok


def test_empty_schedule_has_no_peak() -> None:
    report = verify_schedule([], [], utc(2024, 1, 1), utc(2024, 1, 2))
    assert report.peak_concurrency == 0
    assert report.peak_at is None
    assert report.occurrences == ()
    assert report.ok


def test_leap_day_job_simulated_in_range() -> None:
    jobs = [ScheduledJob("leap", "0 0 29 2 *", 5)]
    occ = simulate_occurrences(jobs, utc(2024, 1, 1), utc(2025, 1, 1))
    assert len(occ) == 1
    assert occ[0].start == utc(2024, 2, 29)
    assert occ[0].end == utc(2024, 2, 29, 0, 5)


# --- verifier: maintenance collisions ----------------------------------------


def test_maintenance_window_collisions_are_reported() -> None:
    jobs = [
        ScheduledJob("a", "0 * * * *", 30),
        ScheduledJob("b", "15 * * * *", 30),
    ]
    window = MaintenanceWindow("maint", utc(2024, 1, 1, 0), utc(2024, 1, 1, 1))
    report = verify_schedule(jobs, [window], utc(2024, 1, 1, 0), utc(2024, 1, 1, 2))
    assert [(c.job, c.window) for c in report.maintenance_collisions] == [
        ("a", "maint"),
        ("b", "maint"),
    ]
    assert not report.ok


def test_run_ending_exactly_at_window_start_does_not_collide() -> None:
    jobs = [ScheduledJob("a", "0 * * * *", 60)]
    window = MaintenanceWindow("maint", utc(2024, 1, 1, 1), utc(2024, 1, 1, 2))
    report = verify_schedule(jobs, [window], utc(2024, 1, 1, 0), utc(2024, 1, 1, 2))
    # The 00:00 run ends at 01:00 (== window start); the 01:00 run collides.
    assert [c.run_start for c in report.maintenance_collisions] == [utc(2024, 1, 1, 1)]


# --- verifier: minimum gap ----------------------------------------------------


def test_gap_violations_between_consecutive_runs() -> None:
    jobs = [ScheduledJob("tick", "*/20 * * * *", 10)]
    report = verify_schedule(
        jobs, [], utc(2024, 1, 1, 0), utc(2024, 1, 1, 1), min_gap_minutes=15
    )
    assert [(g.first_end, g.next_start, g.gap_minutes) for g in report.gap_violations] == [
        (utc(2024, 1, 1, 0, 10), utc(2024, 1, 1, 0, 20), 10),
        (utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 0, 40), 10),
    ]


def test_gap_exactly_at_minimum_is_not_a_violation() -> None:
    jobs = [ScheduledJob("tick", "*/20 * * * *", 5)]
    report = verify_schedule(
        jobs, [], utc(2024, 1, 1, 0), utc(2024, 1, 1, 1), min_gap_minutes=15
    )
    assert report.gap_violations == ()


def test_overlapping_runs_of_one_job_are_gap_violations() -> None:
    jobs = [ScheduledJob("slow", "0 * * * *", 90)]
    report = verify_schedule(jobs, [], utc(2024, 1, 1, 0), utc(2024, 1, 1, 3))
    # Runs: 00:00-01:30, 01:00-02:30, 02:00-03:30; two overlapping pairs.
    assert [g.gap_minutes for g in report.gap_violations] == [-30, -30]


# --- invalid input -------------------------------------------------------------


def test_invalid_job_expression_raises_schedule_error() -> None:
    jobs = [ScheduledJob("bad", "61 * * * *", 5)]
    with pytest.raises(ScheduleError, match="bad"):
        verify_schedule(jobs, [], utc(2024, 1, 1), utc(2024, 1, 2))


@pytest.mark.parametrize("duration", [0, -3, 2.5, True])
def test_invalid_duration_is_rejected(duration: object) -> None:
    jobs = [ScheduledJob("j", "* * * * *", duration)]  # type: ignore[arg-type]
    with pytest.raises(ScheduleError):
        verify_schedule(jobs, [], utc(2024, 1, 1), utc(2024, 1, 2))


def test_duplicate_and_empty_job_names_are_rejected() -> None:
    with pytest.raises(ScheduleError):
        verify_schedule(
            [ScheduledJob("x", "* * * * *", 1), ScheduledJob("x", "* * * * *", 1)],
            [],
            utc(2024, 1, 1),
            utc(2024, 1, 2),
        )
    with pytest.raises(ScheduleError):
        verify_schedule([ScheduledJob("  ", "* * * * *", 1)], [], utc(2024, 1, 1), utc(2024, 1, 2))


def test_inverted_window_is_rejected() -> None:
    window = MaintenanceWindow("w", utc(2024, 1, 2), utc(2024, 1, 1))
    with pytest.raises(ScheduleError):
        verify_schedule([], [window], utc(2024, 1, 1), utc(2024, 1, 3))


def test_inverted_simulation_range_is_rejected() -> None:
    with pytest.raises(ScheduleError):
        simulate_occurrences([], utc(2024, 1, 2), utc(2024, 1, 1))


def test_negative_min_gap_is_rejected() -> None:
    with pytest.raises(ScheduleError):
        verify_schedule([], [], utc(2024, 1, 1), utc(2024, 1, 2), min_gap_minutes=-1)
