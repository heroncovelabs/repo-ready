"""Tests for the cron parser and the schedule verifier.

Expected values were derived by hand from the calendar (2024-01-01 is a Monday;
2024 is a leap year) and from the schedules written in each test.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from repo_ready.cron_parser_l23_b06 import CronParseError, next_fire_times, parse_cron
from repo_ready.schedule_verifier_l23_b06 import (
    JobRun,
    MaintenanceWindow,
    Peak,
    ScheduledJob,
    find_maintenance_collisions,
    find_min_gap_violations,
    peak_concurrency,
    simulate_runs,
    verify_schedule,
)

UTC = timezone.utc


def dt(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# ---------------------------------------------------------------- parsing


def test_parse_star_steps_and_lists() -> None:
    spec = parse_cron("*/15 0-2,10 1,15 */3 *")
    assert spec.minutes == frozenset({0, 15, 30, 45})
    assert spec.hours == frozenset({0, 1, 2, 10})
    assert spec.days_of_month == frozenset({1, 15})
    assert spec.months == frozenset({1, 4, 7, 10})
    assert spec.days_of_week == frozenset(range(7))
    assert spec.dom_restricted is True
    assert spec.dow_restricted is False


def test_value_with_step_runs_to_field_maximum() -> None:
    spec = parse_cron("5/20 * * * *")
    assert spec.minutes == frozenset({5, 25, 45})


def test_named_months_and_weekdays_case_insensitive() -> None:
    spec = parse_cron("0 9 * JAN-MAR,dec MON-FRI")
    assert spec.months == frozenset({1, 2, 3, 12})
    assert spec.days_of_week == frozenset({1, 2, 3, 4, 5})


def test_sunday_is_zero_or_seven() -> None:
    assert parse_cron("0 0 * * 7").days_of_week == frozenset({0})
    assert parse_cron("0 0 * * SUN").days_of_week == frozenset({0})
    assert parse_cron("0 0 * * 5-7").days_of_week == frozenset({5, 6, 0})


@pytest.mark.parametrize(
    ("expression", "field"),
    [
        ("60 * * * *", "minute"),
        ("* 24 * * *", "hour"),
        ("* * 0 * *", "day_of_month"),
        ("* * 32 * *", "day_of_month"),
        ("* * * 0 *", "month"),
        ("* * * 13 *", "month"),
        ("* * * * 8", "day_of_week"),
        ("* * * foo *", "month"),
    ],
)
def test_out_of_range_or_unknown_values_rejected(expression: str, field: str) -> None:
    with pytest.raises(CronParseError) as info:
        parse_cron(expression)
    assert info.value.field == field
    assert info.value.expression == expression


@pytest.mark.parametrize(
    "expression",
    [
        "*/0 * * * *",
        "0-10/0 * * * *",
        "5-1 * * * *",
        "1-2-3 * * * *",
        "1/2/3 * * * *",
        "1,,2 * * * *",
        "a * * * *",
        "-5 * * * *",
        "*-5 * * * *",
        "1.5 * * * *",
        "* * * *",
        "* * * * * *",
        "",
        "   ",
    ],
)
def test_malformed_expressions_rejected(expression: str) -> None:
    with pytest.raises(CronParseError):
        parse_cron(expression)


def test_zero_step_error_names_the_step() -> None:
    with pytest.raises(CronParseError) as info:
        parse_cron("*/0 * * * *")
    assert info.value.field == "minute"
    assert "step" in info.value.reason


def test_field_count_error_uses_expression_field() -> None:
    with pytest.raises(CronParseError) as info:
        parse_cron("* * * *")
    assert info.value.field == "expression"
    assert "found 4" in info.value.reason


def test_non_string_expression_rejected() -> None:
    with pytest.raises(CronParseError):
        parse_cron(None)  # type: ignore[arg-type]


# ---------------------------------------------------------- fire times


def test_next_fire_times_strictly_after_start() -> None:
    spec = parse_cron("*/30 9 * * *")
    got = next_fire_times(spec, dt(2024, 3, 4, 9, 0), 3)
    assert got == [dt(2024, 3, 4, 9, 30), dt(2024, 3, 5, 9, 0), dt(2024, 3, 5, 9, 30)]


def test_next_fire_times_rolls_over_month_and_year() -> None:
    spec = parse_cron("0 0 31 * *")
    got = next_fire_times(spec, dt(2024, 4, 30, 12, 0), 2)
    assert got == [dt(2024, 5, 31, 0, 0), dt(2024, 7, 31, 0, 0)]


def test_leap_day_schedule_hits_29_february_of_leap_years() -> None:
    spec = parse_cron("0 0 29 2 *")
    got = next_fire_times(spec, dt(2023, 3, 1), 2)
    assert got == [dt(2024, 2, 29, 0, 0), dt(2028, 2, 29, 0, 0)]


def test_leap_day_not_selected_in_non_leap_year() -> None:
    spec = parse_cron("0 0 29 2 *")
    got = next_fire_times(spec, dt(2025, 1, 1), 1)
    assert got == [dt(2028, 2, 29, 0, 0)]


def test_impossible_schedule_returns_empty() -> None:
    assert next_fire_times(parse_cron("0 0 31 2 *"), dt(2024, 1, 1), 3) == []


def test_named_weekday_schedule() -> None:
    # 2024-01-01 is a Monday, so the first Friday is 2024-01-05.
    spec = parse_cron("0 9 * * FRI")
    got = next_fire_times(spec, dt(2024, 1, 1), 2)
    assert got == [dt(2024, 1, 5, 9, 0), dt(2024, 1, 12, 9, 0)]


def test_weekday_range_skips_weekend() -> None:
    spec = parse_cron("0 9 * * mon-fri")
    got = next_fire_times(spec, dt(2024, 1, 5, 9, 0), 2)
    assert got == [dt(2024, 1, 8, 9, 0), dt(2024, 1, 9, 9, 0)]


def test_dom_and_dow_union_when_both_restricted() -> None:
    # Fridays OR the 13th.  Jan 2024: Fri 5, Fri 12, Sat 13.
    spec = parse_cron("0 0 13 * fri")
    got = next_fire_times(spec, dt(2024, 1, 1), 3)
    assert got == [dt(2024, 1, 5, 0, 0), dt(2024, 1, 12, 0, 0), dt(2024, 1, 13, 0, 0)]


def test_dom_and_dow_intersection_when_dow_is_star() -> None:
    spec = parse_cron("0 0 13 * *")
    got = next_fire_times(spec, dt(2024, 1, 1), 2)
    assert got == [dt(2024, 1, 13, 0, 0), dt(2024, 2, 13, 0, 0)]


def test_zero_count_returns_empty_and_bad_count_raises() -> None:
    spec = parse_cron("* * * * *")
    assert next_fire_times(spec, dt(2024, 1, 1), 0) == []
    with pytest.raises(ValueError):
        next_fire_times(spec, dt(2024, 1, 1), -1)
    with pytest.raises(TypeError):
        next_fire_times(spec, dt(2024, 1, 1), 1.5)  # type: ignore[arg-type]


def test_aware_datetime_is_converted_to_utc() -> None:
    from datetime import timedelta, timezone as tz

    plus_two = tz(timedelta(hours=2))
    after = datetime(2024, 1, 1, 11, 0, tzinfo=plus_two)  # 09:00 UTC
    got = next_fire_times(parse_cron("0 10 * * *"), after, 1)
    assert got == [dt(2024, 1, 1, 10, 0)]


# ------------------------------------------------------- simulation


def test_simulate_runs_includes_start_and_excludes_end() -> None:
    job = ScheduledJob("hourly", "0 * * * *", 10)
    runs = simulate_runs([job], dt(2024, 1, 1, 0, 0), dt(2024, 1, 1, 3, 0))
    assert [r.start for r in runs] == [dt(2024, 1, 1, 0), dt(2024, 1, 1, 1), dt(2024, 1, 1, 2)]
    assert runs[0].end == dt(2024, 1, 1, 0, 10)


def test_simulate_rejects_bad_inputs() -> None:
    job = ScheduledJob("j", "* * * * *", 1)
    with pytest.raises(ValueError):
        simulate_runs([job], dt(2024, 1, 1, 1), dt(2024, 1, 1, 1))
    with pytest.raises(TypeError):
        simulate_runs(["not a job"], dt(2024, 1, 1), dt(2024, 1, 2))  # type: ignore[list-item]


def test_scheduled_job_validation() -> None:
    with pytest.raises(ValueError):
        ScheduledJob("j", "* * * * *", 0)
    with pytest.raises(ValueError):
        ScheduledJob("", "* * * * *", 5)
    with pytest.raises(CronParseError):
        ScheduledJob("j", "99 * * * *", 5)


def test_maintenance_window_must_be_positive_length() -> None:
    with pytest.raises(ValueError):
        MaintenanceWindow("w", dt(2024, 1, 1, 2), dt(2024, 1, 1, 2))


# --------------------------------------------------- concurrency peak


def _two_jobs_same_hour() -> list[JobRun]:
    a = ScheduledJob("A", "0 * * * *", 90)
    b = ScheduledJob("B", "0 * * * *", 30)
    return simulate_runs([a, b], dt(2024, 1, 1, 0), dt(2024, 1, 1, 2))


def test_peak_concurrency_detects_overlap_peak() -> None:
    # A00 [00:00,01:30), B00 [00:00,00:30), A01 [01:00,02:30), B01 [01:00,01:30)
    peak = peak_concurrency(_two_jobs_same_hour())
    assert peak == Peak(3, dt(2024, 1, 1, 1, 0), ("A", "A", "B"))


def test_peak_is_not_double_counted_at_handover() -> None:
    # One run ends at 10:00 exactly when the next starts: no overlap.
    runs = [
        JobRun("x", dt(2024, 1, 1, 9), dt(2024, 1, 1, 10)),
        JobRun("y", dt(2024, 1, 1, 10), dt(2024, 1, 1, 11)),
    ]
    assert peak_concurrency(runs).count == 1


def test_peak_of_empty_schedule() -> None:
    assert peak_concurrency([]) == Peak(0, None, ())


# ------------------------------------------------------- collisions


def test_maintenance_collisions_half_open() -> None:
    window = MaintenanceWindow("maint", dt(2024, 1, 1, 0, 30), dt(2024, 1, 1, 1, 15))
    collisions = find_maintenance_collisions(_two_jobs_same_hour(), [window])
    got = [(c.job, c.run_start) for c in collisions]
    # B00 ends at 00:30 exactly when the window starts: not a collision.
    assert got == [
        ("A", dt(2024, 1, 1, 0)),
        ("A", dt(2024, 1, 1, 1)),
        ("B", dt(2024, 1, 1, 1)),
    ]
    assert all(c.window == "maint" for c in collisions)


def test_no_collision_when_window_is_clear() -> None:
    window = MaintenanceWindow("late", dt(2024, 1, 1, 5), dt(2024, 1, 1, 6))
    assert find_maintenance_collisions(_two_jobs_same_hour(), [window]) == []


# ------------------------------------------------------------- gaps


def test_min_gap_violation_reported_with_gap_minutes() -> None:
    runs = simulate_runs(
        [ScheduledJob("B", "0 * * * *", 30)], dt(2024, 1, 1, 0), dt(2024, 1, 1, 2)
    )
    violations = find_min_gap_violations(runs, 45)
    assert len(violations) == 1
    assert violations[0].job == "B"
    assert violations[0].previous_end == dt(2024, 1, 1, 0, 30)
    assert violations[0].next_start == dt(2024, 1, 1, 1, 0)
    assert violations[0].gap_minutes == 30


def test_min_gap_zero_reports_only_overlaps() -> None:
    # Runs of A overlap (01:00 starts before 01:30 ends); B never overlaps itself.
    violations = find_min_gap_violations(_two_jobs_same_hour(), 0)
    assert [(v.job, v.gap_minutes) for v in violations] == [("A", -30)]


def test_min_gap_zero_accepts_back_to_back_runs() -> None:
    runs = simulate_runs(
        [ScheduledJob("B", "0 * * * *", 60)], dt(2024, 1, 1, 0), dt(2024, 1, 1, 3)
    )
    assert find_min_gap_violations(runs, 0) == []


def test_min_gap_rejects_negative() -> None:
    with pytest.raises(ValueError):
        find_min_gap_violations([], -1)


# ---------------------------------------------------------- verify


def test_verify_schedule_reports_all_findings() -> None:
    jobs = [
        ScheduledJob("A", "0 * * * *", 90),
        ScheduledJob("B", "0 * * * *", 30),
    ]
    window = MaintenanceWindow("maint", dt(2024, 1, 1, 0, 30), dt(2024, 1, 1, 1, 15))
    report = verify_schedule(jobs, [window], dt(2024, 1, 1, 0), dt(2024, 1, 1, 2), 15)
    assert len(report.runs) == 4
    assert report.peak.count == 3
    assert len(report.collisions) == 3
    assert [v.job for v in report.gap_violations] == ["A"]
    assert report.ok is False


def test_verify_schedule_ok_when_clean() -> None:
    jobs = [ScheduledJob("nightly", "0 2 * * *", 15)]
    report = verify_schedule(
        jobs, [], dt(2024, 1, 1, 0), dt(2024, 1, 3, 0), min_gap_minutes=60
    )
    assert len(report.runs) == 2
    assert report.peak == Peak(1, dt(2024, 1, 1, 2), ("nightly",))
    assert report.ok is True
