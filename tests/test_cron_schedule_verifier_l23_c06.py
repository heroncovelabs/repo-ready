from datetime import datetime, timezone

import pytest

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
    parse_field,
)
from repo_ready.schedule_verifier_l23_c06 import (
    Job,
    MaintenanceWindow,
    simulate_schedule,
)


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


# ---------- parser ----------

def test_star_and_step_minutes():
    expr = parse_cron("*/15 * * * *")
    assert expr.minute.values == frozenset({0, 15, 30, 45})
    assert expr.hour.values == frozenset(range(24))
    assert expr.minute.is_wildcard is True


def test_list_and_range_combined():
    expr = parse_cron("1,5-7,10/20 * * * *")
    assert expr.minute.values == frozenset({1, 5, 6, 7, 10, 30, 50})


def test_named_months_and_weekdays():
    expr = parse_cron("0 9 * JAN,jun mon-fri")
    assert expr.month.values == frozenset({1, 6})
    assert expr.day_of_week.values == frozenset({1, 2, 3, 4, 5})


def test_dow_seven_is_sunday():
    expr = parse_cron("0 0 * * 7")
    assert expr.day_of_week.values == frozenset({0})
    assert parse_cron("0 0 * * sun").day_of_week.values == frozenset({0})


def test_range_with_step_on_dow():
    expr = parse_cron("0 0 * * 0-6/2")
    assert expr.day_of_week.values == frozenset({0, 2, 4, 6})


@pytest.mark.parametrize(
    "expr, field",
    [
        ("60 * * * *", "minute"),
        ("* 24 * * *", "hour"),
        ("* * 0 * *", "day-of-month"),
        ("* * 32 * *", "day-of-month"),
        ("* * * 13 *", "month"),
        ("* * * * 8", "day-of-week"),
        ("5-1 * * * *", "minute"),
        ("*/0 * * * *", "minute"),
        ("*/-2 * * * *", "minute"),
        ("a * * * *", "minute"),
        ("* * * foo *", "month"),
        ("1-2-3 * * * *", "minute"),
        ("1,,2 * * * *", "minute"),
        ("1/x * * * *", "minute"),
    ],
)
def test_invalid_fields_raise_structured_errors(expr, field):
    with pytest.raises(CronParseError) as info:
        parse_cron(expr)
    assert info.value.field == field
    assert info.value.reason


def test_wrong_field_count_rejected():
    with pytest.raises(CronParseError) as info:
        parse_cron("* * * *")
    assert info.value.field == "expression"


def test_empty_expression_rejected():
    with pytest.raises(CronParseError):
        parse_cron("   ")


def test_parse_field_error_carries_token():
    with pytest.raises(CronParseError) as info:
        parse_field("minute", "70", 0, 59)
    assert info.value.token == "70"


# ---------- fire-time iteration ----------

def test_next_fire_times_every_fifteen_minutes():
    got = next_fire_times("*/15 * * * *", utc(2024, 1, 1, 0, 10), 3)
    assert got == [utc(2024, 1, 1, 0, 15), utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 0, 45)]


def test_start_is_exclusive():
    got = next_fire_times("0 0 * * *", utc(2024, 1, 1, 0, 0), 1)
    assert got == [utc(2024, 1, 2, 0, 0)]


def test_leap_day_schedule_skips_non_leap_years():
    got = next_fire_times("0 0 29 2 *", utc(2023, 1, 1), 2)
    assert got == [utc(2024, 2, 29, 0, 0), utc(2028, 2, 29, 0, 0)]


def test_impossible_date_yields_nothing():
    assert next_fire_times("0 0 30 2 *", utc(2024, 1, 1), 5) == []


def test_named_weekday_friday_from_monday():
    got = next_fire_times("0 12 * * fri", utc(2024, 1, 1), 2)
    assert got == [utc(2024, 1, 5, 12, 0), utc(2024, 1, 12, 12, 0)]


def test_dom_dow_union_semantics():
    # Fridays OR the 13th: Jan 5, Jan 12, Jan 13 2024.
    got = next_fire_times("0 0 13 * fri", utc(2024, 1, 1), 3)
    assert got == [utc(2024, 1, 5), utc(2024, 1, 12), utc(2024, 1, 13)]


def test_wildcard_dow_means_dom_only():
    got = next_fire_times("0 0 13 * *", utc(2024, 1, 1), 1)
    assert got == [utc(2024, 1, 13)]


def test_month_length_end_of_february_non_leap():
    got = next_fire_times("0 0 31 * *", utc(2023, 1, 30), 2)
    assert got == [utc(2023, 1, 31), utc(2023, 3, 31)]


def test_naive_start_treated_as_utc_and_seconds_truncated():
    got = next_fire_times("30 6 * * *", datetime(2024, 5, 5, 6, 30, 45), 1)
    assert got == [utc(2024, 5, 6, 6, 30)]


def test_iter_is_ascending_and_count_zero_empty():
    fires = list(zip(range(3), iter_fire_times("0 * * * *", utc(2024, 1, 1))))
    assert [f[1] for f in fires] == [
        utc(2024, 1, 1, 1), utc(2024, 1, 1, 2), utc(2024, 1, 1, 3)
    ]
    assert next_fire_times("0 * * * *", utc(2024, 1, 1), 0) == []


def test_negative_count_rejected():
    with pytest.raises(ValueError):
        next_fire_times("0 * * * *", utc(2024, 1, 1), -1)


# ---------- simulator ----------

def test_concurrency_peak_detected_with_time():
    jobs = [
        Job("a", "0 * * * *", 30),
        Job("b", "0 * * * *", 30),
        Job("c", "30 * * * *", 10),
    ]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3))
    assert report.peak_concurrency == 2
    assert report.peak_time == utc(2024, 1, 1, 0, 0)
    assert len(report.occurrences) == 9


def test_back_to_back_runs_do_not_stack():
    jobs = [Job("hourly", "0 * * * *", 60)]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 5))
    assert report.peak_concurrency == 1


def test_empty_job_list_has_no_peak():
    report = simulate_schedule([], utc(2024, 1, 1), utc(2024, 1, 2))
    assert report.peak_concurrency == 0
    assert report.peak_time is None
    assert report.ok is True


def test_leap_day_schedule_in_simulation():
    jobs = [Job("leap", "0 0 29 2 *", 5)]
    report = simulate_schedule(jobs, utc(2024, 2, 1), utc(2024, 3, 1))
    assert [o.start for o in report.occurrences] == [utc(2024, 2, 29)]
    assert report.occurrences[0].end == utc(2024, 2, 29, 0, 5)


def test_maintenance_collision_detected():
    jobs = [Job("backup", "0 * * * *", 30)]
    windows = [MaintenanceWindow("patch", utc(2024, 1, 1, 0, 15), utc(2024, 1, 1, 0, 45))]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2), windows)
    assert len(report.collisions) == 1
    collision = report.collisions[0]
    assert collision.job == "backup"
    assert collision.window == "patch"
    assert collision.start == utc(2024, 1, 1, 0, 0)
    assert report.ok is False


def test_window_touching_run_is_not_a_collision():
    jobs = [Job("backup", "0 * * * *", 30)]
    windows = [MaintenanceWindow("late", utc(2024, 1, 1, 0, 30), utc(2024, 1, 1, 1, 0))]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2), windows)
    assert report.collisions == ()
    assert report.ok is True


def test_minimum_gap_violation_reported():
    jobs = [Job("etl", "0 * * * *", 50)]
    report = simulate_schedule(
        jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2), min_gap_minutes=15
    )
    assert len(report.gap_violations) == 1
    gap = report.gap_violations[0]
    assert gap.job == "etl"
    assert gap.previous_end == utc(2024, 1, 1, 0, 50)
    assert gap.next_start == utc(2024, 1, 1, 1, 0)
    assert gap.gap_minutes == 10


def test_gap_exactly_at_minimum_is_fine():
    jobs = [Job("etl", "0 * * * *", 45)]
    report = simulate_schedule(
        jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3), min_gap_minutes=15
    )
    assert report.gap_violations == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"jobs": [Job("x", "0 * * * *", 0)]},
        {"jobs": [Job("", "0 * * * *", 5)]},
        {"jobs": [Job("x", "99 * * * *", 5)]},
        {"jobs": [Job("x", "0 * * * *", 5), Job("x", "0 * * * *", 5)]},
        {"jobs": [], "min_gap_minutes": -1},
    ],
)
def test_invalid_simulation_inputs_rejected(kwargs):
    args = {"horizon_start": utc(2024, 1, 1), "horizon_end": utc(2024, 1, 2)}
    args.update(kwargs)
    with pytest.raises((ValueError, CronParseError)):
        simulate_schedule(**args)


def test_horizon_end_must_follow_start():
    with pytest.raises(ValueError):
        simulate_schedule([], utc(2024, 1, 2), utc(2024, 1, 1))


def test_window_must_have_positive_length():
    windows = [MaintenanceWindow("bad", utc(2024, 1, 1, 1), utc(2024, 1, 1, 1))]
    with pytest.raises(ValueError):
        simulate_schedule([], utc(2024, 1, 1), utc(2024, 1, 2), windows)
