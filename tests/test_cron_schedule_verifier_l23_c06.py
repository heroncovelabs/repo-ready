from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    iter_fire_times,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_c06 import simulate_schedule

UTC = timezone.utc


def utc(*args):
    return datetime(*args, tzinfo=UTC)


# ---------------------------------------------------------------- parsing


def test_star_fields_cover_full_ranges():
    sched = parse_cron("* * * * *")
    assert sched.minutes == frozenset(range(60))
    assert sched.hours == frozenset(range(24))
    assert sched.doms == frozenset(range(1, 32))
    assert sched.months == frozenset(range(1, 13))
    assert sched.dows == frozenset(range(7))
    assert sched.dom_star and sched.dow_star


def test_step_over_full_range():
    assert parse_cron("*/15 * * * *").minutes == frozenset({0, 15, 30, 45})


def test_single_value_step_runs_to_field_maximum():
    assert parse_cron("5/20 * * * *").minutes == frozenset({5, 25, 45})


def test_range_with_step_and_list():
    sched = parse_cron("1-10/3,30 * * * *")
    assert sched.minutes == frozenset({1, 4, 7, 10, 30})


def test_named_months_are_case_insensitive():
    sched = parse_cron("0 0 1 JAN,jun *")
    assert sched.months == frozenset({1, 6})


def test_named_weekday_range():
    assert parse_cron("0 9 * * mon-fri").dows == frozenset({1, 2, 3, 4, 5})


def test_sunday_is_zero_and_seven():
    assert parse_cron("0 0 * * sun").dows == frozenset({0})
    assert parse_cron("0 0 * * 7").dows == frozenset({0})


def test_dow_range_ending_in_seven_wraps_to_sunday():
    assert parse_cron("0 0 * * 5-7").dows == frozenset({0, 5, 6})


def test_dom_star_flag_is_false_when_restricted():
    sched = parse_cron("0 0 13 * fri")
    assert not sched.dom_star
    assert not sched.dow_star


@pytest.mark.parametrize(
    "expr, field, reason_part",
    [
        ("60 * * * *", "minute", "outside 0-59"),
        ("* 24 * * *", "hour", "outside 0-23"),
        ("* * 0 * *", "dom", "outside 1-31"),
        ("* * * 13 *", "month", "outside 1-12"),
        ("* * * * 8", "dow", "outside 0-7"),
        ("5-1 * * * *", "minute", "after end"),
        ("*/0 * * * *", "minute", "step must be a positive integer"),
        ("*/x * * * *", "minute", "step must be a positive integer"),
        ("1/2/3 * * * *", "minute", "more than one step"),
        ("abc * * * *", "minute", "expected a number or a name"),
        ("* * * jen *", "month", "expected a number or a name"),
        ("1,,2 * * * *", "minute", "empty list item"),
        ("1-2-3 * * * *", "minute", "expected a number or a name"),
    ],
)
def test_malformed_fields_raise_structured_errors(expr, field, reason_part):
    with pytest.raises(CronParseError) as info:
        parse_cron(expr)
    assert info.value.field == field
    assert reason_part in info.value.reason


def test_wrong_field_count_is_rejected():
    with pytest.raises(CronParseError) as info:
        parse_cron("1 2 3 4")
    assert info.value.field == "expression"
    with pytest.raises(CronParseError):
        parse_cron("")
    with pytest.raises(CronParseError):
        parse_cron("* * * * * *")


def test_non_string_expression_is_rejected():
    with pytest.raises(CronParseError):
        parse_cron(None)


def test_extra_whitespace_is_tolerated_and_normalised():
    sched = parse_cron("  0   12 * *  1 ")
    assert sched.expression == "0 12 * * 1"


# ---------------------------------------------------------- fire times


def test_next_fire_times_is_strictly_after_start():
    sched = parse_cron("0 0 * * *")
    got = next_fire_times(sched, utc(2024, 1, 1, 0, 0), 2)
    assert got == [utc(2024, 1, 2, 0, 0), utc(2024, 1, 3, 0, 0)]


def test_start_seconds_are_ignored_for_minute_matching():
    sched = parse_cron("30 10 * * *")
    got = next_fire_times(sched, utc(2024, 1, 1, 10, 30, 45), 1)
    assert got == [utc(2024, 1, 2, 10, 30)]


def test_zero_count_returns_empty_list():
    assert next_fire_times(parse_cron("* * * * *"), utc(2024, 1, 1), 0) == []


def test_negative_or_non_integer_count_is_rejected():
    sched = parse_cron("* * * * *")
    with pytest.raises(ValueError):
        next_fire_times(sched, utc(2024, 1, 1), -1)
    with pytest.raises(ValueError):
        next_fire_times(sched, utc(2024, 1, 1), 1.5)


def test_leap_day_schedule_skips_non_leap_years():
    sched = parse_cron("0 12 29 2 *")
    got = next_fire_times(sched, utc(2023, 1, 1), 2)
    assert got == [utc(2024, 2, 29, 12, 0), utc(2028, 2, 29, 12, 0)]


def test_impossible_schedule_yields_nothing():
    assert next_fire_times(parse_cron("0 0 30 2 *"), utc(2024, 1, 1), 3) == []


def test_month_length_is_respected():
    sched = parse_cron("0 0 31 * *")
    got = next_fire_times(sched, utc(2023, 4, 1), 2)
    assert got == [utc(2023, 5, 31), utc(2023, 7, 31)]


def test_named_weekday_fires_on_monday():
    # 2024-01-01 was a Monday.
    sched = parse_cron("0 9 * * mon")
    got = next_fire_times(sched, utc(2024, 1, 1, 0, 0), 2)
    assert got == [utc(2024, 1, 1, 9, 0), utc(2024, 1, 8, 9, 0)]


def test_dom_and_dow_use_union_when_both_restricted():
    # Fridays in Jan 2024: 5, 12, 19, 26. The 13th is a Saturday.
    sched = parse_cron("0 0 13 * fri")
    got = next_fire_times(sched, utc(2024, 1, 1), 5)
    assert got == [
        utc(2024, 1, 5),
        utc(2024, 1, 12),
        utc(2024, 1, 13),
        utc(2024, 1, 19),
        utc(2024, 1, 26),
    ]


def test_dow_restriction_applies_when_dom_is_star():
    sched = parse_cron("0 0 * * sat")
    got = next_fire_times(sched, utc(2024, 1, 1), 2)
    assert got == [utc(2024, 1, 6), utc(2024, 1, 13)]


def test_aware_start_is_converted_to_utc():
    plus_two = timezone(timedelta(hours=2))
    start = datetime(2024, 1, 1, 10, 0, tzinfo=plus_two)  # 08:00 UTC
    got = next_fire_times(parse_cron("0 9 * * *"), start, 1)
    assert got == [utc(2024, 1, 1, 9, 0)]


def test_naive_start_is_taken_as_utc():
    got = next_fire_times(parse_cron("0 9 * * *"), datetime(2024, 1, 1, 8, 0), 1)
    assert got == [utc(2024, 1, 1, 9, 0)]


def test_iter_fire_times_is_lazy_and_ascending():
    gen = iter_fire_times(parse_cron("*/20 * * * *"), utc(2024, 1, 1))
    first_three = [next(gen) for _ in range(3)]
    assert first_three == [
        utc(2024, 1, 1, 0, 20),
        utc(2024, 1, 1, 0, 40),
        utc(2024, 1, 1, 1, 0),
    ]


# ---------------------------------------------------------- simulator


def test_back_to_back_runs_do_not_overlap():
    jobs = [
        {"name": "a", "expression": "0 * * * *", "duration_minutes": 10},
        {"name": "b", "expression": "10 * * * *", "duration_minutes": 5},
    ]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1, 0))
    assert len(report.runs) == 2
    assert report.peak_concurrency == 1
    assert report.peak_time == utc(2024, 1, 1, 0, 0)


def test_concurrency_peak_detected_with_overlap():
    jobs = [
        {"name": "fast", "expression": "*/10 * * * *", "duration_minutes": 15},
        {"name": "slow", "expression": "0 * * * *", "duration_minutes": 5},
    ]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1, 0))
    assert len(report.runs) == 7
    assert report.peak_concurrency == 2
    assert report.peak_time == utc(2024, 1, 1, 0, 0)


def test_three_way_overlap_peak():
    jobs = [
        {"name": "x", "expression": "0 * * * *", "duration_minutes": 30},
        {"name": "y", "expression": "10 * * * *", "duration_minutes": 30},
        {"name": "z", "expression": "20 * * * *", "duration_minutes": 30},
    ]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1, 0))
    assert report.peak_concurrency == 3
    assert report.peak_time == utc(2024, 1, 1, 0, 20)


def test_empty_job_list_gives_empty_report():
    report = simulate_schedule([], utc(2024, 1, 1), utc(2024, 1, 2))
    assert report.runs == ()
    assert report.peak_concurrency == 0
    assert report.peak_time is None
    assert report.window_collisions == ()
    assert report.gap_violations == ()


def test_end_bound_is_exclusive():
    jobs = [{"name": "a", "expression": "0 * * * *"}]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 2, 0))
    assert [run.start for run in report.runs] == [
        utc(2024, 1, 1, 0, 0),
        utc(2024, 1, 1, 1, 0),
    ]


def test_maintenance_window_collision_detected():
    jobs = [{"name": "backup", "expression": "*/30 * * * *", "duration_minutes": 5}]
    windows = [
        {"name": "freeze", "start": utc(2024, 1, 1, 0, 20), "end": utc(2024, 1, 1, 0, 50)}
    ]
    report = simulate_schedule(
        jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1, 0), maintenance_windows=windows
    )
    assert len(report.window_collisions) == 1
    hit = report.window_collisions[0]
    assert hit.window == "freeze"
    assert hit.run.start == utc(2024, 1, 1, 0, 30)
    assert hit.run.end == utc(2024, 1, 1, 0, 35)


def test_run_ending_exactly_at_window_start_does_not_collide():
    jobs = [{"name": "long", "expression": "0 * * * *", "duration_minutes": 20}]
    windows = [
        {"name": "freeze", "start": utc(2024, 1, 1, 0, 20), "end": utc(2024, 1, 1, 0, 50)}
    ]
    report = simulate_schedule(
        jobs, utc(2024, 1, 1), utc(2024, 1, 1, 1, 0), maintenance_windows=windows
    )
    assert report.window_collisions == ()


def test_gap_violations_reported_for_close_starts():
    jobs = [
        {"name": "poll", "expression": "*/5 * * * *", "min_gap_minutes": 7},
    ]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 0, 20))
    assert len(report.gap_violations) == 3
    first = report.gap_violations[0]
    assert first.job == "poll"
    assert first.first == utc(2024, 1, 1, 0, 0)
    assert first.second == utc(2024, 1, 1, 0, 5)
    assert first.gap_minutes == 5
    assert first.min_gap_minutes == 7


def test_gap_exactly_at_minimum_is_not_a_violation():
    jobs = [{"name": "hourly", "expression": "0 * * * *", "min_gap_minutes": 60}]
    report = simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 3, 0))
    assert report.gap_violations == ()


def test_duplicate_job_names_are_rejected():
    jobs = [
        {"name": "a", "expression": "* * * * *"},
        {"name": "a", "expression": "0 * * * *"},
    ]
    with pytest.raises(ValueError):
        simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2))


def test_invalid_job_expression_propagates_parse_error():
    jobs = [{"name": "bad", "expression": "61 * * * *"}]
    with pytest.raises(CronParseError):
        simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2))


def test_zero_duration_is_rejected():
    jobs = [{"name": "a", "expression": "* * * * *", "duration_minutes": 0}]
    with pytest.raises(ValueError):
        simulate_schedule(jobs, utc(2024, 1, 1), utc(2024, 1, 2))


def test_inverted_horizon_is_rejected():
    with pytest.raises(ValueError):
        simulate_schedule([], utc(2024, 1, 2), utc(2024, 1, 1))


def test_inverted_window_is_rejected():
    windows = [{"name": "w", "start": utc(2024, 1, 1, 2), "end": utc(2024, 1, 1, 1)}]
    with pytest.raises(ValueError):
        simulate_schedule([], utc(2024, 1, 1), utc(2024, 1, 2), windows)


def test_blank_job_name_is_rejected():
    with pytest.raises(ValueError):
        simulate_schedule(
            [{"name": "  ", "expression": "* * * * *"}],
            utc(2024, 1, 1),
            utc(2024, 1, 2),
        )
