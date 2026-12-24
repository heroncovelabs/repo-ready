from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.cron_parser_l23_d06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_d06 import (
    Job,
    MaintenanceWindow,
    simulate,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# parsing


def test_wildcards_expand_to_full_ranges() -> None:
    cron = parse_cron("* * * * *")
    assert cron.minutes == frozenset(range(60))
    assert cron.hours == frozenset(range(24))
    assert cron.days_of_month == frozenset(range(1, 32))
    assert cron.months == frozenset(range(1, 13))
    assert cron.days_of_week == frozenset(range(7))
    assert not cron.dom_restricted and not cron.dow_restricted


def test_ranges_steps_and_lists() -> None:
    cron = parse_cron("*/15 9-17/4 1,15,20-22 */6 1-5")
    assert cron.minutes == {0, 15, 30, 45}
    assert cron.hours == {9, 13, 17}
    assert cron.days_of_month == {1, 15, 20, 21, 22}
    assert cron.months == {1, 7}
    assert cron.days_of_week == {1, 2, 3, 4, 5}


def test_start_with_step_runs_to_field_maximum() -> None:
    assert parse_cron("50/5 * * * *").minutes == {50, 55}


def test_named_months_and_weekdays_are_case_insensitive() -> None:
    cron = parse_cron("0 0 * jan,Mar-MAY mon-Fri")
    assert cron.months == {1, 3, 4, 5}
    assert cron.days_of_week == {1, 2, 3, 4, 5}


def test_weekday_seven_is_sunday() -> None:
    assert parse_cron("0 0 * * 7").days_of_week == {0}
    assert parse_cron("0 0 * * 5-7").days_of_week == {5, 6, 0}


@pytest.mark.parametrize(
    ("expression", "field", "reason_fragment"),
    [
        ("* * * *", "expression", "expected 5 fields"),
        ("* * * * * *", "expression", "expected 5 fields"),
        ("60 * * * *", "minute", "outside 0-59"),
        ("* 24 * * *", "hour", "outside 0-23"),
        ("* * 0 * *", "day_of_month", "outside 1-31"),
        ("* * * 13 *", "month", "outside 1-12"),
        ("* * * * 8", "day_of_week", "outside 0-7"),
        ("30-10 * * * *", "minute", "exceeds end"),
        ("* * * DEC-JAN *", "month", "exceeds end"),
        ("*/0 * * * *", "minute", "step must be positive"),
        ("* 1-5/0 * * *", "hour", "step must be positive"),
        ("*/x * * * *", "minute", "invalid step"),
        ("1,,2 * * * *", "minute", "empty list item"),
        ("-5 * * * *", "minute", "invalid value"),
        ("1-2-3 * * * *", "minute", "invalid value"),
        ("* * * * FUNDAY", "day_of_week", "invalid value"),
        ("* * * MON *", "month", "invalid value"),
        ("* * 30 2 *", "day_of_month", "no selected month"),
    ],
)
def test_invalid_syntax_raises_structured_error(
    expression: str, field: str, reason_fragment: str
) -> None:
    with pytest.raises(CronParseError) as excinfo:
        parse_cron(expression)
    assert excinfo.value.field == field
    assert reason_fragment in excinfo.value.reason
    assert isinstance(excinfo.value, ValueError)


# fire-time iteration


def test_next_fire_times_are_strictly_after_start() -> None:
    times = next_fire_times("*/20 * * * *", utc(2024, 1, 1, 0, 0), 3)
    assert times == [utc(2024, 1, 1, 0, 20), utc(2024, 1, 1, 0, 40), utc(2024, 1, 1, 1, 0)]


def test_seconds_are_truncated_and_naive_input_is_utc() -> None:
    times = next_fire_times("* * * * *", datetime(2024, 1, 1, 0, 0, 30), 1)
    assert times == [utc(2024, 1, 1, 0, 1)]


def test_aware_input_is_converted_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    times = next_fire_times("0 * * * *", datetime(2024, 1, 1, 2, 30, tzinfo=plus_two), 1)
    assert times == [utc(2024, 1, 1, 1, 0)]


def test_leap_day_schedule_skips_to_next_leap_year() -> None:
    times = next_fire_times("0 12 29 2 *", utc(2023, 1, 1), 3)
    assert times == [utc(2024, 2, 29, 12), utc(2028, 2, 29, 12), utc(2032, 2, 29, 12)]


def test_leap_day_skips_century_non_leap_year() -> None:
    times = next_fire_times("0 0 29 FEB *", utc(2096, 3, 1), 1)
    assert times == [utc(2104, 2, 29)]


def test_day_31_skips_short_months() -> None:
    times = next_fire_times("0 0 31 * *", utc(2024, 1, 31), 3)
    assert times == [utc(2024, 3, 31), utc(2024, 5, 31), utc(2024, 7, 31)]


def test_named_weekdays_select_matching_days() -> None:
    # 2024-01-01 was a Monday.
    times = next_fire_times("30 9 * * MON,WED,FRI", utc(2024, 1, 1), 4)
    assert times == [
        utc(2024, 1, 1, 9, 30),
        utc(2024, 1, 3, 9, 30),
        utc(2024, 1, 5, 9, 30),
        utc(2024, 1, 8, 9, 30),
    ]


def test_restricted_dom_and_dow_use_union_semantics() -> None:
    # The 13th of the month OR any Friday.
    times = next_fire_times("0 0 13 * FRI", utc(2024, 9, 1), 4)
    assert times == [utc(2024, 9, 6), utc(2024, 9, 13), utc(2024, 9, 20), utc(2024, 9, 27)]


def test_wildcard_dow_uses_intersection_semantics() -> None:
    times = next_fire_times("0 0 13 * *", utc(2024, 9, 1), 2)
    assert times == [utc(2024, 9, 13), utc(2024, 10, 13)]


def test_stepped_wildcard_dom_is_unrestricted() -> None:
    # "*/10" starts with "*", so the weekday filter intersects with it.
    times = next_fire_times("0 0 */10 * MON", utc(2023, 12, 31), 2)
    assert times == [utc(2024, 1, 1), utc(2024, 3, 11)]


def test_iteration_crosses_year_boundary() -> None:
    times = next_fire_times("59 23 31 DEC *", utc(2024, 12, 31, 23, 59), 1)
    assert times == [utc(2025, 12, 31, 23, 59)]


def test_iteration_is_deterministic() -> None:
    start = utc(2024, 2, 28, 22, 0)
    assert next_fire_times("*/7 */5 * * *", start, 50) == next_fire_times(
        parse_cron("*/7 */5 * * *"), start, 50
    )


def test_zero_count_returns_empty_and_negative_rejected() -> None:
    assert next_fire_times("* * * * *", utc(2024, 1, 1), 0) == []
    with pytest.raises(ValueError):
        next_fire_times("* * * * *", utc(2024, 1, 1), -1)


# simulation


def test_runs_cover_half_open_simulation_range() -> None:
    report = simulate(
        [Job("tick", "0 * * * *", timedelta(minutes=5))], utc(2024, 1, 1, 0), utc(2024, 1, 1, 3)
    )
    assert [run.start for run in report.runs] == [
        utc(2024, 1, 1, 0),
        utc(2024, 1, 1, 1),
        utc(2024, 1, 1, 2),
    ]
    assert report.ok


def test_concurrency_peak_detection() -> None:
    jobs = [
        Job("backup", "0 2 * * *", timedelta(hours=2)),
        Job("reindex", "30 2 * * *", timedelta(minutes=45)),
        Job("report", "0 3 * * *", timedelta(minutes=10)),
        Job("cleanup", "0 5 * * *", timedelta(minutes=10)),
    ]
    report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), max_concurrency=2)
    assert report.peak.count == 3
    assert report.peak.at == utc(2024, 1, 1, 3)
    assert report.peak.jobs == ("backup", "reindex", "report")
    assert report.concurrency_exceeded
    assert not report.ok


def test_back_to_back_runs_do_not_overlap() -> None:
    jobs = [
        Job("a", "0 * * * *", timedelta(minutes=30)),
        Job("b", "30 * * * *", timedelta(minutes=30)),
    ]
    report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 1, 6), max_concurrency=1)
    assert report.peak.count == 1
    assert report.peak.at == utc(2024, 1, 1)
    assert report.ok


def test_self_overlapping_job_counts_towards_peak() -> None:
    report = simulate(
        [Job("slow", "*/10 * * * *", timedelta(minutes=25))], utc(2024, 1, 1), utc(2024, 1, 1, 1)
    )
    assert report.peak.count == 3
    assert report.peak.jobs == ("slow", "slow", "slow")


def test_empty_simulation_has_zero_peak() -> None:
    report = simulate(
        [Job("yearly", "0 0 1 1 *", timedelta(minutes=1))], utc(2024, 6, 1), utc(2024, 7, 1)
    )
    assert report.runs == ()
    assert report.peak.count == 0 and report.peak.at is None


def test_maintenance_window_collisions() -> None:
    jobs = [
        Job("backup", "0 1 * * *", timedelta(hours=2)),
        Job("sync", "0 4 * * *", timedelta(minutes=30)),
        Job("ping", "0 5 * * *", timedelta(minutes=5)),
    ]
    window = MaintenanceWindow("db-upgrade", utc(2024, 1, 1, 2, 30), utc(2024, 1, 1, 5))
    report = simulate(jobs, utc(2024, 1, 1), utc(2024, 1, 2), windows=[window])
    assert [(c.job, c.window, c.run_start) for c in report.collisions] == [
        ("backup", "db-upgrade", utc(2024, 1, 1, 1)),
        ("sync", "db-upgrade", utc(2024, 1, 1, 4)),
    ]
    assert not report.ok


def test_run_ending_at_window_start_does_not_collide() -> None:
    window = MaintenanceWindow("patch", utc(2024, 1, 1, 1), utc(2024, 1, 1, 2))
    report = simulate(
        [Job("job", "0 0 * * *", timedelta(hours=1))],
        utc(2024, 1, 1),
        utc(2024, 1, 2),
        windows=[window],
    )
    assert report.collisions == ()


def test_maintenance_collision_on_leap_day_schedule() -> None:
    window = MaintenanceWindow("leap", utc(2024, 2, 29), utc(2024, 3, 1))
    report = simulate(
        [Job("leap-job", "15 6 29 FEB *", timedelta(minutes=5))],
        utc(2023, 1, 1),
        utc(2025, 1, 1),
        windows=[window],
    )
    assert [run.start for run in report.runs] == [utc(2024, 2, 29, 6, 15)]
    assert len(report.collisions) == 1


def test_minimum_gap_violations() -> None:
    job = Job("etl", "0,20 * * * *", timedelta(minutes=15), min_gap=timedelta(minutes=10))
    report = simulate([job], utc(2024, 1, 1, 0), utc(2024, 1, 1, 2))
    # Runs at :00 and :20 leave a 5 minute gap; :20 to the next :00 leaves 25.
    assert [(v.previous_start, v.start, v.gap) for v in report.gap_violations] == [
        (utc(2024, 1, 1, 0), utc(2024, 1, 1, 0, 20), timedelta(minutes=5)),
        (utc(2024, 1, 1, 1), utc(2024, 1, 1, 1, 20), timedelta(minutes=5)),
    ]
    assert not report.ok


def test_self_overlap_reports_negative_gap() -> None:
    job = Job("slow", "*/10 * * * *", timedelta(minutes=15), min_gap=timedelta(0))
    report = simulate([job], utc(2024, 1, 1), utc(2024, 1, 1, 0, 30))
    assert [v.gap for v in report.gap_violations] == [timedelta(minutes=-5)] * 2


def test_invalid_simulation_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        Job("bad", "* * * * *", timedelta(0))
    with pytest.raises(ValueError):
        MaintenanceWindow("bad", utc(2024, 1, 2), utc(2024, 1, 1))
    with pytest.raises(ValueError):
        simulate([], utc(2024, 1, 2), utc(2024, 1, 1))
    job = Job("dup", "* * * * *", timedelta(minutes=1))
    with pytest.raises(ValueError):
        simulate([job, job], utc(2024, 1, 1), utc(2024, 1, 2))
    with pytest.raises(CronParseError):
        simulate([Job("typo", "* * * *", timedelta(minutes=1))], utc(2024, 1, 1), utc(2024, 1, 2))
