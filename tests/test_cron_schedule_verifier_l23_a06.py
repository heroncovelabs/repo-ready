from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.cron_parser_l23_a06 import (
    CronParseError,
    next_fire_times,
    parse_cron,
)
from repo_ready.schedule_verifier_l23_a06 import (
    ScheduleInputError,
    simulate_schedule,
    verify_schedule,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# ---------------------------------------------------------------- parser


def test_parse_steps_ranges_and_lists():
    spec = parse_cron("*/15 9-17 * * mon-fri")
    assert spec.minutes == frozenset({0, 15, 30, 45})
    assert spec.hours == frozenset(range(9, 18))
    assert spec.doms == frozenset(range(1, 32))
    assert spec.months == frozenset(range(1, 13))
    assert spec.dows == frozenset({1, 2, 3, 4, 5})
    assert spec.dom_star and not spec.dow_star


def test_parse_list_and_range_step():
    spec = parse_cron("5-20/5,59 0,12 1,15 jan-mar/2 *")
    assert spec.minutes == frozenset({5, 10, 15, 20, 59})
    assert spec.hours == frozenset({0, 12})
    assert spec.doms == frozenset({1, 15})
    assert spec.months == frozenset({1, 3})
    assert not spec.dom_star


def test_named_months_and_weekdays_case_insensitive():
    spec = parse_cron("0 0 * DEC SUN,Sat")
    assert spec.months == frozenset({12})
    assert spec.dows == frozenset({0, 6})


def test_dow_seven_is_sunday():
    assert parse_cron("0 0 * * 7").dows == frozenset({0})
    assert parse_cron("0 0 * * 5-7").dows == frozenset({0, 5, 6})


def test_expression_whitespace_is_normalised():
    assert parse_cron("  0   6 * *  1 ").expression == "0 6 * * 1"


@pytest.mark.parametrize(
    "expression, field",
    [
        ("60 * * * *", "minute"),
        ("* 24 * * *", "hour"),
        ("* * 0 * *", "dom"),
        ("* * 32 * *", "dom"),
        ("* * * 13 *", "month"),
        ("* * * * 8", "dow"),
        ("5-1 * * * *", "minute"),
        ("*/0 * * * *", "minute"),
        ("1/0 * * * *", "minute"),
        ("* * * foo *", "month"),
        ("* * * * fun", "dow"),
        ("1-2-3 * * * *", "minute"),
        ("-5 * * * *", "minute"),
        ("a * * * *", "minute"),
        ("+5 * * * *", "minute"),
        ("*/ * * * *", "minute"),
        (",1 * * * *", "minute"),
        ("1,,2 * * * *", "minute"),
    ],
)
def test_invalid_fields_raise_structured_error(expression, field):
    with pytest.raises(CronParseError) as info:
        parse_cron(expression)
    assert info.value.field == field
    assert isinstance(info.value.reason, str) and info.value.reason


@pytest.mark.parametrize("expression", ["", "* * * *", "* * * * * *", "0 0 * * * extra"])
def test_wrong_field_count_raises(expression):
    with pytest.raises(CronParseError) as info:
        parse_cron(expression)
    assert info.value.field == "expression"


def test_non_string_expression_raises():
    with pytest.raises(CronParseError):
        parse_cron(None)  # type: ignore[arg-type]


# ---------------------------------------------------------- fire times


def test_next_fire_times_is_strictly_after():
    fires = next_fire_times("0 * * * *", utc(2024, 1, 1, 0, 0), 2)
    assert fires == [utc(2024, 1, 1, 1, 0), utc(2024, 1, 1, 2, 0)]


def test_next_fire_times_mid_minute_start_rounds_up():
    fires = next_fire_times("30 * * * *", utc(2024, 1, 1, 0, 0, 45), 1)
    assert fires == [utc(2024, 1, 1, 0, 30)]


def test_non_utc_input_is_converted():
    plus_two = timezone(timedelta(hours=2))
    after = datetime(2024, 1, 1, 2, 0, tzinfo=plus_two)  # 00:00 UTC
    assert next_fire_times("0 1 * * *", after, 1) == [utc(2024, 1, 1, 1, 0)]


def test_leap_day_schedule_skips_non_leap_years():
    fires = next_fire_times("0 0 29 2 *", utc(2023, 1, 1), 3)
    assert fires == [
        utc(2024, 2, 29),
        utc(2028, 2, 29),
        utc(2032, 2, 29),
    ]


def test_feb_30_never_fires():
    assert next_fire_times("0 0 30 2 *", utc(2024, 1, 1), 2) == []


def test_month_length_respected_for_thirty_first():
    fires = next_fire_times("0 6 31 * *", utc(2024, 4, 1), 3)
    assert fires == [utc(2024, 5, 31, 6), utc(2024, 7, 31, 6), utc(2024, 8, 31, 6)]


def test_named_weekday_sunday_fires_on_sunday():
    # 2024-01-01 is a Monday, so the first Sunday is 2024-01-07.
    fires = next_fire_times("0 0 * * SUN", utc(2024, 1, 1), 2)
    assert fires == [utc(2024, 1, 7), utc(2024, 1, 14)]


def test_dom_dow_union_semantics():
    # Fridays OR the 13th, at 12:00. Jan 5 and 12 2024 are Fridays; Jan 13 is a Saturday.
    fires = next_fire_times("0 12 13 * fri", utc(2024, 1, 1), 3)
    assert fires == [utc(2024, 1, 5, 12), utc(2024, 1, 12, 12), utc(2024, 1, 13, 12)]


def test_dom_star_uses_dow_only():
    fires = next_fire_times("0 9 * * mon", utc(2024, 1, 1), 2)
    assert fires == [utc(2024, 1, 1, 9), utc(2024, 1, 8, 9)]


def test_next_fire_times_rejects_bad_inputs():
    with pytest.raises(ValueError):
        next_fire_times("0 0 * * *", datetime(2024, 1, 1), 1)
    with pytest.raises(ValueError):
        next_fire_times("0 0 * * *", utc(2024, 1, 1), 0)
    with pytest.raises(CronParseError):
        next_fire_times("99 0 * * *", utc(2024, 1, 1), 1)


# ------------------------------------------------------------ simulator


def job(name, cron, duration=30):
    return {"name": name, "cron": cron, "duration_minutes": duration}


def test_simulate_expands_runs_in_window_end_exclusive():
    runs = simulate_schedule(
        [job("a", "0 * * * *"), job("b", "15 * * * *")],
        utc(2024, 1, 1, 0),
        utc(2024, 1, 1, 2),
    )
    assert [(r.job, r.start) for r in runs] == [
        ("a", utc(2024, 1, 1, 0)),
        ("b", utc(2024, 1, 1, 0, 15)),
        ("a", utc(2024, 1, 1, 1)),
        ("b", utc(2024, 1, 1, 1, 15)),
    ]
    assert runs[0].end == utc(2024, 1, 1, 0, 30)


def test_concurrency_peak_detected_with_first_instant():
    report = verify_schedule(
        [job("a", "0 * * * *"), job("b", "15 * * * *")],
        utc(2024, 1, 1, 0),
        utc(2024, 1, 1, 2),
    )
    assert report.peak.count == 2
    assert report.peak.at == utc(2024, 1, 1, 0, 15)
    assert report.ok


def test_half_open_runs_do_not_count_as_overlap():
    # A runs 00:00-00:30 and B starts exactly at 00:30: no overlap.
    report = verify_schedule(
        [job("a", "0 0 * * *", 30), job("b", "30 0 * * *", 30)],
        utc(2024, 1, 1),
        utc(2024, 1, 2),
    )
    assert report.peak.count == 1


def test_empty_window_has_zero_peak():
    report = verify_schedule(
        [job("yearly", "0 0 1 1 *")],
        utc(2024, 2, 1),
        utc(2024, 3, 1),
    )
    assert report.runs == ()
    assert report.peak.count == 0 and report.peak.at is None


def test_maintenance_collisions_reported_per_run_and_window():
    windows = [
        {"name": "freeze", "start": utc(2024, 1, 1, 0, 20), "end": utc(2024, 1, 1, 0, 25)},
        {"name": "late", "start": utc(2024, 1, 1, 0, 30), "end": utc(2024, 1, 1, 0, 40)},
    ]
    report = verify_schedule(
        [job("a", "0 * * * *"), job("b", "15 * * * *")],
        utc(2024, 1, 1, 0),
        utc(2024, 1, 1, 1),
        windows=windows,
    )
    pairs = sorted((c.job, c.window) for c in report.collisions)
    assert pairs == [("a", "freeze"), ("b", "freeze"), ("b", "late")]
    assert not report.ok


def test_run_touching_window_edge_is_not_a_collision():
    report = verify_schedule(
        [job("a", "0 0 * * *", 30)],
        utc(2024, 1, 1),
        utc(2024, 1, 2),
        windows=[{"name": "after", "start": utc(2024, 1, 1, 0, 30), "end": utc(2024, 1, 1, 1)}],
    )
    assert report.collisions == ()
    assert report.ok


def test_gap_violation_detected_for_same_job():
    report = verify_schedule(
        [job("a", "0 * * * *", 50), job("b", "15 * * * *", 30)],
        utc(2024, 1, 1, 0),
        utc(2024, 1, 1, 2),
        min_gap_minutes=15,
    )
    assert len(report.gap_violations) == 1
    violation = report.gap_violations[0]
    assert violation.job == "a"
    assert violation.first_end == utc(2024, 1, 1, 0, 50)
    assert violation.second_start == utc(2024, 1, 1, 1, 0)
    assert violation.gap_minutes == 10.0


def test_gap_exactly_at_minimum_is_allowed():
    report = verify_schedule(
        [job("a", "0 * * * *", 45)],
        utc(2024, 1, 1, 0),
        utc(2024, 1, 1, 3),
        min_gap_minutes=15,
    )
    assert report.gap_violations == ()


# ------------------------------------------------------- input errors


@pytest.mark.parametrize(
    "bad_job",
    [
        {"name": "", "cron": "0 * * * *", "duration_minutes": 5},
        {"name": "x", "cron": "0 * * * *", "duration_minutes": 0},
        {"name": "x", "cron": "0 * * * *", "duration_minutes": True},
        {"name": "x", "cron": "0 * * * *"},
        {"name": "x", "duration_minutes": 5},
        {"cron": "0 * * * *", "duration_minutes": 5},
    ],
)
def test_malformed_jobs_rejected(bad_job):
    with pytest.raises(ScheduleInputError):
        simulate_schedule([bad_job], utc(2024, 1, 1), utc(2024, 1, 2))


def test_duplicate_job_names_rejected():
    with pytest.raises(ScheduleInputError):
        simulate_schedule(
            [job("a", "0 * * * *"), job("a", "5 * * * *")],
            utc(2024, 1, 1),
            utc(2024, 1, 2),
        )


def test_invalid_cron_in_job_raises_parse_error():
    with pytest.raises(CronParseError):
        simulate_schedule([job("a", "0 * * *")], utc(2024, 1, 1), utc(2024, 1, 2))


def test_naive_datetime_rejected():
    with pytest.raises(ScheduleInputError):
        simulate_schedule([job("a", "0 * * * *")], datetime(2024, 1, 1), utc(2024, 1, 2))


def test_empty_or_reversed_window_rejected():
    with pytest.raises(ScheduleInputError):
        simulate_schedule([job("a", "0 * * * *")], utc(2024, 1, 2), utc(2024, 1, 2))
    with pytest.raises(ScheduleInputError):
        verify_schedule(
            [job("a", "0 * * * *")],
            utc(2024, 1, 1),
            utc(2024, 1, 2),
            windows=[{"name": "w", "start": utc(2024, 1, 1, 5), "end": utc(2024, 1, 1, 4)}],
        )


def test_negative_min_gap_rejected():
    with pytest.raises(ScheduleInputError):
        verify_schedule([], utc(2024, 1, 1), utc(2024, 1, 2), min_gap_minutes=-1)
