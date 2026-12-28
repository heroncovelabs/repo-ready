from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d28d_cron_window_137 import (
    MAX_SPAN,
    CronSchedule,
    CronWindowError,
    CronWindowReport,
    OverlapWindow,
    compare_schedules,
    firing_times,
    parse_cron,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


# --- parsing -----------------------------------------------------------------


def test_parse_wildcards_expand_full_ranges():
    schedule = parse_cron("* * * * *")
    assert schedule.minutes == frozenset(range(60))
    assert schedule.hours == frozenset(range(24))
    assert schedule.days_of_month == frozenset(range(1, 32))
    assert schedule.months == frozenset(range(1, 13))
    assert schedule.days_of_week == frozenset(range(7))
    assert not schedule.day_of_month_restricted
    assert not schedule.day_of_week_restricted


def test_parse_lists_ranges_and_steps():
    schedule = parse_cron("0,15-17,*/20 9-17/4 1 6 1-5")
    assert schedule.minutes == frozenset({0, 15, 16, 17, 20, 40})
    assert schedule.hours == frozenset({9, 13, 17})
    assert schedule.days_of_month == frozenset({1})
    assert schedule.months == frozenset({6})
    assert schedule.days_of_week == frozenset({1, 2, 3, 4, 5})
    assert schedule.day_of_month_restricted
    assert schedule.day_of_week_restricted


def test_parse_value_with_step_runs_to_field_maximum():
    assert parse_cron("50/5 * * * *").minutes == frozenset({50, 55})


def test_parse_day_of_week_seven_is_sunday():
    assert parse_cron("0 0 * * 7").days_of_week == frozenset({0})
    assert parse_cron("0 0 * * 0,7").days_of_week == frozenset({0})


def test_parse_boundary_values_accepted():
    schedule = parse_cron("59 23 31 12 7")
    assert schedule.minutes == frozenset({59})
    assert schedule.hours == frozenset({23})
    assert schedule.days_of_month == frozenset({31})
    assert schedule.months == frozenset({12})


def test_parse_normalizes_whitespace():
    assert parse_cron("  0\t12  *  * *\n").expression == "0 12 * * *"


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "   ",
        "* * * *",
        "* * * * * *",
        "60 * * * *",
        "* 24 * * *",
        "* * 0 * *",
        "* * 32 * *",
        "* * * 0 *",
        "* * * 13 *",
        "* * * * 8",
        "*/0 * * * *",
        "5-1 * * * *",
        "1,,2 * * * *",
        "1, * * * *",
        "a * * * *",
        "-1 * * * *",
        "1-2-3 * * * *",
        "*/ * * * *",
        "1/2/3 * * * *",
        "* * * JAN *",
        "* * * * MON",
        "١ * * * *",
        "? * * * *",
    ],
)
def test_parse_rejects_malformed_expressions(expression):
    with pytest.raises(CronWindowError):
        parse_cron(expression)


@pytest.mark.parametrize("value", [None, 5, b"* * * * *", ["*"] * 5])
def test_parse_rejects_non_string(value):
    with pytest.raises(CronWindowError, match="must be a string"):
        parse_cron(value)


def test_error_is_value_error():
    assert issubclass(CronWindowError, ValueError)


# --- matching ----------------------------------------------------------------


def test_matches_ignores_seconds():
    schedule = parse_cron("30 12 * * *")
    assert schedule.matches(utc(2024, 1, 1, 12, 30, 59))
    assert not schedule.matches(utc(2024, 1, 1, 12, 31))


def test_day_fields_or_when_both_restricted():
    schedule = parse_cron("0 0 13 * 5")
    assert schedule.matches_day(date(2024, 9, 13))  # Friday the 13th
    assert schedule.matches_day(date(2024, 9, 6))  # Friday
    assert schedule.matches_day(date(2024, 8, 13))  # Tuesday the 13th
    assert not schedule.matches_day(date(2024, 9, 7))


def test_day_fields_and_when_one_is_wildcard():
    assert parse_cron("0 0 13 * *").matches_day(date(2024, 8, 13))
    assert not parse_cron("0 0 13 * *").matches_day(date(2024, 8, 14))
    assert parse_cron("0 0 * * 0").matches_day(date(2024, 9, 8))
    assert not parse_cron("0 0 * * 0").matches_day(date(2024, 9, 9))


def test_day_fields_starred_step_counts_as_unrestricted():
    schedule = parse_cron("0 0 */2 * 1")
    assert schedule.matches_day(date(2024, 9, 9))  # Monday, odd day
    assert not schedule.matches_day(date(2024, 9, 10))  # Tuesday, even day
    assert not schedule.matches_day(date(2024, 9, 16))  # Monday, even day


def test_month_filter():
    schedule = parse_cron("0 0 1 2 *")
    assert schedule.matches_day(date(2024, 2, 1))
    assert not schedule.matches_day(date(2024, 3, 1))


@pytest.mark.parametrize(
    "moment",
    [
        datetime(2024, 1, 1),
        datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=2))),
        "2024-01-01T00:00:00Z",
    ],
)
def test_matches_requires_utc_datetime(moment):
    with pytest.raises(CronWindowError):
        parse_cron("* * * * *").matches(moment)


# --- firing_times ------------------------------------------------------------


def test_firing_times_half_open_interval():
    times = firing_times("*/15 * * * *", utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 1, 0))
    assert times == (
        utc(2024, 1, 1, 0, 0),
        utc(2024, 1, 1, 0, 15),
        utc(2024, 1, 1, 0, 30),
        utc(2024, 1, 1, 0, 45),
    )


def test_firing_times_rounds_unaligned_start_up():
    times = firing_times("* * * * *", utc(2024, 1, 1, 0, 0, 1), utc(2024, 1, 1, 0, 3))
    assert times == (utc(2024, 1, 1, 0, 1), utc(2024, 1, 1, 0, 2))


def test_firing_times_includes_unaligned_end_minute():
    times = firing_times("* * * * *", utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 1, 30))
    assert times == (utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 0, 1))


def test_firing_times_empty_interval():
    moment = utc(2024, 1, 1)
    assert firing_times("* * * * *", moment, moment) == ()


def test_firing_times_spans_days_in_order():
    times = firing_times("30 23,1 * * *", utc(2024, 1, 1, 12), utc(2024, 1, 3, 2))
    assert times == (
        utc(2024, 1, 1, 23, 30),
        utc(2024, 1, 2, 1, 30),
        utc(2024, 1, 2, 23, 30),
        utc(2024, 1, 3, 1, 30),
    )


def test_firing_times_leap_day():
    times = firing_times("0 0 29 2 *", utc(2024, 1, 1), utc(2024, 12, 31))
    assert times == (utc(2024, 2, 29),)


def test_firing_times_impossible_date_never_fires():
    assert firing_times("0 0 31 4 *", utc(2024, 1, 1), utc(2024, 12, 31)) == ()


def test_firing_times_accepts_parsed_schedule():
    schedule = parse_cron("0 * * * *")
    times = firing_times(schedule, utc(2024, 1, 1), utc(2024, 1, 2))
    assert len(times) == 24


def test_firing_times_full_max_span():
    start = utc(2024, 1, 1)
    times = firing_times("0 0 * * *", start, start + MAX_SPAN)
    assert len(times) == 366
    assert times[-1] == utc(2024, 12, 31)


def test_firing_times_rejects_span_over_limit():
    start = utc(2024, 1, 1)
    with pytest.raises(CronWindowError, match="maximum span"):
        firing_times("* * * * *", start, start + MAX_SPAN + timedelta(minutes=1))


def test_firing_times_rejects_reversed_interval():
    with pytest.raises(CronWindowError, match="earlier"):
        firing_times("* * * * *", utc(2024, 1, 2), utc(2024, 1, 1))


@pytest.mark.parametrize(
    "start, end",
    [
        (datetime(2024, 1, 1), utc(2024, 1, 2)),
        (utc(2024, 1, 1), datetime(2024, 1, 2)),
        (utc(2024, 1, 1), datetime(2024, 1, 2, tzinfo=timezone(timedelta(hours=-5)))),
        ("2024-01-01", utc(2024, 1, 2)),
        (utc(2024, 1, 1), None),
    ],
)
def test_firing_times_rejects_non_utc_bounds(start, end):
    with pytest.raises(CronWindowError):
        firing_times("* * * * *", start, end)


def test_firing_times_rejects_malformed_expression():
    with pytest.raises(CronWindowError):
        firing_times("* * *", utc(2024, 1, 1), utc(2024, 1, 2))


# --- compare_schedules -------------------------------------------------------


def test_compare_counts_and_windows():
    report = compare_schedules(
        "0-10 9 * * *", "5-20 9 * * *", utc(2024, 1, 1), utc(2024, 1, 3)
    )
    assert isinstance(report, CronWindowReport)
    assert report.first_count == 22
    assert report.second_count == 32
    assert report.overlap_count == 12
    assert report.windows == (
        OverlapWindow(utc(2024, 1, 1, 9, 5), utc(2024, 1, 1, 9, 11)),
        OverlapWindow(utc(2024, 1, 2, 9, 5), utc(2024, 1, 2, 9, 11)),
    )
    assert [window.minutes for window in report.windows] == [6, 6]


def test_compare_splits_non_contiguous_overlaps():
    report = compare_schedules(
        "*/10 * * * *", "*/15 * * * *", utc(2024, 1, 1, 0), utc(2024, 1, 1, 2)
    )
    assert report.overlap_count == 4
    assert [window.start for window in report.windows] == [
        utc(2024, 1, 1, 0, 0),
        utc(2024, 1, 1, 0, 30),
        utc(2024, 1, 1, 1, 0),
        utc(2024, 1, 1, 1, 30),
    ]
    assert all(window.minutes == 1 for window in report.windows)


def test_compare_window_crosses_midnight():
    report = compare_schedules(
        "* * * * *", "58,59,0,1 23,0 * * *", utc(2024, 1, 1, 23), utc(2024, 1, 2, 1)
    )
    assert report.windows == (
        OverlapWindow(utc(2024, 1, 1, 23, 0), utc(2024, 1, 1, 23, 2)),
        OverlapWindow(utc(2024, 1, 1, 23, 58), utc(2024, 1, 2, 0, 2)),
        OverlapWindow(utc(2024, 1, 2, 0, 58), utc(2024, 1, 2, 1, 0)),
    )


def test_compare_disjoint_schedules():
    report = compare_schedules(
        "0 * * * *", "30 * * * *", utc(2024, 1, 1), utc(2024, 1, 2)
    )
    assert (report.first_count, report.second_count) == (24, 24)
    assert report.overlap_count == 0
    assert report.windows == ()


def test_compare_identical_schedules_overlap_fully():
    report = compare_schedules(
        "* * * * *", parse_cron("* * * * *"), utc(2024, 1, 1), utc(2024, 1, 1, 1)
    )
    assert report.overlap_count == 60
    assert report.windows == (OverlapWindow(utc(2024, 1, 1), utc(2024, 1, 1, 1)),)


def test_compare_empty_interval():
    moment = utc(2024, 1, 1)
    report = compare_schedules("* * * * *", "* * * * *", moment, moment)
    assert report == CronWindowReport(moment, moment, 0, 0, 0, ())


def test_compare_is_deterministic():
    args = ("*/7 */3 * * 1-5", "*/5 */2 1,15 * *", utc(2024, 3, 1), utc(2024, 4, 1))
    assert compare_schedules(*args) == compare_schedules(*args)


def test_compare_is_symmetric_in_overlap():
    start, end = utc(2024, 3, 1), utc(2024, 3, 8)
    forward = compare_schedules("*/6 * * * *", "*/4 * * * *", start, end)
    backward = compare_schedules("*/4 * * * *", "*/6 * * * *", start, end)
    assert forward.windows == backward.windows
    assert forward.first_count == backward.second_count


def test_compare_validates_both_expressions():
    with pytest.raises(CronWindowError):
        compare_schedules("* * * * *", "61 * * * *", utc(2024, 1, 1), utc(2024, 1, 2))
    with pytest.raises(CronWindowError):
        compare_schedules(None, "* * * * *", utc(2024, 1, 1), utc(2024, 1, 2))


def test_results_are_immutable():
    schedule = parse_cron("* * * * *")
    with pytest.raises(AttributeError):
        schedule.minutes = frozenset()  # type: ignore[misc]
    assert isinstance(schedule, CronSchedule)
