from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28d_cron_window_127 import (
    MAX_SPAN,
    CronSchedule,
    OverlapWindow,
    compare_cron_window,
    firing_times,
    parse_cron,
)

UTC = timezone.utc


def at(day: int, hour: int = 0, minute: int = 0, month: int = 1) -> datetime:
    # January 2024: the 1st is a Monday.
    return datetime(2024, month, day, hour, minute, tzinfo=UTC)


# --- parse_cron -------------------------------------------------------------


def test_parse_wildcards():
    schedule = parse_cron("* * * * *")
    assert schedule.minutes == frozenset(range(60))
    assert schedule.hours == frozenset(range(24))
    assert schedule.days_of_month == frozenset(range(1, 32))
    assert schedule.months == frozenset(range(1, 13))
    assert schedule.days_of_week == frozenset(range(7))
    assert not schedule.dom_restricted
    assert not schedule.dow_restricted


def test_parse_lists_ranges_and_steps():
    schedule = parse_cron("*/15 9-17/4 1,15 1-3 1-5")
    assert schedule.minutes == {0, 15, 30, 45}
    assert schedule.hours == {9, 13, 17}
    assert schedule.days_of_month == {1, 15}
    assert schedule.months == {1, 2, 3}
    assert schedule.days_of_week == {1, 2, 3, 4, 5}
    assert schedule.dom_restricted and schedule.dow_restricted


def test_parse_start_with_step_runs_to_field_maximum():
    assert parse_cron("50/5 * * * *").minutes == {50, 55}


def test_parse_sunday_as_seven_is_normalised():
    assert parse_cron("0 0 * * 7").days_of_week == {0}
    assert parse_cron("0 0 * * 5-7").days_of_week == {0, 5, 6}


def test_parse_normalises_whitespace_in_expression():
    assert parse_cron("  0   12 * *\t* ").expression == "0 12 * * *"


def test_parse_boundary_values():
    schedule = parse_cron("0,59 0,23 1,31 1,12 0,7")
    assert schedule.minutes == {0, 59}
    assert schedule.hours == {0, 23}
    assert schedule.days_of_month == {1, 31}
    assert schedule.months == {1, 12}
    assert schedule.days_of_week == {0}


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
        "-1 * * * *",
        "a * * * *",
        "* * * JAN *",
        "* * * * MON",
        "@daily * * * *",
        "5-1 * * * *",
        "*/0 * * * *",
        "*/61 * * * *",
        "1,,2 * * * *",
        "1, * * * *",
        "1-2-3 * * * *",
        "1- * * * *",
        "*/ * * * *",
        "*/5/2 * * * *",
        "** * * * *",
        "² * * * *",
    ],
)
def test_parse_rejects_malformed_expressions(expression):
    with pytest.raises(ValueError):
        parse_cron(expression)


@pytest.mark.parametrize("expression", [None, 5, ["*"] * 5, b"* * * * *"])
def test_parse_rejects_non_string(expression):
    with pytest.raises(TypeError):
        parse_cron(expression)


# --- firing_times -----------------------------------------------------------


def test_firing_times_are_ordered_and_half_open():
    times = firing_times(parse_cron("*/30 * * * *"), at(1, 0), at(1, 2))
    assert times == (at(1, 0), at(1, 0, 30), at(1, 1), at(1, 1, 30))


def test_firing_times_exclude_end_and_include_start():
    schedule = parse_cron("0 * * * *")
    assert firing_times(schedule, at(1, 1), at(1, 2)) == (at(1, 1),)


def test_firing_times_with_unaligned_start_skip_past_minute():
    start = at(1, 0, 0) + timedelta(seconds=1)
    times = firing_times(parse_cron("* * * * *"), start, at(1, 0, 3))
    assert times == (at(1, 0, 1), at(1, 0, 2))


def test_firing_times_empty_interval():
    assert firing_times(parse_cron("* * * * *"), at(1), at(1)) == ()


def test_firing_times_weekday_filter():
    # Monday 1 Jan through Sunday 7 Jan 2024.
    times = firing_times(parse_cron("0 9 * * 1-5"), at(1), at(8))
    assert [t.day for t in times] == [1, 2, 3, 4, 5]


def test_firing_times_sunday_both_spellings():
    week = (at(1), at(8))
    assert firing_times(parse_cron("0 0 * * 0"), *week) == (at(7),)
    assert firing_times(parse_cron("0 0 * * 7"), *week) == (at(7),)


def test_firing_times_dom_or_dow_when_both_restricted():
    # Day 3 (Wednesday) or any Saturday (6, 13) in the first half of January.
    times = firing_times(parse_cron("0 0 3 * 6"), at(1), at(15))
    assert [t.day for t in times] == [3, 6, 13]


def test_firing_times_dom_and_dow_when_dow_is_wildcard():
    times = firing_times(parse_cron("0 0 3 * *"), at(1), at(15))
    assert [t.day for t in times] == [3]


def test_firing_times_impossible_date_never_fires():
    start = datetime(2024, 1, 1, tzinfo=UTC)
    assert firing_times(parse_cron("0 0 30 2 *"), start, start + MAX_SPAN) == ()


def test_firing_times_leap_day():
    start = datetime(2024, 1, 1, tzinfo=UTC)
    times = firing_times(parse_cron("0 12 29 2 *"), start, start + MAX_SPAN)
    assert times == (datetime(2024, 2, 29, 12, tzinfo=UTC),)


def test_firing_times_accepts_maximum_span():
    start = datetime(2024, 1, 1, tzinfo=UTC)
    times = firing_times(parse_cron("0 0 1 * *"), start, start + MAX_SPAN)
    assert len(times) == 12


def test_firing_times_converts_zero_offset_timezone_to_utc():
    zero = timezone(timedelta(0), "Z0")
    start = datetime(2024, 1, 1, tzinfo=zero)
    times = firing_times(parse_cron("0 0 * * *"), start, start + timedelta(days=2))
    assert times == (at(1), at(2))
    assert all(t.tzinfo is UTC for t in times)


def test_firing_times_rejects_naive_datetimes():
    with pytest.raises(ValueError):
        firing_times(parse_cron("* * * * *"), datetime(2024, 1, 1), at(2))
    with pytest.raises(ValueError):
        firing_times(parse_cron("* * * * *"), at(1), datetime(2024, 1, 2))


def test_firing_times_rejects_non_utc_offset():
    plus_one = timezone(timedelta(hours=1))
    with pytest.raises(ValueError):
        firing_times(parse_cron("* * * * *"), datetime(2024, 1, 1, tzinfo=plus_one), at(2))


def test_firing_times_rejects_reversed_interval():
    with pytest.raises(ValueError):
        firing_times(parse_cron("* * * * *"), at(2), at(1))


def test_firing_times_rejects_interval_longer_than_max_span():
    start = at(1)
    with pytest.raises(ValueError):
        firing_times(parse_cron("* * * * *"), start, start + MAX_SPAN + timedelta(minutes=1))


@pytest.mark.parametrize("bad", ["2024-01-01", None, 0])
def test_firing_times_rejects_non_datetime_bounds(bad):
    with pytest.raises(TypeError):
        firing_times(parse_cron("* * * * *"), bad, at(2))
    with pytest.raises(TypeError):
        firing_times(parse_cron("* * * * *"), at(1), bad)


def test_firing_times_rejects_non_schedule():
    with pytest.raises(TypeError):
        firing_times("* * * * *", at(1), at(2))


# --- compare_cron_window ----------------------------------------------------


def test_compare_counts_and_overlap():
    report = compare_cron_window("*/10 * * * *", "*/15 * * * *", at(1, 0), at(1, 2))
    assert report.first_count == 12
    assert report.second_count == 8
    assert report.overlap_count == 4
    assert report.windows == tuple(
        OverlapWindow(t, t + timedelta(minutes=1), 1)
        for t in (at(1, 0), at(1, 0, 30), at(1, 1), at(1, 1, 30))
    )
    assert (report.start, report.end) == (at(1, 0), at(1, 2))


def test_compare_merges_consecutive_minutes_into_windows():
    report = compare_cron_window("0-4 * * * *", "2-7 * * * *", at(1, 0), at(1, 2))
    assert report.overlap_count == 6
    assert report.windows == (
        OverlapWindow(at(1, 0, 2), at(1, 0, 5), 3),
        OverlapWindow(at(1, 1, 2), at(1, 1, 5), 3),
    )


def test_compare_window_spans_midnight():
    report = compare_cron_window("* 23,0 * * *", "58,59,0,1 * * * *", at(1, 23), at(2, 0, 30))
    assert report.windows == (
        OverlapWindow(at(1, 23, 0), at(1, 23, 2), 2),
        OverlapWindow(at(1, 23, 58), at(2, 0, 2), 4),
    )


def test_compare_identical_schedules_overlap_completely():
    report = compare_cron_window("0 * * * *", "0 * * * *", at(1), at(2))
    assert report.first_count == report.second_count == report.overlap_count == 24
    assert len(report.windows) == 24


def test_compare_disjoint_schedules():
    report = compare_cron_window("0 * * * *", "30 * * * *", at(1), at(2))
    assert (report.first_count, report.second_count) == (24, 24)
    assert report.overlap_count == 0
    assert report.windows == ()


def test_compare_empty_interval():
    report = compare_cron_window("* * * * *", "* * * * *", at(1), at(1))
    assert (report.first_count, report.second_count, report.overlap_count) == (0, 0, 0)
    assert report.windows == ()


def test_compare_accepts_parsed_schedules():
    first = parse_cron("0 9 * * 1-5")
    report = compare_cron_window(first, "0 9 * * 0,6", at(1), at(8))
    assert (report.first_count, report.second_count, report.overlap_count) == (5, 2, 0)
    assert isinstance(first, CronSchedule)


def test_compare_is_deterministic():
    args = ("*/7 */3 * * *", "*/5 */2 * * *", at(1), at(3))
    assert compare_cron_window(*args) == compare_cron_window(*args)
    windows = compare_cron_window(*args).windows
    assert list(windows) == sorted(windows, key=lambda w: w.start)


@pytest.mark.parametrize(
    "first, second",
    [("", "* * * * *"), ("* * * * *", "61 * * * *"), ("* * *", "* * * * *")],
)
def test_compare_rejects_malformed_expressions(first, second):
    with pytest.raises(ValueError):
        compare_cron_window(first, second, at(1), at(2))


def test_compare_rejects_non_string_expression():
    with pytest.raises(TypeError):
        compare_cron_window(None, "* * * * *", at(1), at(2))


def test_compare_rejects_bad_interval():
    with pytest.raises(ValueError):
        compare_cron_window("* * * * *", "* * * * *", at(2), at(1))
