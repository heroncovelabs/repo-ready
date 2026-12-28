from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28d_cron_window_077 import (
    MAX_INTERVAL,
    CronWindowError,
    OverlapWindow,
    compare_schedules,
    firing_times,
    matches,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# --- parsing -----------------------------------------------------------------


def test_parse_wildcards_cover_full_ranges():
    schedule = parse_cron("* * * * *")
    assert schedule.minutes == frozenset(range(60))
    assert schedule.hours == frozenset(range(24))
    assert schedule.days_of_month == frozenset(range(1, 32))
    assert schedule.months == frozenset(range(1, 13))
    assert schedule.days_of_week == frozenset(range(7))
    assert not schedule.dom_restricted
    assert not schedule.dow_restricted


def test_parse_lists_ranges_and_steps():
    schedule = parse_cron("0,30 9-17/4 1-3 */6 1-5")
    assert schedule.minutes == {0, 30}
    assert schedule.hours == {9, 13, 17}
    assert schedule.days_of_month == {1, 2, 3}
    assert schedule.months == {1, 7}
    assert schedule.days_of_week == {1, 2, 3, 4, 5}
    assert schedule.dom_restricted
    assert schedule.dow_restricted


def test_parse_single_value_with_step_runs_to_field_max():
    assert parse_cron("50/5 * * * *").minutes == {50, 55}


def test_parse_normalises_whitespace_and_sunday_seven():
    schedule = parse_cron("  0  0 * *   7 ")
    assert schedule.expression == "0 0 * * 7"
    assert schedule.days_of_week == {0}


def test_parse_boundary_values_accepted():
    schedule = parse_cron("59 23 31 12 0")
    assert schedule.minutes == {59}
    assert schedule.hours == {23}
    assert schedule.days_of_month == {31}
    assert schedule.months == {12}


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
        "5-1 * * * *",
        "*/0 * * * *",
        "*/ * * * *",
        "1,,2 * * * *",
        "1, * * * *",
        "-1 * * * *",
        "1-2-3 * * * *",
        "a * * * *",
        "MON * * * *",
        "* * * JAN *",
        "1.5 * * * *",
        "² * * * *",
    ],
)
def test_parse_rejects_malformed_expressions(expression):
    with pytest.raises(CronWindowError):
        parse_cron(expression)


@pytest.mark.parametrize("value", [None, 5, b"* * * * *", ["*"] * 5])
def test_parse_rejects_non_string(value):
    with pytest.raises(CronWindowError):
        parse_cron(value)


def test_error_is_value_error():
    assert issubclass(CronWindowError, ValueError)


# --- matching ----------------------------------------------------------------


def test_matches_requires_whole_minute():
    schedule = parse_cron("* * * * *")
    assert matches(schedule, utc(2024, 1, 1, 0, 0))
    assert not matches(schedule, utc(2024, 1, 1, 0, 0, 1))


def test_matches_dom_and_dow_are_ored_when_both_restricted():
    schedule = parse_cron("0 0 13 * 5")  # the 13th OR any Friday
    assert matches(schedule, utc(2024, 2, 13, 0, 0))  # Tuesday the 13th
    assert matches(schedule, utc(2024, 2, 16, 0, 0))  # Friday
    assert not matches(schedule, utc(2024, 2, 14, 0, 0))


def test_matches_dow_only_when_dom_unrestricted():
    schedule = parse_cron("0 0 */1 * 0")  # "*/1" counts as unrestricted
    assert matches(schedule, utc(2024, 3, 3, 0, 0))  # Sunday
    assert not matches(schedule, utc(2024, 3, 4, 0, 0))


def test_matches_rejects_naive_datetime():
    with pytest.raises(CronWindowError):
        matches(parse_cron("* * * * *"), datetime(2024, 1, 1))


# --- firing times ------------------------------------------------------------


def test_firing_times_half_open_and_ordered():
    times = firing_times(parse_cron("*/15 * * * *"), utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 1, 0))
    assert times == [utc(2024, 1, 1, 0, m) for m in (0, 15, 30, 45)]


def test_firing_times_rounds_partial_start_up():
    start = utc(2024, 1, 1, 0, 0, 30)
    times = firing_times(parse_cron("* * * * *"), start, utc(2024, 1, 1, 0, 3))
    assert times == [utc(2024, 1, 1, 0, 1), utc(2024, 1, 1, 0, 2)]


def test_firing_times_empty_interval():
    moment = utc(2024, 1, 1)
    assert firing_times(parse_cron("* * * * *"), moment, moment) == []


def test_firing_times_spans_midnight_and_leap_day():
    times = firing_times(parse_cron("0 0 29 2 *"), utc(2024, 1, 1), utc(2025, 1, 1))
    assert times == [utc(2024, 2, 29)]


def test_firing_times_accepts_full_max_interval():
    start = utc(2024, 1, 1)
    times = firing_times(parse_cron("0 0 1 * *"), start, start + MAX_INTERVAL)
    assert len(times) == 12


def test_firing_times_accepts_zero_offset_timezone():
    zero = timezone(timedelta(0), "Z")
    times = firing_times(
        parse_cron("0 * * * *"), datetime(2024, 1, 1, tzinfo=zero), datetime(2024, 1, 1, 3, tzinfo=zero)
    )
    assert times == [utc(2024, 1, 1, h) for h in range(3)]
    assert all(t.tzinfo is UTC for t in times)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (datetime(2024, 1, 1), utc(2024, 1, 2)),
        (utc(2024, 1, 1), datetime(2024, 1, 2)),
        (datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=1))), utc(2024, 1, 2)),
        (utc(2024, 1, 2), utc(2024, 1, 1)),
        (utc(2024, 1, 1), utc(2024, 1, 1) + MAX_INTERVAL + timedelta(minutes=1)),
        ("2024-01-01", utc(2024, 1, 2)),
        (utc(2024, 1, 1), None),
    ],
)
def test_firing_times_rejects_invalid_interval(start, end):
    with pytest.raises(CronWindowError):
        firing_times(parse_cron("* * * * *"), start, end)


# --- comparing schedules -----------------------------------------------------


def test_compare_counts_and_overlap_windows():
    report = compare_schedules(
        "0-9 * * * *", "5-14 * * * *", utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 2, 0)
    )
    assert report.count_a == 20
    assert report.count_b == 20
    assert report.overlap_count == 10
    assert report.windows == (
        OverlapWindow(utc(2024, 1, 1, 0, 5), utc(2024, 1, 1, 0, 10)),
        OverlapWindow(utc(2024, 1, 1, 1, 5), utc(2024, 1, 1, 1, 10)),
    )
    assert [w.minutes for w in report.windows] == [5, 5]


def test_compare_window_merges_across_hour_boundary():
    report = compare_schedules(
        "58,59 * * * *", "0,1,58,59 * * * *", utc(2024, 1, 1, 0, 0), utc(2024, 1, 1, 1, 0)
    )
    assert report.windows == (OverlapWindow(utc(2024, 1, 1, 0, 58), utc(2024, 1, 1, 1, 0)),)

    report = compare_schedules(
        "0,59 * * * *", "* * * * *", utc(2024, 1, 1, 0, 59), utc(2024, 1, 1, 1, 1)
    )
    assert report.windows == (OverlapWindow(utc(2024, 1, 1, 0, 59), utc(2024, 1, 1, 1, 1)),)
    assert report.windows[0].minutes == 2


def test_compare_disjoint_schedules():
    report = compare_schedules("0 * * * *", "30 * * * *", utc(2024, 1, 1), utc(2024, 1, 2))
    assert (report.count_a, report.count_b, report.overlap_count) == (24, 24, 0)
    assert report.windows == ()


def test_compare_identical_schedules():
    report = compare_schedules("0 12 * * 1-5", "0 12 * * 1-5", utc(2024, 1, 1), utc(2024, 1, 8))
    assert report.count_a == report.count_b == report.overlap_count == 5
    assert [w.start.day for w in report.windows] == [1, 2, 3, 4, 5]


def test_compare_empty_interval_reports_zero():
    moment = utc(2024, 6, 1)
    report = compare_schedules("* * * * *", "* * * * *", moment, moment)
    assert (report.count_a, report.count_b, report.overlap_count, report.windows) == (0, 0, 0, ())
    assert report.start == report.end == moment


def test_compare_is_deterministic():
    args = ("*/7 * * * *", "*/3 * * * *", utc(2024, 1, 1), utc(2024, 1, 2))
    first = compare_schedules(*args)
    assert first == compare_schedules(*args)
    starts = [w.start for w in first.windows]
    assert starts == sorted(starts)


@pytest.mark.parametrize(
    ("expr_a", "expr_b"),
    [("bad", "* * * * *"), ("* * * * *", "61 * * * *"), ("", "")],
)
def test_compare_rejects_malformed_expressions(expr_a, expr_b):
    with pytest.raises(CronWindowError):
        compare_schedules(expr_a, expr_b, utc(2024, 1, 1), utc(2024, 1, 2))


def test_compare_rejects_invalid_interval():
    with pytest.raises(CronWindowError):
        compare_schedules("* * * * *", "* * * * *", utc(2024, 1, 2), utc(2024, 1, 1))
