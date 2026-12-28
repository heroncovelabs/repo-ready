from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d28d_cron_window_097 import (
    MAX_INTERVAL,
    CronSchedule,
    CronWindowError,
    OverlapWindow,
    compare_schedules,
    firings,
    parse_cron,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


# 2024-01-01 is a Monday.
DAY_START = utc(2024, 1, 1)
DAY_END = utc(2024, 1, 2)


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
    schedule = parse_cron("0,30 9-17/4 1-10/3 */6 1-5")
    assert schedule.minutes == {0, 30}
    assert schedule.hours == {9, 13, 17}
    assert schedule.days_of_month == {1, 4, 7, 10}
    assert schedule.months == {1, 7}
    assert schedule.days_of_week == {1, 2, 3, 4, 5}
    assert schedule.dom_restricted
    assert schedule.dow_restricted


def test_parse_normalises_whitespace_and_sunday_seven():
    schedule = parse_cron("  5   4 * *   7 ")
    assert schedule.expression == "5 4 * * 7"
    assert schedule.days_of_week == {0}


def test_parse_boundary_values_accepted():
    schedule = parse_cron("59 23 31 12 0")
    assert schedule.minutes == {59}
    assert schedule.hours == {23}
    assert schedule.days_of_month == {31}
    assert schedule.months == {12}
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
        "*/0 * * * *",
        "5-3 * * * *",
        "5/2 * * * *",
        "1,,2 * * * *",
        "1, * * * *",
        "a * * * *",
        "-1 * * * *",
        "1-2-3 * * * *",
        "*/ * * * *",
        "*-5 * * * *",
        "* * * JAN *",
        "١ * * * *",
    ],
)
def test_parse_rejects_malformed_expressions(expression):
    with pytest.raises(CronWindowError):
        parse_cron(expression)


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_cron(None)  # type: ignore[arg-type]


def test_cron_window_error_is_value_error():
    assert issubclass(CronWindowError, ValueError)


def test_firings_hourly_over_one_day():
    times = firings("0 * * * *", DAY_START, DAY_END)
    assert len(times) == 24
    assert times[0] == DAY_START
    assert times[-1] == utc(2024, 1, 1, 23)
    assert times == sorted(times)


def test_firings_interval_is_half_open():
    start = utc(2024, 1, 1, 10, 0)
    end = utc(2024, 1, 1, 10, 30)
    times = firings("*/15 * * * *", start, end)
    assert times == [utc(2024, 1, 1, 10, 0), utc(2024, 1, 1, 10, 15)]


def test_firings_partial_minute_start_skips_earlier_minute():
    start = utc(2024, 1, 1, 10, 0, 30)
    times = firings("* * * * *", start, utc(2024, 1, 1, 10, 3))
    assert times == [utc(2024, 1, 1, 10, 1), utc(2024, 1, 1, 10, 2)]


def test_firings_empty_interval():
    assert firings("* * * * *", DAY_START, DAY_START) == []


def test_firings_accepts_parsed_schedule():
    schedule = parse_cron("30 12 * * *")
    assert firings(schedule, DAY_START, DAY_END) == [utc(2024, 1, 1, 12, 30)]


def test_firings_never_matching_day():
    assert firings("0 0 31 2 *", utc(2024, 1, 1), utc(2024, 12, 31)) == []


def test_firings_leap_day():
    times = firings("0 0 29 2 *", utc(2024, 1, 1), utc(2025, 1, 1))
    assert times == [utc(2024, 2, 29)]


def test_firings_weekdays_only():
    # 2024-01-01 (Mon) through 2024-01-07 (Sun).
    times = firings("0 9 * * 1-5", utc(2024, 1, 1), utc(2024, 1, 8))
    assert [t.day for t in times] == [1, 2, 3, 4, 5]


def test_firings_sunday_as_zero_and_seven_agree():
    start, end = utc(2024, 1, 1), utc(2024, 2, 1)
    assert firings("0 0 * * 0", start, end) == firings("0 0 * * 7", start, end)
    assert [t.day for t in firings("0 0 * * 0", start, end)] == [7, 14, 21, 28]


def test_day_fields_or_when_both_restricted():
    # The 1st of the month OR any Monday in January 2024.
    times = firings("0 0 1 * 1", utc(2024, 1, 1), utc(2024, 2, 1))
    assert [t.day for t in times] == [1, 8, 15, 22, 29]
    times = firings("0 0 2 * 1", utc(2024, 1, 1), utc(2024, 2, 1))
    assert [t.day for t in times] == [1, 2, 8, 15, 22, 29]


def test_day_fields_and_when_dow_star_step():
    # "*/1" in day-of-week counts as unrestricted, so only the 2nd matches.
    times = firings("0 0 2 * */1", utc(2024, 1, 1), utc(2024, 2, 1))
    assert [t.day for t in times] == [2]


def test_matches_day_respects_month():
    schedule = parse_cron("0 0 * 3 *")
    assert schedule.matches_day(date(2024, 3, 5))
    assert not schedule.matches_day(date(2024, 4, 5))


def test_compare_counts_and_windows():
    report = compare_schedules("*/15 * * * *", "0 */6 * * *", DAY_START, DAY_END)
    assert report.count_a == 96
    assert report.count_b == 4
    assert report.overlap_count == 4
    assert [w.start for w in report.windows] == [
        utc(2024, 1, 1, 0),
        utc(2024, 1, 1, 6),
        utc(2024, 1, 1, 12),
        utc(2024, 1, 1, 18),
    ]
    assert all(w.minutes == 1 for w in report.windows)
    assert report.start == DAY_START
    assert report.end == DAY_END


def test_compare_merges_consecutive_minutes_into_windows():
    report = compare_schedules("0-9 10 * * *", "5-14 10 * * *", DAY_START, DAY_END)
    assert report.count_a == 10
    assert report.count_b == 10
    assert report.overlap_count == 5
    assert report.windows == (
        OverlapWindow(utc(2024, 1, 1, 10, 5), utc(2024, 1, 1, 10, 10)),
    )
    assert report.windows[0].minutes == 5


def test_compare_windows_across_midnight():
    report = compare_schedules(
        "58,59 23 * * *",
        "* 23,0 * * *",
        DAY_START,
        utc(2024, 1, 2, 1),
    )
    assert report.overlap_count == 2
    assert report.windows == (
        OverlapWindow(utc(2024, 1, 1, 23, 58), utc(2024, 1, 2, 0, 0)),
    )
    report = compare_schedules(
        "58,59,0,1 * * * *",
        "* * * * *",
        utc(2024, 1, 1, 23, 0),
        utc(2024, 1, 2, 0, 30),
    )
    assert report.windows == (
        OverlapWindow(utc(2024, 1, 1, 23, 0), utc(2024, 1, 1, 23, 2)),
        OverlapWindow(utc(2024, 1, 1, 23, 58), utc(2024, 1, 2, 0, 2)),
    )


def test_compare_disjoint_schedules():
    report = compare_schedules("0 * * * *", "30 * * * *", DAY_START, DAY_END)
    assert report.count_a == 24
    assert report.count_b == 24
    assert report.overlap_count == 0
    assert report.windows == ()


def test_compare_empty_interval():
    report = compare_schedules("* * * * *", "* * * * *", DAY_START, DAY_START)
    assert (report.count_a, report.count_b, report.overlap_count) == (0, 0, 0)
    assert report.windows == ()


def test_compare_is_deterministic():
    args = ("*/7 * * * *", "*/5 */2 * * *", DAY_START, DAY_END)
    assert compare_schedules(*args) == compare_schedules(*args)


def test_compare_accepts_max_interval():
    end = DAY_START + MAX_INTERVAL
    report = compare_schedules("0 0 1 * *", "0 0 * * *", DAY_START, end)
    assert report.count_a == 12
    assert report.count_b == 366
    assert report.overlap_count == 12


def test_rejects_interval_longer_than_max():
    with pytest.raises(CronWindowError):
        firings("* * * * *", DAY_START, DAY_START + MAX_INTERVAL + timedelta(minutes=1))


def test_rejects_reversed_interval():
    with pytest.raises(CronWindowError):
        compare_schedules("* * * * *", "* * * * *", DAY_END, DAY_START)


def test_rejects_naive_datetimes():
    with pytest.raises(CronWindowError):
        firings("* * * * *", datetime(2024, 1, 1), DAY_END)
    with pytest.raises(CronWindowError):
        firings("* * * * *", DAY_START, datetime(2024, 1, 2))


def test_rejects_non_utc_offset():
    plus_one = timezone(timedelta(hours=1))
    with pytest.raises(CronWindowError):
        firings("* * * * *", datetime(2024, 1, 1, tzinfo=plus_one), DAY_END)


def test_rejects_non_datetime_bounds():
    with pytest.raises(TypeError):
        firings("* * * * *", date(2024, 1, 1), DAY_END)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        firings("* * * * *", DAY_START, "2024-01-02")  # type: ignore[arg-type]


def test_rejects_bad_schedule_type():
    with pytest.raises(TypeError):
        firings(42, DAY_START, DAY_END)  # type: ignore[arg-type]


def test_compare_rejects_malformed_schedule():
    with pytest.raises(CronWindowError):
        compare_schedules("* * * * *", "61 * * * *", DAY_START, DAY_END)


def test_schedule_is_frozen():
    schedule = parse_cron("* * * * *")
    assert isinstance(schedule, CronSchedule)
    with pytest.raises(AttributeError):
        schedule.expression = "0 0 * * *"  # type: ignore[misc]
