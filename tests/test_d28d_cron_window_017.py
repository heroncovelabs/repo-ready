from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d28d_cron_window_017 import (
    MAX_INTERVAL,
    CronSchedule,
    CronWindowError,
    OverlapWindow,
    compute_cron_window,
    iter_firings,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# 2024-01-01 is a Monday.
DAY_START = utc(2024, 1, 1)
DAY_END = utc(2024, 1, 2)


class TestParseCron:
    def test_wildcards(self):
        schedule = parse_cron("* * * * *")
        assert schedule.minutes == frozenset(range(60))
        assert schedule.hours == frozenset(range(24))
        assert schedule.days_of_month == frozenset(range(1, 32))
        assert schedule.months == frozenset(range(1, 13))
        assert schedule.days_of_week == frozenset(range(7))
        assert not schedule.dom_restricted
        assert not schedule.dow_restricted

    def test_values_ranges_steps_and_lists(self):
        schedule = parse_cron("*/15 9-17/4 1,15 2-3 1-5")
        assert schedule.minutes == {0, 15, 30, 45}
        assert schedule.hours == {9, 13, 17}
        assert schedule.days_of_month == {1, 15}
        assert schedule.months == {2, 3}
        assert schedule.days_of_week == {1, 2, 3, 4, 5}
        assert schedule.dom_restricted
        assert schedule.dow_restricted

    def test_value_with_step_runs_to_field_maximum(self):
        assert parse_cron("50/5 * * * *").minutes == {50, 55}

    def test_sunday_as_seven_is_normalised(self):
        assert parse_cron("0 0 * * 7").days_of_week == {0}
        assert parse_cron("0 0 * * 0,7").days_of_week == {0}

    def test_boundary_values_accepted(self):
        schedule = parse_cron("0,59 0,23 1,31 1,12 0,6")
        assert schedule.minutes == {0, 59}
        assert schedule.hours == {0, 23}
        assert schedule.days_of_month == {1, 31}
        assert schedule.months == {1, 12}

    def test_extra_whitespace_is_tolerated(self):
        assert parse_cron("  0   12 * *  * ").hours == {12}

    def test_returns_frozen_dataclass(self):
        schedule = parse_cron("0 0 * * *")
        assert isinstance(schedule, CronSchedule)
        with pytest.raises(AttributeError):
            schedule.minutes = frozenset()  # type: ignore[misc]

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
            "1- * * * *",
            "-1 * * * *",
            "1-2-3 * * * *",
            "a * * * *",
            "MON * * * *",
            "+1 * * * *",
            "١ * * * *",
            "? * * * *",
        ],
    )
    def test_malformed_expressions_rejected(self, expression):
        with pytest.raises(CronWindowError):
            parse_cron(expression)

    @pytest.mark.parametrize("value", [None, 5, b"* * * * *", ["*"] * 5])
    def test_non_string_rejected(self, value):
        with pytest.raises(CronWindowError, match="must be a string"):
            parse_cron(value)

    def test_error_is_value_error(self):
        assert issubclass(CronWindowError, ValueError)


class TestMatching:
    def test_dom_and_dow_restricted_use_or_semantics(self):
        schedule = parse_cron("0 0 15 * 1")
        assert schedule.matches(utc(2024, 1, 1))  # Monday, not the 15th
        assert schedule.matches(utc(2024, 2, 15))  # Thursday the 15th
        assert not schedule.matches(utc(2024, 1, 2))

    def test_star_dow_uses_and_semantics(self):
        schedule = parse_cron("0 0 15 * *")
        assert schedule.matches(utc(2024, 1, 15))
        assert not schedule.matches(utc(2024, 1, 1))

    def test_stepped_star_counts_as_unrestricted(self):
        schedule = parse_cron("0 0 */2 * 1")
        # Only odd days that are also Mondays.
        assert schedule.matches(utc(2024, 1, 1))
        assert not schedule.matches(utc(2024, 1, 3))
        assert not schedule.matches(utc(2024, 1, 8))

    def test_minute_and_hour_must_match(self):
        schedule = parse_cron("30 6 * * *")
        assert schedule.matches(utc(2024, 1, 1, 6, 30))
        assert not schedule.matches(utc(2024, 1, 1, 6, 31))
        assert not schedule.matches(utc(2024, 1, 1, 7, 30))


class TestIterFirings:
    def test_hourly_over_one_day(self):
        firings = list(iter_firings("0 * * * *", DAY_START, DAY_END))
        assert firings == [DAY_START + timedelta(hours=h) for h in range(24)]

    def test_end_is_exclusive_and_start_inclusive(self):
        firings = list(iter_firings("0 0 * * *", DAY_START, DAY_END))
        assert firings == [DAY_START]

    def test_start_is_rounded_up_to_next_minute(self):
        start = utc(2024, 1, 1, 0, 0, 1)
        firings = list(iter_firings("* * * * *", start, utc(2024, 1, 1, 0, 3)))
        assert firings == [utc(2024, 1, 1, 0, 1), utc(2024, 1, 1, 0, 2)]

    def test_empty_interval_yields_nothing(self):
        assert list(iter_firings("* * * * *", DAY_START, DAY_START)) == []

    def test_impossible_date_never_fires(self):
        start = utc(2024, 1, 1)
        end = start + MAX_INTERVAL
        assert list(iter_firings("0 0 31 2 *", start, end)) == []

    def test_leap_day(self):
        start = utc(2024, 1, 1)
        end = utc(2025, 1, 1)
        assert list(iter_firings("0 12 29 2 *", start, end)) == [utc(2024, 2, 29, 12)]

    def test_accepts_parsed_schedule(self):
        schedule = parse_cron("*/30 0 * * *")
        firings = list(iter_firings(schedule, DAY_START, DAY_END))
        assert firings == [DAY_START, utc(2024, 1, 1, 0, 30)]

    def test_crosses_month_boundary_in_order(self):
        firings = list(
            iter_firings("0 0 * * *", utc(2024, 1, 30), utc(2024, 2, 2))
        )
        assert firings == [utc(2024, 1, 30), utc(2024, 1, 31), utc(2024, 2, 1)]

    def test_validates_eagerly(self):
        with pytest.raises(CronWindowError):
            iter_firings("* * * * *", DAY_END, DAY_START)


class TestComputeCronWindow:
    def test_counts_and_overlap(self):
        report = compute_cron_window("*/15 * * * *", "*/10 * * * *", DAY_START, DAY_END)
        assert report.count_a == 96
        assert report.count_b == 144
        assert report.overlap_count == 48  # every 30 minutes
        assert len(report.windows) == 48
        assert report.windows[0] == OverlapWindow(DAY_START, utc(2024, 1, 1, 0, 1))
        assert report.windows[1].start == utc(2024, 1, 1, 0, 30)
        assert report.start == DAY_START
        assert report.end == DAY_END

    def test_contiguous_overlap_is_merged(self):
        report = compute_cron_window(
            "* 9 * * *", "0-29 * * * *", DAY_START, DAY_END
        )
        assert report.count_a == 60
        assert report.count_b == 24 * 30
        assert report.overlap_count == 30
        assert report.windows == (
            OverlapWindow(utc(2024, 1, 1, 9, 0), utc(2024, 1, 1, 9, 30)),
        )
        assert report.windows[0].firings == 30

    def test_overlap_across_midnight_is_one_window(self):
        report = compute_cron_window(
            "* * * * *",
            "58,59 23 * * *",
            utc(2024, 1, 1, 23, 58),
            utc(2024, 1, 2, 0, 2),
        )
        assert report.count_a == 4
        assert report.overlap_count == 2
        assert report.windows == (
            OverlapWindow(utc(2024, 1, 1, 23, 58), utc(2024, 1, 2)),
        )

    def test_windows_sorted_ascending(self):
        report = compute_cron_window(
            "0 0,12 * * *", "0 * * * *", DAY_START, utc(2024, 1, 3)
        )
        starts = [window.start for window in report.windows]
        assert starts == sorted(starts)
        assert len(starts) == 4

    def test_disjoint_schedules(self):
        report = compute_cron_window("0 * * * *", "30 * * * *", DAY_START, DAY_END)
        assert report.count_a == 24
        assert report.count_b == 24
        assert report.overlap_count == 0
        assert report.windows == ()

    def test_identical_schedules(self):
        report = compute_cron_window(
            "0 6 * * 1-5", "0 6 * * 1-5", DAY_START, utc(2024, 1, 8)
        )
        assert report.count_a == report.count_b == report.overlap_count == 5

    def test_empty_interval(self):
        report = compute_cron_window("* * * * *", "* * * * *", DAY_START, DAY_START)
        assert (report.count_a, report.count_b, report.overlap_count) == (0, 0, 0)
        assert report.windows == ()

    def test_maximum_interval_accepted(self):
        start = utc(2024, 1, 1)
        report = compute_cron_window(
            "0 0 1 * *", "0 0 * * *", start, start + MAX_INTERVAL
        )
        assert report.count_a == 12
        assert report.count_b == 366
        assert report.overlap_count == 12

    def test_deterministic(self):
        args = ("*/7 * * * *", "*/5 */2 * * *", DAY_START, DAY_END)
        assert compute_cron_window(*args) == compute_cron_window(*args)

    def test_equivalent_utc_tzinfo_normalised(self):
        zero = timezone(timedelta(0), "Z")
        start = datetime(2024, 1, 1, tzinfo=zero)
        report = compute_cron_window("0 * * * *", "0 * * * *", start, DAY_END)
        assert report.start.tzinfo is UTC
        assert report.windows[0].start.tzinfo is UTC

    def test_malformed_schedule_rejected(self):
        with pytest.raises(CronWindowError):
            compute_cron_window("* * * * *", "61 * * * *", DAY_START, DAY_END)

    def test_end_before_start_rejected(self):
        with pytest.raises(CronWindowError, match="before start"):
            compute_cron_window("* * * * *", "* * * * *", DAY_END, DAY_START)

    def test_interval_too_long_rejected(self):
        end = DAY_START + MAX_INTERVAL + timedelta(minutes=1)
        with pytest.raises(CronWindowError, match="maximum"):
            compute_cron_window("* * * * *", "* * * * *", DAY_START, end)

    def test_naive_datetime_rejected(self):
        with pytest.raises(CronWindowError, match="timezone-aware"):
            compute_cron_window("* * * * *", "* * * * *", datetime(2024, 1, 1), DAY_END)

    def test_non_utc_offset_rejected(self):
        plus_one = timezone(timedelta(hours=1))
        end = datetime(2024, 1, 2, tzinfo=plus_one)
        with pytest.raises(CronWindowError, match="UTC"):
            compute_cron_window("* * * * *", "* * * * *", DAY_START, end)

    @pytest.mark.parametrize("bad", [None, "2024-01-01", date(2024, 1, 1), 0])
    def test_non_datetime_rejected(self, bad):
        with pytest.raises(CronWindowError, match="must be a datetime"):
            compute_cron_window("* * * * *", "* * * * *", bad, DAY_END)
