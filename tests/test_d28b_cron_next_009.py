from datetime import UTC, datetime, timedelta, timezone

import pytest

from repo_ready.d28b_cron_next_009 import CronSchedule, next_fire, next_fires, parse_cron


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_parse_wildcards_expand_to_full_ranges():
    schedule = parse_cron("* * * * *")
    assert schedule.minutes == tuple(range(60))
    assert schedule.hours == tuple(range(24))
    assert schedule.days_of_month == tuple(range(1, 32))
    assert schedule.months == tuple(range(1, 13))
    assert schedule.days_of_week == tuple(range(7))
    assert schedule.day_of_month_any and schedule.day_of_week_any


def test_parse_lists_ranges_and_steps_are_sorted_and_deduplicated():
    schedule = parse_cron("30,5,5-10/2 */6 1-31/10 2/5 1-5")
    assert schedule.minutes == (5, 7, 9, 30)
    assert schedule.hours == (0, 6, 12, 18)
    assert schedule.days_of_month == (1, 11, 21, 31)
    assert schedule.months == (2, 7, 12)
    assert schedule.days_of_week == (1, 2, 3, 4, 5)
    assert not schedule.day_of_month_any and not schedule.day_of_week_any


def test_parse_names_are_case_insensitive_and_sunday_seven_folds_to_zero():
    schedule = parse_cron("0 0 * jan-MAR,Dec Sun,7,fri")
    assert schedule.months == (1, 2, 3, 12)
    assert schedule.days_of_week == (0, 5)


def test_parse_normalises_whitespace_in_expression():
    schedule = parse_cron("  0\t12  *  * *\n")
    assert schedule.expression == "0 12 * * *"
    assert isinstance(schedule, CronSchedule)


def test_parse_boundary_values():
    schedule = parse_cron("0,59 0,23 1,31 1,12 0,6")
    assert schedule.minutes == (0, 59)
    assert schedule.hours == (0, 23)
    assert schedule.days_of_month == (1, 31)
    assert schedule.months == (1, 12)
    assert schedule.days_of_week == (0, 6)


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "   ",
        "* * * *",
        "* * * * * *",
        "@daily",
        "60 * * * *",
        "* 24 * * *",
        "* * 0 * *",
        "* * 32 * *",
        "* * * 0 *",
        "* * * 13 *",
        "* * * * 8",
        "-1 * * * *",
        "+1 * * * *",
        "5-1 * * * *",
        "*/0 * * * *",
        "*/x * * * *",
        "*/ * * * *",
        "1,,2 * * * *",
        ",1 * * * *",
        "1- * * * *",
        "-5 * * * *",
        "1-2-3 * * * *",
        "? * * * *",
        "* * L * *",
        "* * * * 1#2",
        "* * * FOO *",
        "* * * * MONDAY",
        "* * * MON *",
        "² * * * *",
        "0 0 30 2 *",
        "0 0 31 4,6,9,11 *",
    ],
)
def test_parse_rejects_malformed_expressions(expression):
    with pytest.raises(ValueError):
        parse_cron(expression)


@pytest.mark.parametrize("expression", [None, 5, b"* * * * *", ["*"] * 5])
def test_parse_rejects_non_string(expression):
    with pytest.raises(TypeError):
        parse_cron(expression)


def test_impossible_day_of_month_is_allowed_when_day_of_week_is_restricted():
    # OR semantics: Feb 30 never occurs, but every Monday in February does.
    assert next_fire("0 0 30 2 1", utc(2025, 1, 1)) == utc(2025, 2, 3)


def test_next_fire_every_minute_is_strictly_after():
    assert next_fire("* * * * *", utc(2025, 1, 1, 12, 0)) == utc(2025, 1, 1, 12, 1)
    assert next_fire("* * * * *", utc(2025, 1, 1, 12, 0, 59, 999999)) == utc(2025, 1, 1, 12, 1)


def test_next_fire_returns_utc_with_zero_seconds():
    result = next_fire("*/15 * * * *", utc(2025, 3, 4, 5, 7, 33, 120))
    assert result == utc(2025, 3, 4, 5, 15)
    assert result.tzinfo is UTC
    assert (result.second, result.microsecond) == (0, 0)


def test_next_fire_rolls_over_hour_day_month_and_year():
    assert next_fire("0 * * * *", utc(2025, 1, 1, 12, 30)) == utc(2025, 1, 1, 13, 0)
    assert next_fire("30 9 * * *", utc(2025, 1, 1, 9, 30)) == utc(2025, 1, 2, 9, 30)
    assert next_fire("0 0 1 * *", utc(2025, 1, 15)) == utc(2025, 2, 1)
    assert next_fire("59 23 31 12 *", utc(2025, 12, 31, 23, 59)) == utc(2026, 12, 31, 23, 59)


def test_next_fire_skips_months_without_the_day():
    assert next_fire("0 0 31 * *", utc(2025, 1, 31, 0, 0)) == utc(2025, 3, 31)


def test_next_fire_leap_day():
    assert next_fire("0 0 29 2 *", utc(2025, 1, 1)) == utc(2028, 2, 29)
    # 2100 is not a leap year, so the gap after 2096 is eight years.
    assert next_fire("0 0 29 2 *", utc(2096, 3, 1)) == utc(2104, 2, 29)


def test_next_fire_day_of_week_only():
    # 2025-01-01 is a Wednesday; next Monday is the 6th.
    assert next_fire("0 9 * * 1", utc(2025, 1, 1)) == utc(2025, 1, 6, 9, 0)
    assert next_fire("0 9 * * 0", utc(2025, 1, 1)) == utc(2025, 1, 5, 9, 0)
    assert next_fire("0 9 * * 7", utc(2025, 1, 1)) == utc(2025, 1, 5, 9, 0)


def test_next_fire_day_fields_or_when_both_restricted():
    # The 15th or any Friday: Friday 2025-01-03 comes first.
    assert next_fire("0 0 15 * 5", utc(2025, 1, 1)) == utc(2025, 1, 3)
    assert next_fire("0 0 15 * 5", utc(2025, 1, 10, 0, 0)) == utc(2025, 1, 15)


def test_next_fire_day_fields_and_when_one_starts_with_star():
    # Odd days of month that are also Fridays: 2025-01-03.
    assert next_fire("0 0 */2 * 5", utc(2025, 1, 1)) == utc(2025, 1, 3)
    # After that, Fri 10th and Fri 24th are even; Fri 17th is odd.
    assert next_fire("0 0 */2 * 5", utc(2025, 1, 3)) == utc(2025, 1, 17)


def test_next_fire_converts_aware_input_to_utc():
    plus_two = timezone(timedelta(hours=2))
    after = datetime(2025, 6, 1, 1, 30, tzinfo=plus_two)  # 2025-05-31 23:30 UTC
    assert next_fire("0 0 * * *", after) == utc(2025, 6, 1)


def test_next_fire_accepts_parsed_schedule():
    schedule = parse_cron("15 10 * * *")
    assert next_fire(schedule, utc(2025, 1, 1)) == next_fire("15 10 * * *", utc(2025, 1, 1))


def test_next_fire_rejects_naive_and_non_datetime():
    with pytest.raises(ValueError, match="timezone-aware"):
        next_fire("* * * * *", datetime(2025, 1, 1))
    with pytest.raises(TypeError):
        next_fire("* * * * *", "2025-01-01T00:00:00Z")
    with pytest.raises(TypeError):
        next_fire("* * * * *", utc(2025, 1, 1).date())


def test_next_fire_raises_when_past_datetime_max():
    with pytest.raises(ValueError, match="datetime.max"):
        next_fire("* * * * *", utc(9999, 12, 31, 23, 59))
    with pytest.raises(ValueError, match="datetime.max"):
        next_fire("0 0 1 1 *", utc(9999, 6, 1))


def test_next_fires_are_ascending_and_deterministic():
    after = utc(2025, 1, 31, 23, 0)
    expected = (
        utc(2025, 1, 31, 23, 30),
        utc(2025, 2, 1, 0, 0),
        utc(2025, 2, 1, 0, 30),
    )
    assert next_fires("0,30 * * * *", after, 3) == expected
    assert next_fires("0,30 * * * *", after, 3) == expected


def test_next_fires_zero_count_is_empty():
    assert next_fires("* * * * *", utc(2025, 1, 1), 0) == ()


@pytest.mark.parametrize("count", [1.0, "3", True, None])
def test_next_fires_rejects_non_int_count(count):
    with pytest.raises(TypeError):
        next_fires("* * * * *", utc(2025, 1, 1), count)


def test_next_fires_rejects_negative_count_and_bad_after():
    with pytest.raises(ValueError):
        next_fires("* * * * *", utc(2025, 1, 1), -1)
    with pytest.raises(ValueError):
        next_fires("* * * * *", datetime(2025, 1, 1), 0)


def test_matches():
    schedule = parse_cron("30 9 * * 1-5")
    assert schedule.matches(utc(2025, 1, 6, 9, 30, 45))
    assert not schedule.matches(utc(2025, 1, 5, 9, 30))
    assert not schedule.matches(utc(2025, 1, 6, 9, 31))
