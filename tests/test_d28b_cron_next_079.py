from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28b_cron_next_079 import CronSchedule, next_fire, next_fires, parse_cron

UTC = timezone.utc


def at(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


def test_parse_every_minute_expands_full_ranges() -> None:
    schedule = parse_cron("* * * * *")
    assert schedule.minutes == tuple(range(60))
    assert schedule.hours == tuple(range(24))
    assert schedule.days_of_month == tuple(range(1, 32))
    assert schedule.months == tuple(range(1, 13))
    assert schedule.days_of_week == tuple(range(7))
    assert not schedule.day_of_month_restricted
    assert not schedule.day_of_week_restricted


def test_parse_lists_ranges_and_steps_are_sorted_and_deduplicated() -> None:
    schedule = parse_cron("30,0,15,0 9-17/4 1-31/10 */3 5/1")
    assert schedule.minutes == (0, 15, 30)
    assert schedule.hours == (9, 13, 17)
    assert schedule.days_of_month == (1, 11, 21, 31)
    assert schedule.months == (1, 4, 7, 10)
    assert schedule.days_of_week == (0, 5, 6)


def test_parse_names_are_case_insensitive() -> None:
    schedule = parse_cron("0 0 * jan,Mar-MAY mon-FRI")
    assert schedule.months == (1, 3, 4, 5)
    assert schedule.days_of_week == (1, 2, 3, 4, 5)


def test_parse_weekday_seven_is_sunday() -> None:
    assert parse_cron("0 0 * * 7").days_of_week == (0,)
    assert parse_cron("0 0 * * 5-7").days_of_week == (0, 5, 6)


def test_parse_boundary_values() -> None:
    schedule = parse_cron("59 23 31 12 6")
    assert schedule == CronSchedule((59,), (23,), (31,), (12,), (6,), True, True)
    schedule = parse_cron("0 0 1 1 0")
    assert schedule == CronSchedule((0,), (0,), (1,), (1,), (0,), True, True)


def test_parse_tolerates_surrounding_and_repeated_whitespace() -> None:
    assert parse_cron("  0\t12  *   * *\n") == parse_cron("0 12 * * *")


def test_star_step_does_not_count_as_restricted() -> None:
    schedule = parse_cron("0 0 */2 * */2")
    assert not schedule.day_of_month_restricted
    assert not schedule.day_of_week_restricted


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
        "5-1 * * * *",
        "*/0 * * * *",
        "*/ * * * *",
        "*/x * * * *",
        "1,,2 * * * *",
        ",1 * * * *",
        "1- * * * *",
        "-5 * * * *",
        "1-2-3 * * * *",
        "a * * * *",
        "* * * FOO *",
        "* * * * MONDAY",
        "* * * MON *",
        "* * * * JAN",
        "1.5 * * * *",
        "+1 * * * *",
        "١ * * * *",
        "** * * * *",
        "*/2/3 * * * *",
    ],
)
def test_parse_rejects_malformed_expressions(expression: str) -> None:
    with pytest.raises(ValueError):
        parse_cron(expression)


def test_parse_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_cron(None)  # type: ignore[arg-type]


def test_next_fire_is_strictly_after_and_truncates_seconds() -> None:
    assert next_fire("* * * * *", at(2024, 1, 1, 12, 0)) == at(2024, 1, 1, 12, 1)
    assert next_fire("* * * * *", at(2024, 1, 1, 12, 0, 59)) == at(2024, 1, 1, 12, 1)
    microsecond_later = at(2024, 1, 1, 12, 0) + timedelta(microseconds=1)
    assert next_fire("* * * * *", microsecond_later) == at(2024, 1, 1, 12, 1)


def test_next_fire_daily_rolls_over_day_month_and_year() -> None:
    assert next_fire("30 9 * * *", at(2024, 3, 5, 9, 29)) == at(2024, 3, 5, 9, 30)
    assert next_fire("30 9 * * *", at(2024, 3, 5, 9, 30)) == at(2024, 3, 6, 9, 30)
    assert next_fire("0 0 * * *", at(2024, 1, 31, 23, 59)) == at(2024, 2, 1)
    assert next_fire("0 0 1 1 *", at(2024, 12, 31, 23, 59)) == at(2025, 1, 1)


def test_next_fire_leap_day() -> None:
    assert next_fire("0 0 29 2 *", at(2024, 3, 1)) == at(2028, 2, 29)
    assert next_fire("0 0 29 2 *", at(2099, 1, 1)) == at(2104, 2, 29)


def test_next_fire_skips_months_without_day() -> None:
    assert next_fire("0 12 31 * *", at(2024, 4, 1)) == at(2024, 5, 31, 12)


def test_next_fire_day_of_week() -> None:
    # 2024-01-01 is a Monday.
    assert next_fire("0 9 * * FRI", at(2024, 1, 1)) == at(2024, 1, 5, 9)
    assert next_fire("0 9 * * 0", at(2024, 1, 1)) == at(2024, 1, 7, 9)
    assert next_fire("0 9 * * 7", at(2024, 1, 1)) == at(2024, 1, 7, 9)


def test_next_fire_restricted_day_fields_match_either() -> None:
    # 13th of the month or any Friday: first Friday after 2024-01-01 is the 5th.
    assert next_fire("0 0 13 * 5", at(2024, 1, 1)) == at(2024, 1, 5)
    assert next_fire("0 0 13 * 5", at(2024, 1, 12, 1)) == at(2024, 1, 13)


def test_next_fire_star_step_day_fields_match_both() -> None:
    # Odd days that are also Mondays: 2024-01-01 itself, then 2024-01-15.
    assert next_fire("0 0 */2 * 1", at(2024, 1, 1)) == at(2024, 1, 15)


def test_next_fire_converts_aware_input_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    after = datetime(2024, 6, 1, 1, 30, tzinfo=plus_two)  # 2024-05-31 23:30 UTC
    result = next_fire("0 0 * * *", after)
    assert result == at(2024, 6, 1)
    assert result.tzinfo is UTC


def test_next_fire_accepts_parsed_schedule() -> None:
    schedule = parse_cron("*/15 * * * *")
    assert next_fire(schedule, at(2024, 1, 1, 0, 7)) == at(2024, 1, 1, 0, 15)


def test_next_fire_never_fires() -> None:
    with pytest.raises(ValueError, match="never fires"):
        next_fire("0 0 30 2 *", at(2024, 1, 1))
    with pytest.raises(ValueError, match="never fires"):
        next_fire("0 0 31 4,6,9,11 *", at(2024, 1, 1))


def test_next_fire_beyond_datetime_range() -> None:
    with pytest.raises(ValueError, match="beyond"):
        next_fire("* * * * *", at(9999, 12, 31, 23, 59))
    with pytest.raises(ValueError, match="beyond"):
        next_fire("0 0 1 1 *", at(9999, 6, 1))


def test_next_fire_rejects_naive_and_non_datetime() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        next_fire("* * * * *", datetime(2024, 1, 1))
    with pytest.raises(TypeError):
        next_fire("* * * * *", "2024-01-01T00:00:00Z")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        next_fire("bad", at(2024, 1, 1))


def test_next_fires_returns_ascending_sequence() -> None:
    fires = next_fires("0 */6 * * *", at(2024, 1, 1, 1), 5)
    assert fires == [
        at(2024, 1, 1, 6),
        at(2024, 1, 1, 12),
        at(2024, 1, 1, 18),
        at(2024, 1, 2, 0),
        at(2024, 1, 2, 6),
    ]
    assert fires == sorted(fires)


def test_next_fires_is_deterministic() -> None:
    after = at(2024, 2, 27, 22, 58)
    assert next_fires("*/20 22,23 * * *", after, 6) == next_fires("*/20 22,23 * * *", after, 6)


def test_next_fires_zero_count_is_empty() -> None:
    assert next_fires("* * * * *", at(2024, 1, 1), 0) == []


def test_next_fires_rejects_bad_count() -> None:
    with pytest.raises(ValueError):
        next_fires("* * * * *", at(2024, 1, 1), -1)
    with pytest.raises(TypeError):
        next_fires("* * * * *", at(2024, 1, 1), True)
    with pytest.raises(TypeError):
        next_fires("* * * * *", at(2024, 1, 1), 2.0)  # type: ignore[arg-type]
