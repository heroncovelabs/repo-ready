from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.cron_expression_next_run_c23p1 import (
    CronExpression,
    CronNoMatchError,
    CronParseError,
    next_run,
    parse_cron,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# ---------------------------------------------------------------- parsing


def test_parse_star_fields_cover_full_ranges() -> None:
    expr = parse_cron("* * * * *")
    assert expr.minutes == tuple(range(60))
    assert expr.hours == tuple(range(24))
    assert expr.days_of_month == tuple(range(1, 32))
    assert expr.months == tuple(range(1, 13))
    assert expr.days_of_week == tuple(range(7))
    assert expr.day_of_month_restricted is False
    assert expr.day_of_week_restricted is False


def test_parse_returns_frozen_cron_expression() -> None:
    expr = parse_cron("0 0 * * *")
    assert isinstance(expr, CronExpression)
    with pytest.raises(AttributeError):
        expr.minutes = (1,)  # type: ignore[misc]


def test_parse_step_and_range_and_list() -> None:
    expr = parse_cron("*/20 1-3,10 1-31/10 */4 0-6/2")
    assert expr.minutes == (0, 20, 40)
    assert expr.hours == (1, 2, 3, 10)
    assert expr.days_of_month == (1, 11, 21, 31)
    assert expr.months == (1, 5, 9)
    assert expr.days_of_week == (0, 2, 4, 6)


def test_parse_value_with_step_runs_to_field_maximum() -> None:
    expr = parse_cron("5/15 3/10 * * *")
    assert expr.minutes == (5, 20, 35, 50)
    assert expr.hours == (3, 13, 23)


def test_parse_month_and_weekday_names_case_insensitive() -> None:
    expr = parse_cron("0 0 * JAN-mar Mon,fri")
    assert expr.months == (1, 2, 3)
    assert expr.days_of_week == (1, 5)


def test_parse_weekday_seven_is_sunday() -> None:
    assert parse_cron("0 0 * * 7").days_of_week == (0,)
    assert parse_cron("0 0 * * 5-7").days_of_week == (0, 5, 6)
    assert parse_cron("0 0 * * sun").days_of_week == (0,)


def test_parse_tolerates_extra_whitespace() -> None:
    assert parse_cron("  0\t0  * * *  ") == parse_cron("0 0 * * *")


def test_parse_marks_restricted_day_fields() -> None:
    expr = parse_cron("0 0 13 * 5")
    assert expr.day_of_month_restricted is True
    assert expr.day_of_week_restricted is True
    assert parse_cron("0 0 */2 * *").day_of_month_restricted is False


@pytest.mark.parametrize(
    "expression",
    [
        "",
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
        "*/0 * * * *",
        "*/x * * * *",
        "5-1 * * * *",
        "1,,2 * * * *",
        ",1 * * * *",
        "1- * * * *",
        "a * * * *",
        "* * * foo *",
        "* * * * mon-",
        "1.5 * * * *",
        "+1 * * * *",
        "/5 * * * *",
        "1/ * * * *",
    ],
)
def test_parse_rejects_malformed_expressions(expression: str) -> None:
    with pytest.raises(CronParseError):
        parse_cron(expression)


@pytest.mark.parametrize("value", [None, 5, ["0 0 * * *"], b"0 0 * * *"])
def test_parse_rejects_non_string(value: object) -> None:
    with pytest.raises(CronParseError):
        parse_cron(value)  # type: ignore[arg-type]


def test_parse_error_is_value_error() -> None:
    with pytest.raises(ValueError):
        parse_cron("nope")


def test_parse_error_message_names_the_field() -> None:
    with pytest.raises(CronParseError, match="minute"):
        parse_cron("99 * * * *")


# ------------------------------------------------------------- next_run


def test_next_run_every_fifteen_minutes() -> None:
    assert next_run("*/15 * * * *", utc(2026, 12, 23, 10, 7, 30)) == utc(2026, 12, 23, 10, 15)


def test_next_run_is_strictly_after_matching_instant() -> None:
    assert next_run("*/15 * * * *", utc(2026, 12, 23, 10, 15)) == utc(2026, 12, 23, 10, 30)
    assert next_run("*/15 * * * *", utc(2026, 12, 23, 10, 15, 0, 1)) == utc(2026, 12, 23, 10, 30)


def test_next_run_every_minute_advances_one_minute() -> None:
    assert next_run("* * * * *", utc(2026, 1, 1, 0, 0)) == utc(2026, 1, 1, 0, 1)


def test_next_run_rolls_over_to_next_day() -> None:
    assert next_run("30 2 * * *", utc(2026, 12, 23, 3, 0)) == utc(2026, 12, 24, 2, 30)


def test_next_run_rolls_over_year_end() -> None:
    assert next_run("0 0 1 1 *", utc(2026, 12, 31, 23, 59)) == utc(2027, 1, 1, 0, 0)


def test_next_run_weekday_business_hours() -> None:
    # 2026-12-23 is a Wednesday; next Monday 09:00 is 2026-12-28.
    assert next_run("0 9 * * 1", utc(2026, 12, 23, 12, 0)) == utc(2026, 12, 28, 9, 0)


def test_next_run_sunday_zero_and_seven_agree() -> None:
    start = utc(2026, 12, 23, 0, 0)
    assert next_run("0 0 * * 0", start) == next_run("0 0 * * 7", start) == utc(2026, 12, 27)


def test_next_run_named_month_and_weekday() -> None:
    assert next_run("0 0 * feb fri", utc(2026, 12, 23)) == utc(2027, 2, 5)


def test_next_run_leap_day() -> None:
    assert next_run("0 0 29 2 *", utc(2026, 3, 1)) == utc(2028, 2, 29)


def test_next_run_leap_day_century_skip() -> None:
    # 2100 is not a leap year, so the next Feb 29 after 2096 is 2104.
    assert next_run("0 0 29 2 *", utc(2096, 3, 1)) == utc(2104, 2, 29)


def test_next_run_dom_or_dow_when_both_restricted() -> None:
    # Friday the 13th style: either the 13th or any Friday.
    expr = "0 12 13 * 5"
    assert next_run(expr, utc(2026, 12, 1)) == utc(2026, 12, 4, 12, 0)  # Friday
    assert next_run(expr, utc(2026, 12, 5)) == utc(2026, 12, 11, 12, 0)  # Friday
    assert next_run(expr, utc(2026, 12, 12)) == utc(2026, 12, 13, 12, 0)  # the 13th


def test_next_run_dom_and_dow_when_one_is_star() -> None:
    # Star in day-of-week means only the day-of-month applies: 2026-12-13 is a Sunday.
    assert next_run("0 0 13 * *", utc(2026, 12, 1)) == utc(2026, 12, 13)
    assert next_run("0 0 * * 0", utc(2026, 12, 14)) == utc(2026, 12, 20)


def test_next_run_day_of_month_skips_short_months() -> None:
    assert next_run("0 0 31 * *", utc(2026, 2, 1)) == utc(2026, 3, 31)


def test_next_run_accepts_parsed_expression() -> None:
    expr = parse_cron("45 8 * * *")
    assert next_run(expr, utc(2026, 12, 23, 9, 0)) == utc(2026, 12, 24, 8, 45)


def test_next_run_naive_datetime_treated_as_utc() -> None:
    assert next_run("0 1 * * *", datetime(2026, 12, 23, 0, 30)) == utc(2026, 12, 23, 1, 0)


def test_next_run_converts_aware_datetime_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    after = datetime(2026, 12, 23, 10, 0, tzinfo=plus_two)  # 08:00 UTC
    result = next_run("0 9 * * *", after)
    assert result == utc(2026, 12, 23, 9, 0)
    assert result.tzinfo is not None and result.utcoffset() == timedelta(0)


def test_next_run_is_deterministic() -> None:
    start = utc(2026, 6, 15, 4, 4)
    assert next_run("13 */5 * * 1-5", start) == next_run("13 */5 * * 1-5", start)


def test_next_run_returns_utc_aware_result() -> None:
    result = next_run("* * * * *", utc(2026, 1, 1))
    assert result.tzinfo is not None
    assert result.utcoffset() == timedelta(0)


def test_next_run_rejects_non_datetime() -> None:
    with pytest.raises(TypeError):
        next_run("* * * * *", "2026-01-01")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        next_run("* * * * *", None)  # type: ignore[arg-type]


def test_next_run_propagates_parse_errors() -> None:
    with pytest.raises(CronParseError):
        next_run("not a cron", utc(2026, 1, 1))


def test_next_run_impossible_expression_raises() -> None:
    with pytest.raises(CronNoMatchError):
        next_run("0 0 30 2 *", utc(2026, 1, 1))


def test_next_run_no_match_error_is_value_error() -> None:
    with pytest.raises(ValueError):
        next_run("0 0 31 4 *", utc(2026, 1, 1))


def test_next_run_near_maximum_year_does_not_overflow() -> None:
    with pytest.raises(CronNoMatchError):
        next_run("0 0 1 1 *", utc(9999, 12, 31, 23, 59))
