from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.cron_expression_next_run_a23p1 import (
    CronExpression,
    CronParseError,
    next_run,
    parse_cron,
)

UTC = timezone.utc


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


# --- parsing ---------------------------------------------------------------


def test_parse_all_wildcards() -> None:
    cron = parse_cron("* * * * *")
    assert cron.minutes == tuple(range(60))
    assert cron.hours == tuple(range(24))
    assert cron.days_of_month == tuple(range(1, 32))
    assert cron.months == tuple(range(1, 13))
    assert cron.days_of_week == tuple(range(7))
    assert not cron.dom_restricted
    assert not cron.dow_restricted


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("5", (5,)),
        ("1,3,5", (1, 3, 5)),
        ("10-12", (10, 11, 12)),
        ("*/15", (0, 15, 30, 45)),
        ("10-30/10", (10, 20, 30)),
        ("50/5", (50, 55)),
        ("5,1-3,*/30", (0, 1, 2, 3, 5, 30)),
        ("3,3,3", (3,)),
    ],
)
def test_parse_minute_field_forms(field: str, expected: tuple[int, ...]) -> None:
    assert parse_cron(f"{field} * * * *").minutes == expected


def test_parse_names_are_case_insensitive() -> None:
    cron = parse_cron("0 0 * jan-Mar,DEC mon-FRI")
    assert cron.months == (1, 2, 3, 12)
    assert cron.days_of_week == (1, 2, 3, 4, 5)


@pytest.mark.parametrize("field", ["7", "0", "SUN", "0,7", "6-7"])
def test_day_of_week_seven_is_sunday(field: str) -> None:
    assert 0 in parse_cron(f"0 0 * * {field}").days_of_week
    assert 7 not in parse_cron(f"0 0 * * {field}").days_of_week


def test_parse_tolerates_extra_whitespace() -> None:
    assert parse_cron("  0\t12  *  *   * \n") == parse_cron("0 12 * * *")


def test_restriction_flags_follow_leading_star() -> None:
    cron = parse_cron("0 0 */2 * 1")
    assert not cron.dom_restricted
    assert cron.dow_restricted
    assert parse_cron("0 0 1 * *").dom_restricted


def test_parse_is_deterministic_and_hashable() -> None:
    assert parse_cron("*/7 1,2 3 4 5") == parse_cron("*/7 1,2 3 4 5")
    assert isinstance(hash(parse_cron("0 0 * * *")), int)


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
        "a * * * *",
        "* * * FOO *",
        "* * * * MONDAY",
        "* * * JAN-FOO *",
        "5-1 * * * *",
        "*/0 * * * *",
        "*/x * * * *",
        "*/ * * * *",
        "1-2-3 * * * *",
        "1,,2 * * * *",
        "1, * * * *",
        "1/2/3 * * * *",
        "- * * * *",
        "١ * * * *",
        "@daily",
    ],
)
def test_parse_rejects_malformed(expression: str) -> None:
    with pytest.raises(CronParseError):
        parse_cron(expression)


def test_parse_error_is_value_error() -> None:
    assert issubclass(CronParseError, ValueError)


def test_parse_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_cron(None)  # type: ignore[arg-type]


# --- next_run --------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "after", "expected"),
    [
        ("* * * * *", utc(2024, 1, 1, 10, 0), utc(2024, 1, 1, 10, 1)),
        ("* * * * *", utc(2024, 1, 1, 10, 0, 30), utc(2024, 1, 1, 10, 1)),
        ("*/15 * * * *", utc(2024, 1, 1, 10, 7), utc(2024, 1, 1, 10, 15)),
        ("*/15 * * * *", utc(2024, 1, 1, 10, 45), utc(2024, 1, 1, 11, 0)),
        ("30 9 * * *", utc(2024, 1, 1, 9, 30), utc(2024, 1, 2, 9, 30)),
        ("30 9 * * *", utc(2024, 1, 1, 9, 29, 59), utc(2024, 1, 1, 9, 30)),
        ("0 0 * * *", utc(2024, 12, 31, 23, 59), utc(2025, 1, 1, 0, 0)),
        ("0 0 1 * *", utc(2024, 1, 15), utc(2024, 2, 1)),
        ("0 0 1 1 *", utc(2024, 6, 1), utc(2025, 1, 1)),
        ("0 12 * * MON", utc(2024, 1, 1, 12, 0), utc(2024, 1, 8, 12, 0)),
        ("0 12 * * 0", utc(2024, 1, 1), utc(2024, 1, 7, 12, 0)),
        ("0 12 * * 7", utc(2024, 1, 1), utc(2024, 1, 7, 12, 0)),
        ("0 9 * * 1-5", utc(2024, 1, 5, 10, 0), utc(2024, 1, 8, 9, 0)),
        ("15,45 8-10 * * *", utc(2024, 1, 1, 10, 46), utc(2024, 1, 2, 8, 15)),
        ("0 0 31 * *", utc(2024, 4, 1), utc(2024, 5, 31)),
        ("0 0 29 2 *", utc(2023, 3, 1), utc(2024, 2, 29)),
        ("0 0 29 2 *", utc(2096, 3, 1), utc(2104, 2, 29)),
        ("0 0 * FEB *", utc(2024, 2, 29, 0, 0), utc(2025, 2, 1)),
    ],
)
def test_next_run_happy_paths(expression: str, after: datetime, expected: datetime) -> None:
    result = next_run(expression, after)
    assert result == expected
    assert result.tzinfo is UTC


def test_dom_and_dow_restricted_match_either() -> None:
    # 2024-01-01 is a Monday; the 15th or any Friday matches.
    cron = "0 0 15 * FRI"
    assert next_run(cron, utc(2024, 1, 1)) == utc(2024, 1, 5)
    assert next_run(cron, utc(2024, 1, 12)) == utc(2024, 1, 15)


def test_star_step_dom_requires_both_fields() -> None:
    # "*/2" counts as unrestricted, so the Monday constraint must also hold.
    assert next_run("0 0 */2 * MON", utc(2024, 1, 1)) == utc(2024, 1, 15)


def test_non_utc_input_is_converted_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    after = datetime(2024, 1, 1, 1, 30, tzinfo=plus_two)  # 2023-12-31 23:30 UTC
    assert next_run("0 0 * * *", after) == utc(2024, 1, 1)


def test_accepts_parsed_expression() -> None:
    cron = parse_cron("0 6 * * *")
    assert isinstance(cron, CronExpression)
    assert next_run(cron, utc(2024, 1, 1, 7)) == utc(2024, 1, 2, 6)


def test_next_run_is_strictly_increasing_and_deterministic() -> None:
    moment = utc(2024, 1, 1)
    runs = []
    for _ in range(5):
        moment = next_run("*/20 23 * * *", moment)
        runs.append(moment)
    assert runs == [
        utc(2024, 1, 1, 23, 0),
        utc(2024, 1, 1, 23, 20),
        utc(2024, 1, 1, 23, 40),
        utc(2024, 1, 2, 23, 0),
        utc(2024, 1, 2, 23, 20),
    ]


@pytest.mark.parametrize("expression", ["0 0 30 2 *", "0 0 31 4,6,9,11 *"])
def test_never_matching_expression_raises(expression: str) -> None:
    with pytest.raises(ValueError, match="never matches"):
        next_run(expression, utc(2024, 1, 1))


def test_naive_datetime_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        next_run("* * * * *", datetime(2024, 1, 1))


def test_non_datetime_rejected() -> None:
    with pytest.raises(TypeError):
        next_run("* * * * *", "2024-01-01")  # type: ignore[arg-type]


def test_invalid_expression_rejected_by_next_run() -> None:
    with pytest.raises(CronParseError):
        next_run("61 * * * *", utc(2024, 1, 1))


def test_beyond_max_datetime_raises_value_error() -> None:
    with pytest.raises(ValueError, match="no run time found"):
        next_run("* * * * *", datetime.max.replace(tzinfo=UTC))
