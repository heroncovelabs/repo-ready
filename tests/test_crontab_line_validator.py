import pytest

from repo_ready.crontab_line_validator import (
    FIELD_NAMES,
    MACROS,
    CrontabEntry,
    CrontabError,
    CrontabIssue,
    expand_field,
    parse_crontab_line,
    validate_crontab,
)


# --- macros -----------------------------------------------------------------


@pytest.mark.parametrize("macro", sorted(MACROS))
def test_every_supported_macro_parses(macro: str) -> None:
    entry = parse_crontab_line(f"{macro} /usr/bin/job")
    assert entry == CrontabEntry(schedule=macro, command="/usr/bin/job")
    assert entry.is_macro
    assert entry.fields == ()


def test_daily_and_hourly_macros_are_supported() -> None:
    assert {"@daily", "@hourly"} <= MACROS


def test_macro_command_keeps_internal_whitespace() -> None:
    entry = parse_crontab_line("  @hourly   run  --flag  value  \n")
    assert entry is not None
    assert entry.command == "run  --flag  value"


@pytest.mark.parametrize("line", ["@every_minute job", "@Daily job", "@ job"])
def test_unknown_macro_is_rejected(line: str) -> None:
    with pytest.raises(CrontabError, match="unknown macro"):
        parse_crontab_line(line)


@pytest.mark.parametrize("line", ["@daily", "@hourly   ", "\t@reboot\t"])
def test_macro_without_command_is_rejected(line: str) -> None:
    with pytest.raises(CrontabError, match="missing command"):
        parse_crontab_line(line)


# --- five-field schedules ---------------------------------------------------


def test_all_stars_expand_to_full_ranges() -> None:
    entry = parse_crontab_line("* * * * * echo hi")
    assert entry is not None
    assert not entry.is_macro
    assert entry.schedule == "* * * * *"
    assert entry.command == "echo hi"
    assert entry.fields == (
        tuple(range(60)),
        tuple(range(24)),
        tuple(range(1, 32)),
        tuple(range(1, 13)),
        tuple(range(7)),
    )


def test_complex_schedule_expands_deterministically() -> None:
    entry = parse_crontab_line("*/15 9-17/4 1,15,31 jan-mar,DEC Mon-Fri /bin/poll >/dev/null 2>&1")
    assert entry is not None
    assert entry.fields == (
        (0, 15, 30, 45),
        (9, 13, 17),
        (1, 15, 31),
        (1, 2, 3, 12),
        (1, 2, 3, 4, 5),
    )
    assert entry.command == "/bin/poll >/dev/null 2>&1"


def test_schedule_is_normalised_to_single_spaces() -> None:
    entry = parse_crontab_line("0\t0  1 1   0   cmd")
    assert entry is not None
    assert entry.schedule == "0 0 1 1 0"


def test_entries_are_equal_for_equal_input() -> None:
    line = "5 4 * * sun backup"
    assert parse_crontab_line(line) == parse_crontab_line(line)


@pytest.mark.parametrize("line", ["", "   ", "\n", "# comment", "   # 0 0 * * * x", "#@daily x"])
def test_blank_and_comment_lines_return_none(line: str) -> None:
    assert parse_crontab_line(line) is None


@pytest.mark.parametrize("line", ["*", "* * * *", "* * * * *", "0 0 1 1 0"])
def test_too_few_tokens_are_rejected(line: str) -> None:
    with pytest.raises(CrontabError, match="expected 5 time fields and a command"):
        parse_crontab_line(line)


@pytest.mark.parametrize(
    ("line", "field"),
    [
        ("60 * * * * cmd", "minute"),
        ("* 24 * * * cmd", "hour"),
        ("* * 0 * * cmd", "day of month"),
        ("* * 32 * * cmd", "day of month"),
        ("* * * 0 * cmd", "month"),
        ("* * * 13 * cmd", "month"),
        ("* * * * 8 cmd", "day of week"),
        ("0-60 * * * * cmd", "minute"),
        ("1,2,99 * * * * cmd", "minute"),
    ],
)
def test_out_of_range_values_are_rejected(line: str, field: str) -> None:
    with pytest.raises(CrontabError, match=f"^{field}: value .* out of range"):
        parse_crontab_line(line)


def test_non_string_line_is_rejected() -> None:
    with pytest.raises(CrontabError, match="must be a str"):
        parse_crontab_line(None)  # type: ignore[arg-type]


def test_error_is_a_value_error() -> None:
    assert issubclass(CrontabError, ValueError)


# --- expand_field -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "field", "expected"),
    [
        ("0", "minute", (0,)),
        ("59", "minute", (59,)),
        ("00", "minute", (0,)),
        ("23", "hour", (23,)),
        ("1", "day of month", (1,)),
        ("31", "day of month", (31,)),
        ("12", "month", (12,)),
        ("5-5", "hour", (5,)),
        ("3,1,2,1", "minute", (1, 2, 3)),
        ("*/30", "minute", (0, 30)),
        ("*/100", "minute", (0,)),
        ("10-20/5", "minute", (10, 15, 20)),
        ("jan", "month", (1,)),
        ("JUL-sep", "month", (7, 8, 9)),
        ("sun", "day of week", (0,)),
        ("7", "day of week", (0,)),
        ("0,7", "day of week", (0,)),
        ("5-7", "day of week", (0, 5, 6)),
        ("sat", "day of week", (6,)),
    ],
)
def test_expand_field_valid(text: str, field: str, expected: tuple[int, ...]) -> None:
    assert expand_field(text, field) == expected


@pytest.mark.parametrize(
    ("text", "field", "message"),
    [
        ("", "minute", "empty field"),
        ("1,,2", "minute", "empty list item"),
        ("1,", "minute", "empty list item"),
        ("a", "minute", "invalid value"),
        ("-1", "minute", "invalid value"),
        ("1-", "minute", "invalid value"),
        ("1-2-3", "minute", "invalid value"),
        ("1.5", "minute", "invalid value"),
        ("+1", "minute", "invalid value"),
        ("١", "minute", "invalid value"),
        ("jan", "minute", "invalid value"),
        ("mon", "month", "invalid value"),
        ("sunday", "day of week", "invalid value"),
        ("10-5", "hour", "range start exceeds end"),
        ("dec-jan", "month", "range start exceeds end"),
        ("*/0", "minute", "step must be at least 1"),
        ("*/", "minute", "invalid step"),
        ("*/x", "minute", "invalid step"),
        ("*/-1", "minute", "invalid step"),
        ("1-5/2/3", "minute", "invalid step"),
        ("5/2", "minute", "step requires"),
        ("**", "minute", "invalid value"),
    ],
)
def test_expand_field_invalid(text: str, field: str, message: str) -> None:
    with pytest.raises(CrontabError, match=message):
        expand_field(text, field)


def test_expand_field_rejects_unknown_field() -> None:
    with pytest.raises(CrontabError, match="unknown field 'second'"):
        expand_field("0", "second")


def test_field_names_order() -> None:
    assert FIELD_NAMES == ("minute", "hour", "day of month", "month", "day of week")


# --- validate_crontab -------------------------------------------------------


def test_validate_crontab_reports_issues_with_line_numbers() -> None:
    text = "\n".join(
        [
            "# backups",
            "@daily /usr/bin/backup",
            "",
            "61 * * * * bad-minute",
            "*/5 * * * * ok",
            "@weekly",
            "* * * *",
        ]
    )
    assert validate_crontab(text) == [
        CrontabIssue(line=4, message="minute: value 61 out of range 0-59"),
        CrontabIssue(line=6, message="missing command after @weekly"),
        CrontabIssue(line=7, message="expected 5 time fields and a command, got 4 token(s)"),
    ]


def test_validate_crontab_clean_input_has_no_issues() -> None:
    assert validate_crontab("@hourly a\n0 0 * * * b\n# c\n") == []
    assert validate_crontab("") == []
