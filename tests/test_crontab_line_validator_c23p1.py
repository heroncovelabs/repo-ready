import pytest

from repo_ready.crontab_line_validator_c23p1 import (
    MACROS,
    CrontabEntry,
    CrontabLineError,
    is_valid_crontab_line,
    parse_crontab_line,
)

ALL_HOURS = tuple(range(24))
ALL_DOMS = tuple(range(1, 32))
ALL_MONTHS = tuple(range(1, 13))
ALL_DOWS = tuple(range(7))


def test_five_field_wildcards() -> None:
    entry = parse_crontab_line("* * * * * /usr/bin/true")
    assert entry == CrontabEntry(
        macro=None,
        minute=tuple(range(60)),
        hour=ALL_HOURS,
        day_of_month=ALL_DOMS,
        month=ALL_MONTHS,
        day_of_week=ALL_DOWS,
        command="/usr/bin/true",
    )


def test_lists_ranges_and_steps() -> None:
    entry = parse_crontab_line("*/15 9-17/4 1,15,31 1-3 1-5 backup.sh --full")
    assert entry is not None
    assert entry.minute == (0, 15, 30, 45)
    assert entry.hour == (9, 13, 17)
    assert entry.day_of_month == (1, 15, 31)
    assert entry.month == (1, 2, 3)
    assert entry.day_of_week == (1, 2, 3, 4, 5)
    assert entry.command == "backup.sh --full"


def test_values_are_sorted_and_deduplicated() -> None:
    entry = parse_crontab_line("30,5,5,0-10/5 * * * * cmd")
    assert entry is not None
    assert entry.minute == (0, 5, 10, 30)


def test_boundary_values_accepted() -> None:
    entry = parse_crontab_line("0,59 0,23 1,31 1,12 0,6 cmd")
    assert entry is not None
    assert entry.minute == (0, 59)
    assert entry.hour == (0, 23)
    assert entry.day_of_month == (1, 31)
    assert entry.month == (1, 12)
    assert entry.day_of_week == (0, 6)


def test_day_of_week_seven_is_sunday() -> None:
    entry = parse_crontab_line("0 0 * * 7 cmd")
    assert entry is not None
    assert entry.day_of_week == (0,)
    entry = parse_crontab_line("0 0 * * 5-7 cmd")
    assert entry is not None
    assert entry.day_of_week == (0, 5, 6)


def test_month_and_day_names_case_insensitive() -> None:
    entry = parse_crontab_line("0 12 * JAN,mar-May Mon-fri cmd")
    assert entry is not None
    assert entry.month == (1, 3, 4, 5)
    assert entry.day_of_week == (1, 2, 3, 4, 5)


def test_command_keeps_internal_whitespace_and_trims_ends() -> None:
    entry = parse_crontab_line("  5  4 * * *   echo  'a  b' > /tmp/out  \n")
    assert entry is not None
    assert entry.minute == (5,)
    assert entry.hour == (4,)
    assert entry.command == "echo  'a  b' > /tmp/out"


def test_tabs_separate_fields() -> None:
    entry = parse_crontab_line("0\t1\t*\t*\t*\tcmd")
    assert entry is not None
    assert entry.hour == (1,)
    assert entry.command == "cmd"


def test_daily_macro() -> None:
    entry = parse_crontab_line("@daily /usr/local/bin/rotate-logs")
    assert entry == CrontabEntry(
        macro="@daily",
        minute=(0,),
        hour=(0,),
        day_of_month=ALL_DOMS,
        month=ALL_MONTHS,
        day_of_week=ALL_DOWS,
        command="/usr/local/bin/rotate-logs",
    )


def test_hourly_macro() -> None:
    entry = parse_crontab_line("@hourly ping -c1 example.invalid")
    assert entry is not None
    assert entry.macro == "@hourly"
    assert entry.minute == (0,)
    assert entry.hour == ALL_HOURS
    assert entry.command == "ping -c1 example.invalid"


def test_macro_matches_equivalent_schedule() -> None:
    for macro, expansion in MACROS.items():
        if expansion is None:
            continue
        from_macro = parse_crontab_line(f"{macro} cmd")
        from_fields = parse_crontab_line(f"{expansion} cmd")
        assert from_macro is not None and from_fields is not None
        assert from_macro.macro == macro
        assert (from_macro.minute, from_macro.hour, from_macro.day_of_month) == (
            from_fields.minute,
            from_fields.hour,
            from_fields.day_of_month,
        )
        assert (from_macro.month, from_macro.day_of_week) == (
            from_fields.month,
            from_fields.day_of_week,
        )


def test_macro_is_case_insensitive() -> None:
    entry = parse_crontab_line("@DAILY cmd")
    assert entry is not None
    assert entry.macro == "@daily"


def test_reboot_macro_has_no_schedule() -> None:
    entry = parse_crontab_line("@reboot /opt/start.sh")
    assert entry == CrontabEntry("@reboot", (), (), (), (), (), "/opt/start.sh")


@pytest.mark.parametrize("line", ["", "   ", "\n", "# comment", "   # 0 0 * * * cmd"])
def test_blank_and_comment_lines_return_none(line: str) -> None:
    assert parse_crontab_line(line) is None
    assert is_valid_crontab_line(line)


def test_parsing_is_deterministic() -> None:
    line = "*/7 */5 */3 */2 sun,sat cmd"
    assert parse_crontab_line(line) == parse_crontab_line(line)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("60 * * * * cmd", "minute: value 60 out of range 0-59"),
        ("* 24 * * * cmd", "hour: value 24 out of range 0-23"),
        ("* * 0 * * cmd", "day_of_month: value 0 out of range 1-31"),
        ("* * 32 * * cmd", "day_of_month: value 32 out of range 1-31"),
        ("* * * 0 * cmd", "month: value 0 out of range 1-12"),
        ("* * * 13 * cmd", "month: value 13 out of range 1-12"),
        ("* * * * 8 cmd", "day_of_week: value 8 out of range 0-7"),
        ("0-60 * * * * cmd", "minute: value 60 out of range 0-59"),
        ("* * * * 1,9 cmd", "day_of_week: value 9 out of range 0-7"),
    ],
)
def test_out_of_range_fields_rejected(line: str, message: str) -> None:
    with pytest.raises(CrontabLineError, match=f"^{message}$"):
        parse_crontab_line(line)
    assert not is_valid_crontab_line(line)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("* * * * *", "missing command"),
        ("@daily", "missing command"),
        ("@daily   ", "missing command"),
        ("* * * *", "expected 5 schedule fields"),
        ("@every_5m cmd", "unknown macro"),
        ("@ cmd", "unknown macro"),
        ("*/0 * * * * cmd", "step must be a positive integer"),
        ("*/ * * * * cmd", "step must be a positive integer"),
        ("*/-2 * * * * cmd", "step must be a positive integer"),
        ("*/١ * * * * cmd", "step must be a positive integer"),
        ("5/10 * * * * cmd", "step requires"),
        ("10-5 * * * * cmd", "range start exceeds end"),
        ("1,,2 * * * * cmd", "empty list item"),
        ("1, * * * * cmd", "empty list item"),
        ("a * * * * cmd", "minute: invalid value 'a'"),
        ("-1 * * * * cmd", "minute: invalid value ''"),
        ("1-2-3 * * * * cmd", "minute: invalid value '2-3'"),
        ("* * * * mon- cmd", "day_of_week: invalid value ''"),
        ("* * * * jan cmd", "day_of_week: invalid value 'jan'"),
        ("* * mon * * cmd", "day_of_month: invalid value 'mon'"),
        ("١ * * * * cmd", "minute: invalid value"),
        ("* * * * * cmd\n* * * * * other", "embedded line breaks"),
        ("* * * * * cmd\rother", "embedded line breaks"),
    ],
)
def test_malformed_lines_rejected(line: str, message: str) -> None:
    with pytest.raises(CrontabLineError, match=message):
        parse_crontab_line(line)
    assert not is_valid_crontab_line(line)


def test_error_is_value_error() -> None:
    assert issubclass(CrontabLineError, ValueError)


@pytest.mark.parametrize("value", [None, 5, b"* * * * * cmd", ["@daily", "cmd"]])
def test_non_string_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="line must be a str"):
        parse_crontab_line(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        is_valid_crontab_line(value)  # type: ignore[arg-type]
