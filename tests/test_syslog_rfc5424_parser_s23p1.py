import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.syslog_rfc5424_parser_s23p1 import (
    SDElement,
    SyslogMessage,
    SyslogParseError,
    decode_pri,
    parse_syslog,
)

RFC_EXAMPLE_1 = (
    "<34>1 2003-10-11T22:14:15.003Z mymachine.example.com su - ID47 - "
    "\N{ZERO WIDTH NO-BREAK SPACE}'su root' failed for lonvick on /dev/pts/8"
)
RFC_EXAMPLE_3 = (
    '<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 '
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"] '
    "An application event log entry..."
)


def build(
    pri="<13>",
    version="1",
    timestamp="2024-01-02T03:04:05Z",
    hostname="host",
    app_name="app",
    procid="42",
    msgid="ID1",
    sd="-",
    msg=" hello",
):
    return f"{pri}{version} {timestamp} {hostname} {app_name} {procid} {msgid} {sd}{msg}"


# --- happy paths -----------------------------------------------------------


def test_rfc_example_without_structured_data():
    parsed = parse_syslog(RFC_EXAMPLE_1)
    assert parsed == SyslogMessage(
        facility=4,
        severity=2,
        version=1,
        timestamp=datetime(2003, 10, 11, 22, 14, 15, 3000, tzinfo=timezone.utc),
        hostname="mymachine.example.com",
        app_name="su",
        procid=None,
        msgid="ID47",
        structured_data=(),
        message="'su root' failed for lonvick on /dev/pts/8",
    )
    assert parsed.priority == 34
    assert parsed.facility_name == "auth"
    assert parsed.severity_name == "crit"


def test_rfc_example_with_structured_data():
    parsed = parse_syslog(RFC_EXAMPLE_3)
    assert (parsed.facility, parsed.severity) == (20, 5)
    assert parsed.facility_name == "local4"
    assert parsed.severity_name == "notice"
    assert parsed.app_name == "evntslog"
    assert parsed.structured_data == (
        SDElement(
            "exampleSDID@32473",
            (("iut", "3"), ("eventSource", "Application"), ("eventID", "1011")),
        ),
    )
    assert parsed.message == "An application event log entry..."


def test_rfc_example_with_offset_timestamp_and_no_message():
    line = (
        "<165>1 2003-08-24T05:14:15.000003-07:00 192.0.2.1 myproc 8710 - "
        '[exampleSDID@32473 iut="3"][examplePriority@32473 class="high"]'
    )
    parsed = parse_syslog(line)
    assert parsed.timestamp == datetime(
        2003, 8, 24, 5, 14, 15, 3, tzinfo=timezone(timedelta(hours=-7))
    )
    assert parsed.hostname == "192.0.2.1"
    assert parsed.procid == "8710"
    assert parsed.msgid is None
    assert [element.sd_id for element in parsed.structured_data] == [
        "exampleSDID@32473",
        "examplePriority@32473",
    ]
    assert parsed.structured_data[1].params == (("class", "high"),)
    assert parsed.message is None


def test_all_nil_header_fields():
    parsed = parse_syslog("<0>1 - - - - - -")
    assert parsed == SyslogMessage(0, 0, 1, None, None, None, None, None, (), None)
    assert parsed.facility_name == "kern"
    assert parsed.severity_name == "emerg"


@pytest.mark.parametrize(
    ("pri", "facility", "severity"),
    [(0, 0, 0), (7, 0, 7), (8, 1, 0), (13, 1, 5), (191, 23, 7)],
)
def test_pri_decoding(pri, facility, severity):
    assert decode_pri(pri) == (facility, severity)
    parsed = parse_syslog(build(pri=f"<{pri}>"))
    assert (parsed.facility, parsed.severity, parsed.priority) == (facility, severity, pri)


def test_multi_digit_version():
    assert parse_syslog(build(version="123")).version == 123


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("1985-04-12T23:20:50.52Z", datetime(1985, 4, 12, 23, 20, 50, 520000, tzinfo=timezone.utc)),
        ("2024-02-29T00:00:00+05:30", datetime(2024, 2, 29, tzinfo=timezone(timedelta(hours=5, minutes=30)))),
        ("2024-12-31T23:59:59.999999-00:00", datetime(2024, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)),
    ],
)
def test_timestamps_are_timezone_aware(timestamp, expected):
    parsed = parse_syslog(build(timestamp=timestamp))
    assert parsed.timestamp == expected
    assert parsed.timestamp.utcoffset() == expected.utcoffset()


def test_empty_message_after_space():
    assert parse_syslog(build(msg=" ")).message == ""


def test_message_is_kept_verbatim():
    parsed = parse_syslog(build(msg="  spaced [not sd] - \tend\n"))
    assert parsed.message == " spaced [not sd] - \tend\n"


def test_only_leading_bom_is_removed():
    bom = "\N{ZERO WIDTH NO-BREAK SPACE}"
    assert parse_syslog(build(msg=f" {bom}caf\u00e9{bom}")).message == f"caf\u00e9{bom}"


def test_structured_data_escapes_and_spaces_in_values():
    sd = r'[meta@1 path="C:\\tmp" quote="say \"hi\"" bracket="a\]b" other="x\y" empty=""]'
    parsed = parse_syslog(build(sd=sd))
    assert parsed.structured_data == (
        SDElement(
            "meta@1",
            (
                ("path", "C:\\tmp"),
                ("quote", 'say "hi"'),
                ("bracket", "a]b"),
                ("other", "x\\y"),
                ("empty", ""),
            ),
        ),
    )
    assert parsed.message == "hello"


def test_structured_data_element_without_params():
    parsed = parse_syslog(build(sd="[timeQuality]", msg=""))
    assert parsed.structured_data == (SDElement("timeQuality", ()),)
    assert parsed.message is None


def test_header_field_length_limits_are_inclusive():
    parsed = parse_syslog(
        build(hostname="h" * 255, app_name="a" * 48, procid="p" * 128, msgid="m" * 32)
    )
    assert (len(parsed.hostname), len(parsed.app_name)) == (255, 48)
    assert (len(parsed.procid), len(parsed.msgid)) == (128, 32)


def test_parsing_is_deterministic_and_result_is_frozen():
    first = parse_syslog(RFC_EXAMPLE_3)
    assert first == parse_syslog(RFC_EXAMPLE_3)
    assert hash(first) == hash(parse_syslog(RFC_EXAMPLE_3))
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.hostname = "other"  # type: ignore[misc]


# --- error paths -----------------------------------------------------------


@pytest.mark.parametrize("value", [None, b"<13>1 - - - - - -", 13])
def test_non_string_input_raises_type_error(value):
    with pytest.raises(TypeError):
        parse_syslog(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-1, 192, 1000])
def test_decode_pri_out_of_range(value):
    with pytest.raises(SyslogParseError, match="outside"):
        decode_pri(value)


@pytest.mark.parametrize("value", [True, 1.0, "13"])
def test_decode_pri_rejects_non_int(value):
    with pytest.raises(TypeError):
        decode_pri(value)  # type: ignore[arg-type]


def test_parse_error_is_value_error():
    assert issubclass(SyslogParseError, ValueError)


def test_empty_message_raises():
    with pytest.raises(SyslogParseError, match="empty"):
        parse_syslog("")


@pytest.mark.parametrize(
    "line",
    [
        "13>1 - - - - - -",
        "<>1 - - - - - -",
        "<013>1 - - - - - -",
        "<1a>1 - - - - - -",
        "<1234>1 - - - - - -",
        "<13> - - - - - -",
        "<13>0 - - - - - -",
        "<13>1234 - - - - - -",
        "<13>1- - - - - -",
        "Oct 11 22:14:15 mymachine su: legacy BSD message",
    ],
)
def test_malformed_pri_or_version(line):
    with pytest.raises(SyslogParseError, match="PRI"):
        parse_syslog(line)


def test_pri_above_maximum():
    with pytest.raises(SyslogParseError, match="outside"):
        parse_syslog(build(pri="<192>"))


@pytest.mark.parametrize(
    "line",
    ["<13>1", "<13>1 -", "<13>1 - host app 1"],
)
def test_truncated_header(line):
    with pytest.raises(SyslogParseError, match="truncated"):
        parse_syslog(line)


def test_missing_structured_data():
    with pytest.raises(SyslogParseError, match="missing STRUCTURED-DATA"):
        parse_syslog("<13>1 - host app 1 ID1")


@pytest.mark.parametrize(
    "timestamp",
    [
        "2024-01-02",
        "2024-01-02T03:04:05",
        "2024-01-02 03:04:05Z",
        "2024-01-02t03:04:05z",
        "2024-01-02T03:04:05.1234567Z",
        "2024-01-02T03:04:05+0100",
        "2024-13-02T03:04:05Z",
        "2023-02-29T03:04:05Z",
        "2024-01-02T24:00:00Z",
        "2024-01-02T03:04:60Z",
        "2024-01-02T03:04:05+24:00",
        "",
    ],
)
def test_invalid_timestamps(timestamp):
    with pytest.raises(SyslogParseError, match="TIMESTAMP"):
        parse_syslog(build(timestamp=timestamp))


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("hostname", "h" * 256, "HOSTNAME is longer"),
        ("app_name", "a" * 49, "APP-NAME is longer"),
        ("procid", "p" * 129, "PROCID is longer"),
        ("msgid", "m" * 33, "MSGID is longer"),
        ("hostname", "", "HOSTNAME is empty"),
        ("msgid", "", "MSGID is empty"),
        ("app_name", "caf\u00e9", "APP-NAME contains"),
        ("procid", "1\t2", "PROCID contains"),
    ],
)
def test_invalid_header_fields(field, value, match):
    with pytest.raises(SyslogParseError, match=match):
        parse_syslog(build(**{field: value}))


@pytest.mark.parametrize(
    ("sd", "match"),
    [
        ("x", "must be '-' or start with '\\['"),
        ("[]", "empty SD-ID"),
        ("[ a=\"1\"]", "empty SD-ID"),
        ("[id", "not closed"),
        ('[id a="1"', "not closed"),
        ('[id a="1"]x', "followed by a space"),
        ("-x", "followed by a space"),
        ('[id a="1]', "unterminated PARAM-VALUE"),
        ('[id a=1]', "must be followed by '=\"'"),
        ("[id a]", "must be followed by '=\"'"),
        ('[id =\"1\"]', "empty PARAM-NAME"),
        ("[" + "i" * 33 + "]", "SD-ID .* is longer"),
        ('[id ' + "p" * 33 + '="1"]', "PARAM-NAME .* is longer"),
        ('[i"d]', "SD-ID .* invalid characters"),
        ("[caf\u00e9]", "SD-ID .* invalid characters"),
        ('[id a="1"][id b="2"]', "duplicate SD-ID 'id'"),
    ],
)
def test_invalid_structured_data(sd, match):
    with pytest.raises(SyslogParseError, match=match):
        parse_syslog(build(sd=sd, msg=""))
