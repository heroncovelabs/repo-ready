from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.apache_clf_log_parser_a23p1_d23m2_120 import (
    ClfParseError,
    LogRecord,
    parse_clf_line,
    parse_clf_lines,
)

GOOD = '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /apache_pb.gif HTTP/1.0" 200 2326'


def test_parses_full_line() -> None:
    record = parse_clf_line(GOOD)
    assert record == LogRecord(
        host="127.0.0.1",
        timestamp=datetime(2000, 10, 10, 13, 55, 36, tzinfo=timezone(timedelta(hours=-7))),
        method="GET",
        path="/apache_pb.gif",
        status=200,
        size=2326,
    )


def test_dash_size_becomes_none() -> None:
    record = parse_clf_line('10.0.0.1 - - [01/Jan/2024:00:00:00 +0000] "HEAD /x HTTP/1.1" 304 -')
    assert record.size is None
    assert record.status == 304
    assert record.method == "HEAD"


def test_zero_size_is_zero_not_none() -> None:
    record = parse_clf_line('h - - [01/Jan/2024:00:00:00 +0000] "GET / HTTP/1.1" 204 0')
    assert record.size == 0


def test_positive_offset_timestamp() -> None:
    record = parse_clf_line('h - - [05/Mar/2021:08:09:10 +0530] "GET / HTTP/1.1" 200 1')
    assert record.timestamp == datetime(2021, 3, 5, 8, 9, 10, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert record.timestamp.utcoffset() == timedelta(hours=5, minutes=30)


def test_timestamp_is_timezone_aware() -> None:
    record = parse_clf_line(GOOD)
    assert record.timestamp.tzinfo is not None
    assert record.timestamp.utcoffset() == timedelta(hours=-7)


def test_request_without_protocol_is_accepted() -> None:
    record = parse_clf_line('h - - [01/Jan/2024:00:00:00 +0000] "POST /submit" 201 12')
    assert record.method == "POST"
    assert record.path == "/submit"


def test_asterisk_path_is_accepted() -> None:
    record = parse_clf_line('h - - [01/Jan/2024:00:00:00 +0000] "OPTIONS * HTTP/1.1" 200 0')
    assert record.path == "*"


def test_path_with_query_string_kept_verbatim() -> None:
    record = parse_clf_line('h - - [01/Jan/2024:00:00:00 +0000] "GET /a?b=c&d=e HTTP/1.1" 200 5')
    assert record.path == "/a?b=c&d=e"


def test_trailing_newline_is_ignored() -> None:
    assert parse_clf_line(GOOD + "\n") == parse_clf_line(GOOD)
    assert parse_clf_line(GOOD + "\r\n") == parse_clf_line(GOOD)


def test_status_boundaries() -> None:
    assert parse_clf_line('h - - [01/Jan/2024:00:00:00 +0000] "GET / HTTP/1.1" 100 0').status == 100
    assert parse_clf_line('h - - [01/Jan/2024:00:00:00 +0000] "GET / HTTP/1.1" 599 0').status == 599


@pytest.mark.parametrize("status", ["099", "600", "20", "2000", "abc", "-"])
def test_invalid_status_rejected(status: str) -> None:
    with pytest.raises(ClfParseError):
        parse_clf_line(f'h - - [01/Jan/2024:00:00:00 +0000] "GET / HTTP/1.1" {status} 0')


@pytest.mark.parametrize("size", ["-1", "1.5", "abc", "12x"])
def test_invalid_size_rejected(size: str) -> None:
    with pytest.raises(ClfParseError):
        parse_clf_line(f'h - - [01/Jan/2024:00:00:00 +0000] "GET / HTTP/1.1" 200 {size}')


@pytest.mark.parametrize(
    "request_line",
    ["GET", "get / HTTP/1.1", "GET relative HTTP/1.1", "GET  / HTTP/1.1", "GET / HTTP/1.1 extra", ""],
)
def test_invalid_request_rejected(request_line: str) -> None:
    with pytest.raises(ClfParseError):
        parse_clf_line(f'h - - [01/Jan/2024:00:00:00 +0000] "{request_line}" 200 0')


@pytest.mark.parametrize(
    "timestamp",
    [
        "32/Jan/2024:00:00:00 +0000",
        "01/Foo/2024:00:00:00 +0000",
        "01/jan/2024:00:00:00 +0000",
        "29/Feb/2023:00:00:00 +0000",
        "01/Jan/2024:24:00:00 +0000",
        "01/Jan/2024:00:00:00 +2400",
        "01/Jan/2024:00:00:00 +0060",
        "01-Jan-2024:00:00:00 +0000",
        "01/Jan/2024:00:00:00",
    ],
)
def test_invalid_timestamp_rejected(timestamp: str) -> None:
    with pytest.raises(ClfParseError):
        parse_clf_line(f'h - - [{timestamp}] "GET / HTTP/1.1" 200 0')


def test_leap_day_accepted() -> None:
    record = parse_clf_line('h - - [29/Feb/2024:12:00:00 +0000] "GET / HTTP/1.1" 200 0')
    assert record.timestamp.day == 29
    assert record.timestamp.month == 2


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "\n",
        "only-one-field",
        'h - - 01/Jan/2024:00:00:00 +0000 "GET / HTTP/1.1" 200 0',
        'h - - [01/Jan/2024:00:00:00 +0000] "GET / HTTP/1.1" 200',
        'h - - [01/Jan/2024:00:00:00 +0000] GET / HTTP/1.1 200 0',
    ],
)
def test_malformed_lines_rejected(line: str) -> None:
    with pytest.raises(ClfParseError):
        parse_clf_line(line)


def test_non_string_raises_type_error() -> None:
    with pytest.raises(TypeError):
        parse_clf_line(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_clf_line(b"bytes")  # type: ignore[arg-type]


def test_clf_error_is_value_error() -> None:
    assert issubclass(ClfParseError, ValueError)


def test_parse_lines_returns_records_in_order() -> None:
    second = '10.0.0.2 - bob [11/Oct/2000:01:02:03 +0000] "POST /login HTTP/1.1" 302 -'
    records = parse_clf_lines([GOOD, second])
    assert [r.host for r in records] == ["127.0.0.1", "10.0.0.2"]
    assert records[1].size is None


def test_parse_lines_empty_input_gives_empty_list() -> None:
    assert parse_clf_lines([]) == []


def test_parse_lines_reports_failing_line_number() -> None:
    with pytest.raises(ClfParseError, match="line 2"):
        parse_clf_lines([GOOD, "garbage"])


def test_parse_lines_rejects_blank_line() -> None:
    with pytest.raises(ClfParseError, match="line 1"):
        parse_clf_lines([""])
