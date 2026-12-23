from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.apache_clf_log_parser_a23p2_d23m2_109 import (
    ClfParseError,
    ClfRecord,
    parse_clf_line,
    parse_clf_lines,
    parse_clf_timestamp,
)

SAMPLE = (
    '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] '
    '"GET /apache_pb.gif HTTP/1.0" 200 2326'
)


def _line(
    *,
    host: str = "127.0.0.1",
    ident: str = "-",
    user: str = "frank",
    timestamp: str = "10/Oct/2000:13:55:36 -0700",
    request: str = "GET /index.html HTTP/1.1",
    status: str = "200",
    size: str = "512",
) -> str:
    return f'{host} {ident} {user} [{timestamp}] "{request}" {status} {size}'


def test_parses_canonical_example() -> None:
    record = parse_clf_line(SAMPLE)
    assert record == ClfRecord(
        host="127.0.0.1",
        ident=None,
        user="frank",
        timestamp=datetime(
            2000, 10, 10, 13, 55, 36, tzinfo=timezone(-timedelta(hours=7))
        ),
        method="GET",
        path="/apache_pb.gif",
        protocol="HTTP/1.0",
        status=200,
        size=2326,
    )


def test_timestamp_is_timezone_aware_and_comparable() -> None:
    record = parse_clf_line(SAMPLE)
    assert record.timestamp.utcoffset() == timedelta(hours=-7)
    assert record.timestamp == datetime(
        2000, 10, 10, 20, 55, 36, tzinfo=timezone.utc
    )


def test_dash_size_means_zero_bytes() -> None:
    assert parse_clf_line(_line(size="-")).size == 0


def test_dash_ident_and_user_become_none() -> None:
    record = parse_clf_line(_line(ident="-", user="-"))
    assert record.ident is None
    assert record.user is None


def test_ident_and_user_preserved() -> None:
    record = parse_clf_line(_line(ident="ident1", user="alice"))
    assert record.ident == "ident1"
    assert record.user == "alice"


def test_hostname_and_ipv6_hosts() -> None:
    assert parse_clf_line(_line(host="example.com")).host == "example.com"
    assert parse_clf_line(_line(host="2001:db8::1")).host == "2001:db8::1"


def test_request_without_protocol() -> None:
    record = parse_clf_line(_line(request="GET /old"))
    assert (record.method, record.path, record.protocol) == ("GET", "/old", None)


def test_path_with_query_string_and_escaped_quote() -> None:
    record = parse_clf_line(_line(request='POST /s?q=a\\"b&x=1 HTTP/2.0'))
    assert record.method == "POST"
    assert record.path == '/s?q=a\\"b&x=1'
    assert record.protocol == "HTTP/2.0"


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        (
            "01/Jan/2024:00:00:00 +0000",
            datetime(2024, 1, 1, tzinfo=timezone.utc),
        ),
        (
            "29/Feb/2024:23:59:59 +0530",
            datetime(
                2024, 2, 29, 23, 59, 59,
                tzinfo=timezone(timedelta(hours=5, minutes=30)),
            ),
        ),
        (
            "31/Dec/1999:12:00:00 -1200",
            datetime(1999, 12, 31, 12, tzinfo=timezone(timedelta(hours=-12))),
        ),
    ],
)
def test_parse_timestamp_variants(timestamp: str, expected: datetime) -> None:
    result = parse_clf_timestamp(timestamp)
    assert result == expected
    assert result.utcoffset() == expected.utcoffset()


@pytest.mark.parametrize("status", ["100", "204", "304", "404", "599"])
def test_valid_status_codes(status: str) -> None:
    assert parse_clf_line(_line(status=status)).status == int(status)


def test_trailing_newline_tolerated() -> None:
    assert parse_clf_line(SAMPLE + "\r\n") == parse_clf_line(SAMPLE)


def test_parse_is_deterministic() -> None:
    assert parse_clf_line(SAMPLE) == parse_clf_line(SAMPLE)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "garbage",
        SAMPLE + " extra",
        " " + SAMPLE,
        '127.0.0.1 - frank 10/Oct/2000:13:55:36 -0700 "GET / HTTP/1.0" 200 1',
        '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] GET / HTTP/1.0 200 1',
        '127.0.0.1 - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.0" 200 1',
        '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.0" 200',
    ],
)
def test_rejects_malformed_lines(line: str) -> None:
    with pytest.raises(ClfParseError, match="Common Log Format"):
        parse_clf_line(line)


@pytest.mark.parametrize(
    ("timestamp", "message"),
    [
        ("10/Foo/2000:13:55:36 -0700", "invalid month"),
        ("10/oct/2000:13:55:36 -0700", "invalid month"),
        ("32/Oct/2000:13:55:36 -0700", "invalid timestamp"),
        ("29/Feb/2023:13:55:36 -0700", "invalid timestamp"),
        ("10/Oct/2000:24:00:00 -0700", "invalid timestamp"),
        ("10/Oct/2000:13:55:36", "invalid timestamp"),
        ("2000-10-10T13:55:36Z", "invalid timestamp"),
        ("10/Oct/2000:13:55:36 +2400", "invalid UTC offset"),
        ("10/Oct/2000:13:55:36 +0060", "invalid UTC offset"),
    ],
)
def test_rejects_invalid_timestamps(timestamp: str, message: str) -> None:
    with pytest.raises(ClfParseError, match=message):
        parse_clf_line(_line(timestamp=timestamp))


@pytest.mark.parametrize(
    ("request_line", "message"),
    [
        ("", "invalid request line"),
        ("-", "invalid request line"),
        ("GET", "invalid request line"),
        ("GET  / HTTP/1.0", "invalid request line"),
        ("GET / HTTP/1.0 extra", "invalid request line"),
        ("get / HTTP/1.0", "invalid request method"),
        ("G@T / HTTP/1.0", "invalid request method"),
        ("GET / FTP/1.0", "invalid request protocol"),
        ("GET / HTTP/", "invalid request protocol"),
    ],
)
def test_rejects_invalid_requests(request_line: str, message: str) -> None:
    with pytest.raises(ClfParseError, match=message):
        parse_clf_line(_line(request=request_line))


@pytest.mark.parametrize(
    ("status", "message"),
    [
        ("-", "invalid status code"),
        ("20", "invalid status code"),
        ("2000", "invalid status code"),
        ("abc", "invalid status code"),
        ("٢٠٠", "invalid status code"),
        ("099", "out of range"),
        ("600", "out of range"),
    ],
)
def test_rejects_invalid_status(status: str, message: str) -> None:
    with pytest.raises(ClfParseError, match=message):
        parse_clf_line(_line(status=status))


@pytest.mark.parametrize("size", ["-1", "1.5", "abc", "١٢"])
def test_rejects_invalid_size(size: str) -> None:
    with pytest.raises(ClfParseError, match="invalid byte size"):
        parse_clf_line(_line(size=size))


def test_rejects_non_string_input() -> None:
    with pytest.raises(ClfParseError, match="must be a str"):
        parse_clf_line(b"bytes")  # type: ignore[arg-type]


def test_parse_error_is_value_error() -> None:
    assert issubclass(ClfParseError, ValueError)


def test_parse_lines_preserves_order_and_skips_blanks() -> None:
    lines = [
        _line(request="GET /first HTTP/1.1"),
        "",
        "   \n",
        _line(request="GET /second HTTP/1.1", size="-"),
    ]
    records = parse_clf_lines(lines)
    assert [record.path for record in records] == ["/first", "/second"]
    assert records[1].size == 0


def test_parse_lines_empty_input() -> None:
    assert parse_clf_lines([]) == []


def test_parse_lines_accepts_iterator() -> None:
    records = parse_clf_lines(iter([SAMPLE + "\n"]))
    assert records == [parse_clf_line(SAMPLE)]


def test_parse_lines_reports_line_number() -> None:
    with pytest.raises(ClfParseError, match=r"^line 3: status code out of range: 999$"):
        parse_clf_lines([SAMPLE, "", _line(status="999")])
