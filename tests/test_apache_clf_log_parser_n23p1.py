from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.apache_clf_log_parser_n23p1 import (
    ClfParseError,
    ClfRecord,
    parse_clf_line,
    parse_clf_lines,
    parse_timestamp,
)

SAMPLE = (
    '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] '
    '"GET /apache_pb.gif HTTP/1.0" 200 2326'
)


def make_line(
    host: str = "127.0.0.1",
    timestamp: str = "10/Oct/2000:13:55:36 -0700",
    request: str = "GET /apache_pb.gif HTTP/1.0",
    status: str = "200",
    size: str = "2326",
) -> str:
    return f'{host} - - [{timestamp}] "{request}" {status} {size}'


def test_parses_canonical_example() -> None:
    assert parse_clf_line(SAMPLE) == ClfRecord(
        host="127.0.0.1",
        timestamp=datetime(
            2000, 10, 10, 13, 55, 36, tzinfo=timezone(timedelta(hours=-7))
        ),
        method="GET",
        path="/apache_pb.gif",
        protocol="HTTP/1.0",
        status=200,
        size=2326,
    )


def test_record_field_types() -> None:
    record = parse_clf_line(SAMPLE)
    assert isinstance(record.host, str)
    assert isinstance(record.timestamp, datetime)
    assert isinstance(record.status, int)
    assert isinstance(record.size, int)


def test_record_is_immutable() -> None:
    record = parse_clf_line(SAMPLE)
    with pytest.raises(AttributeError):
        record.status = 404  # type: ignore[misc]


def test_dash_size_means_zero_bytes() -> None:
    assert parse_clf_line(make_line(status="304", size="-")).size == 0


@pytest.mark.parametrize("line_ending", ["\n", "\r\n"])
def test_trailing_newline_is_ignored(line_ending: str) -> None:
    assert parse_clf_line(SAMPLE + line_ending) == parse_clf_line(SAMPLE)


@pytest.mark.parametrize(
    "host", ["192.168.0.1", "::1", "2001:db8::7", "example.com", "-"]
)
def test_accepts_various_hosts(host: str) -> None:
    assert parse_clf_line(make_line(host=host)).host == host


@pytest.mark.parametrize(
    "method", ["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"]
)
def test_accepts_methods(method: str) -> None:
    line = make_line(request=f"{method} /x HTTP/1.1")
    assert parse_clf_line(line).method == method


def test_path_keeps_query_string() -> None:
    line = make_line(request="GET /search?q=a%20b&page=2 HTTP/1.1")
    assert parse_clf_line(line).path == "/search?q=a%20b&page=2"


def test_ident_and_user_fields_are_accepted() -> None:
    line = (
        'host.example identd alice [01/Jan/2024:00:00:00 +0000] '
        '"GET / HTTP/2.0" 201 0'
    )
    record = parse_clf_line(line)
    assert record.host == "host.example"
    assert record.protocol == "HTTP/2.0"
    assert record.status == 201
    assert record.size == 0


@pytest.mark.parametrize("status", ["100", "200", "301", "404", "599"])
def test_status_code_bounds(status: str) -> None:
    assert parse_clf_line(make_line(status=status)).status == int(status)


def test_large_size() -> None:
    line = make_line(size="98765432101234")
    assert parse_clf_line(line).size == 98765432101234


def test_parsing_is_deterministic() -> None:
    assert parse_clf_line(SAMPLE) == parse_clf_line(SAMPLE)


# --- timestamps -------------------------------------------------------------


def test_timestamp_positive_offset_with_minutes() -> None:
    value = parse_timestamp("29/Feb/2024:23:59:59 +0530")
    assert value == datetime(
        2024, 2, 29, 23, 59, 59,
        tzinfo=timezone(timedelta(hours=5, minutes=30)),
    )
    assert value.utcoffset() == timedelta(hours=5, minutes=30)


def test_timestamp_negative_offset_with_minutes() -> None:
    value = parse_timestamp("01/Jan/2024:00:00:00 -0930")
    assert value.utcoffset() == -timedelta(hours=9, minutes=30)


def test_timestamp_utc_comparison() -> None:
    value = parse_timestamp("10/Oct/2000:13:55:36 -0700")
    assert value.astimezone(timezone.utc) == datetime(
        2000, 10, 10, 20, 55, 36, tzinfo=timezone.utc
    )


@pytest.mark.parametrize(
    ("month", "number"),
    [
        ("Jan", 1), ("Feb", 2), ("Mar", 3), ("Apr", 4), ("May", 5),
        ("Jun", 6), ("Jul", 7), ("Aug", 8), ("Sep", 9), ("Oct", 10),
        ("Nov", 11), ("Dec", 12),
    ],
)
def test_all_month_names(month: str, number: int) -> None:
    assert parse_timestamp(f"15/{month}/2023:12:00:00 +0000").month == number


@pytest.mark.parametrize(
    "value",
    [
        "",
        "10/Oct/2000:13:55:36",
        "10/Oct/2000 13:55:36 -0700",
        "10/oct/2000:13:55:36 -0700",
        "10/OCT/2000:13:55:36 -0700",
        "1/Oct/2000:13:55:36 -0700",
        "10/Oct/2000:13:55:36 0700",
        "10/Oct/2000:13:55:36 -07:00",
        "2000-10-10T13:55:36-07:00",
    ],
)
def test_timestamp_rejects_bad_shape(value: str) -> None:
    with pytest.raises(ClfParseError, match="invalid timestamp"):
        parse_timestamp(value)


def test_timestamp_rejects_unknown_month() -> None:
    with pytest.raises(ClfParseError, match="month"):
        parse_timestamp("10/Foo/2000:13:55:36 -0700")


@pytest.mark.parametrize(
    "value",
    [
        "31/Apr/2000:13:55:36 -0700",
        "29/Feb/2023:00:00:00 +0000",
        "00/Jan/2000:00:00:00 +0000",
        "10/Oct/2000:24:00:00 +0000",
        "10/Oct/2000:13:60:00 +0000",
        "10/Oct/2000:13:55:60 +0000",
    ],
)
def test_timestamp_rejects_out_of_range_values(value: str) -> None:
    with pytest.raises(ClfParseError, match="invalid timestamp"):
        parse_timestamp(value)


@pytest.mark.parametrize("offset", ["+2400", "-0060", "+9999"])
def test_timestamp_rejects_bad_offset(offset: str) -> None:
    with pytest.raises(ClfParseError, match="offset"):
        parse_timestamp(f"10/Oct/2000:13:55:36 {offset}")


def test_bad_timestamp_in_line_raises() -> None:
    with pytest.raises(ClfParseError, match="invalid timestamp"):
        parse_clf_line(make_line(timestamp="not a time"))


# --- invalid lines ----------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "garbage",
        SAMPLE + " extra",
        SAMPLE.replace("[", "").replace("]", ""),
        SAMPLE.replace('"', ""),
        "127.0.0.1 - [10/Oct/2000:13:55:36 -0700] \"GET / HTTP/1.0\" 200 1",
        "127.0.0.1  - - [10/Oct/2000:13:55:36 -0700] \"GET / HTTP/1.0\" 200 1",
        "127.0.0.1 - - [10/Oct/2000:13:55:36 -0700] \"GET / HTTP/1.0\" 200",
    ],
)
def test_rejects_non_clf_lines(line: str) -> None:
    with pytest.raises(ClfParseError, match="Common Log Format"):
        parse_clf_line(line)


@pytest.mark.parametrize(
    "request_line",
    ["", "GET", "GET /", "GET / HTTP/1.1 extra", "GET  / HTTP/1.1"],
)
def test_rejects_malformed_request_line(request_line: str) -> None:
    with pytest.raises(ClfParseError, match="request"):
        parse_clf_line(make_line(request=request_line))


@pytest.mark.parametrize("method", ["get", "G3T", "-", "GET!"])
def test_rejects_invalid_method(method: str) -> None:
    with pytest.raises(ClfParseError, match="invalid request method"):
        parse_clf_line(make_line(request=f"{method} / HTTP/1.1"))


@pytest.mark.parametrize("protocol", ["HTTP/1", "http/1.1", "FTP/1.0", "-"])
def test_rejects_invalid_protocol(protocol: str) -> None:
    with pytest.raises(ClfParseError, match="invalid request protocol"):
        parse_clf_line(make_line(request=f"GET / {protocol}"))


@pytest.mark.parametrize(
    "status", ["-", "99", "000", "600", "2000", "20a", "+20"]
)
def test_rejects_invalid_status(status: str) -> None:
    with pytest.raises(ClfParseError, match="invalid status code"):
        parse_clf_line(make_line(status=status))


@pytest.mark.parametrize("size", ["-1", "1.5", "abc", "--", "1e3"])
def test_rejects_invalid_size(size: str) -> None:
    with pytest.raises(ClfParseError, match="invalid response size"):
        parse_clf_line(make_line(size=size))


@pytest.mark.parametrize("value", [None, 42, b"bytes"])
def test_rejects_non_string_input(value: object) -> None:
    with pytest.raises(TypeError, match="line must be str"):
        parse_clf_line(value)  # type: ignore[arg-type]


def test_parse_error_is_value_error() -> None:
    assert issubclass(ClfParseError, ValueError)


# --- multiple lines ---------------------------------------------------------


def test_parse_lines_preserves_order_and_skips_blanks() -> None:
    lines = [
        make_line(request="GET /first HTTP/1.1") + "\n",
        "\n",
        "   ",
        make_line(request="POST /second HTTP/1.1", status="201", size="-"),
    ]
    records = parse_clf_lines(lines)
    assert [record.path for record in records] == ["/first", "/second"]
    assert [record.status for record in records] == [200, 201]
    assert records[1].size == 0


def test_parse_lines_accepts_generator() -> None:
    records = parse_clf_lines(SAMPLE for _ in range(3))
    assert len(records) == 3


def test_parse_lines_empty_input() -> None:
    assert parse_clf_lines([]) == []


def test_parse_lines_reports_line_number() -> None:
    with pytest.raises(ClfParseError, match=r"^line 3: invalid status code"):
        parse_clf_lines([SAMPLE, "", make_line(status="999")])


def test_parse_lines_rejects_non_string_item() -> None:
    with pytest.raises(TypeError):
        parse_clf_lines([SAMPLE, 7])  # type: ignore[list-item]
