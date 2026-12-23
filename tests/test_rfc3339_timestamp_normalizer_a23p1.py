from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.rfc3339_timestamp_normalizer_a23p1 import (
    RFC3339Error,
    format_utc,
    normalize_rfc3339,
    parse_rfc3339,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2024-03-15T12:34:56Z", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56z", "2024-03-15T12:34:56Z"),
        ("2024-03-15t12:34:56Z", "2024-03-15T12:34:56Z"),
        ("2024-03-15 12:34:56Z", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56+00:00", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56-00:00", "2024-03-15T12:34:56Z"),
        ("2024-03-15T14:34:56+02:00", "2024-03-15T12:34:56Z"),
        ("2024-03-15T07:34:56-05:00", "2024-03-15T12:34:56Z"),
        ("2024-03-15T18:04:56+05:30", "2024-03-15T12:34:56Z"),
        ("2024-03-15T18:19:56+05:45", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56+23:59", "2024-03-14T12:35:56Z"),
        ("2024-03-15T12:34:56-23:59", "2024-03-16T12:33:56Z"),
    ],
)
def test_normalize_offsets(value: str, expected: str) -> None:
    assert normalize_rfc3339(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # Day rollover forwards and backwards.
        ("2024-03-15T23:30:00-01:00", "2024-03-16T00:30:00Z"),
        ("2024-03-15T00:30:00+01:00", "2024-03-14T23:30:00Z"),
        # Month and year rollover.
        ("2023-12-31T20:00:00-05:00", "2024-01-01T01:00:00Z"),
        ("2024-01-01T03:00:00+05:00", "2023-12-31T22:00:00Z"),
        # Leap day handling.
        ("2024-02-28T23:00:00-02:00", "2024-02-29T01:00:00Z"),
        ("2023-02-28T23:00:00-02:00", "2023-03-01T01:00:00Z"),
        ("2024-03-01T01:00:00+02:00", "2024-02-29T23:00:00Z"),
    ],
)
def test_normalize_calendar_rollover(value: str, expected: str) -> None:
    assert normalize_rfc3339(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2024-03-15T12:34:56.5Z", "2024-03-15T12:34:56.5Z"),
        ("2024-03-15T12:34:56.120Z", "2024-03-15T12:34:56.12Z"),
        ("2024-03-15T12:34:56.000Z", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56.123456Z", "2024-03-15T12:34:56.123456Z"),
        # Sub-microsecond digits are truncated, not rounded.
        ("2024-03-15T12:34:56.1234569Z", "2024-03-15T12:34:56.123456Z"),
        ("2024-03-15T12:34:56.9999999999Z", "2024-03-15T12:34:56.999999Z"),
        ("2024-03-15T13:34:56.000001+01:00", "2024-03-15T12:34:56.000001Z"),
    ],
)
def test_normalize_fractional_seconds(value: str, expected: str) -> None:
    assert normalize_rfc3339(value) == expected


def test_normalize_extreme_representable_years() -> None:
    assert normalize_rfc3339("0001-01-01T00:00:00Z") == "0001-01-01T00:00:00Z"
    assert normalize_rfc3339("0001-01-01T05:00:00+05:00") == "0001-01-01T00:00:00Z"
    assert normalize_rfc3339("9999-12-31T23:59:59.999999Z") == (
        "9999-12-31T23:59:59.999999Z"
    )
    assert normalize_rfc3339("0099-06-01T00:00:00Z") == "0099-06-01T00:00:00Z"


def test_normalize_is_idempotent() -> None:
    once = normalize_rfc3339("2024-03-15T18:04:56.250+05:30")
    assert once == "2024-03-15T12:34:56.25Z"
    assert normalize_rfc3339(once) == once


def test_parse_returns_aware_utc_datetime() -> None:
    parsed = parse_rfc3339("2024-03-15T14:34:56.75+02:00")
    assert parsed == datetime(2024, 3, 15, 12, 34, 56, 750000, tzinfo=timezone.utc)
    assert parsed.tzinfo is timezone.utc
    assert parsed.utcoffset() == timedelta(0)


def test_equivalent_instants_normalize_identically() -> None:
    values = [
        "2024-03-15T12:00:00Z",
        "2024-03-15T13:00:00+01:00",
        "2024-03-15T03:30:00-08:30",
        "2024-03-16T00:00:00+12:00",
    ]
    assert {normalize_rfc3339(value) for value in values} == {"2024-03-15T12:00:00Z"}


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "2024-03-15",
        "12:34:56Z",
        "2024-03-15T12:34:56",
        "2024-03-15T12:34Z",
        "2024-03-15T12:34:56.Z",
        "2024-03-15T12:34:56,5Z",
        "2024-03-15T12:34:56+0200",
        "2024-03-15T12:34:56+02",
        "2024-03-15T12:34:56 +02:00",
        "2024-03-15T12:34:56UTC",
        "2024-3-15T12:34:56Z",
        "24-03-15T12:34:56Z",
        "+2024-03-15T12:34:56Z",
        "2024-03-15X12:34:56Z",
        "2024-03-15T12:34:56ZZ",
        " 2024-03-15T12:34:56Z",
        "2024-03-15T12:34:56Z ",
        "2024-03-15T12:34:56Z\n",
        "2024-03-15  12:34:56Z",
        "٢٠٢٤-03-15T12:34:56Z",
    ],
)
def test_rejects_malformed_strings(value: str) -> None:
    with pytest.raises(RFC3339Error, match="not an RFC 3339 timestamp"):
        parse_rfc3339(value)


@pytest.mark.parametrize(
    "value",
    [
        "2024-13-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2024-01-00T00:00:00Z",
        "2024-04-31T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T00:60:00Z",
        "2024-01-01T00:00:61Z",
        "0000-01-01T00:00:00Z",
    ],
)
def test_rejects_out_of_range_fields(value: str) -> None:
    with pytest.raises(RFC3339Error, match="invalid date or time"):
        parse_rfc3339(value)


def test_rejects_leap_second() -> None:
    with pytest.raises(RFC3339Error, match="leap seconds are not supported"):
        parse_rfc3339("2016-12-31T23:59:60Z")


@pytest.mark.parametrize(
    "value",
    [
        "2024-03-15T12:34:56+24:00",
        "2024-03-15T12:34:56-24:00",
        "2024-03-15T12:34:56+05:60",
        "2024-03-15T12:34:56+99:99",
    ],
)
def test_rejects_invalid_offsets(value: str) -> None:
    with pytest.raises(RFC3339Error, match="invalid UTC offset"):
        parse_rfc3339(value)


@pytest.mark.parametrize(
    "value",
    [
        "0001-01-01T00:00:00+00:01",
        "9999-12-31T23:59:59-00:01",
    ],
)
def test_rejects_timestamps_outside_utc_range(value: str) -> None:
    with pytest.raises(RFC3339Error, match="out of range"):
        parse_rfc3339(value)


@pytest.mark.parametrize("value", [None, 1710506096, b"2024-03-15T12:34:56Z"])
def test_rejects_non_string_input(value: object) -> None:
    with pytest.raises(TypeError, match="timestamp must be a str"):
        parse_rfc3339(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalize_rfc3339(value)  # type: ignore[arg-type]


def test_error_is_a_value_error() -> None:
    assert issubclass(RFC3339Error, ValueError)
    with pytest.raises(ValueError):
        normalize_rfc3339("not a timestamp")


def test_format_utc_converts_aware_datetimes() -> None:
    tz = timezone(timedelta(hours=-3, minutes=-30))
    moment = datetime(2024, 3, 15, 9, 4, 56, 100000, tzinfo=tz)
    assert format_utc(moment) == "2024-03-15T12:34:56.1Z"
    assert format_utc(datetime(5, 1, 2, 3, 4, 5, tzinfo=timezone.utc)) == (
        "0005-01-02T03:04:05Z"
    )


def test_format_utc_rejects_naive_datetime() -> None:
    with pytest.raises(RFC3339Error, match="naive datetime"):
        format_utc(datetime(2024, 3, 15, 12, 34, 56))


def test_format_utc_rejects_out_of_range_conversion() -> None:
    moment = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(RFC3339Error, match="out of range"):
        format_utc(moment)


def test_format_utc_rejects_non_datetime() -> None:
    with pytest.raises(TypeError, match="moment must be a datetime"):
        format_utc("2024-03-15T12:34:56Z")  # type: ignore[arg-type]
