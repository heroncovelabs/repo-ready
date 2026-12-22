from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retry_header_after_parser import (
    RetryAfter,
    RetryAfterError,
    parse_http_date,
    parse_retry_after,
)

NOW = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
EXPECTED = datetime(2026, 12, 22, 12, 2, 0, tzinfo=timezone.utc)


# --- delay-seconds -----------------------------------------------------------


def test_delay_seconds() -> None:
    result = parse_retry_after("120", NOW)
    assert result == RetryAfter(kind="delay-seconds", delay_seconds=120, retry_at=EXPECTED)


def test_delay_seconds_zero() -> None:
    result = parse_retry_after("0", NOW)
    assert result.delay_seconds == 0
    assert result.retry_at == NOW


def test_delay_seconds_leading_zeros() -> None:
    assert parse_retry_after("0007", NOW).delay_seconds == 7


def test_surrounding_whitespace_is_ignored() -> None:
    assert parse_retry_after(" \t120\t ", NOW).retry_at == EXPECTED


def test_delay_seconds_too_large_for_datetime() -> None:
    with pytest.raises(RetryAfterError, match="out of range"):
        parse_retry_after("9" * 30, NOW)


@pytest.mark.parametrize(
    "value",
    ["-1", "+5", "1.5", "1e3", "12 s", "1 2", "0x10", "١٢", "１２", "\n120"],
)
def test_invalid_delay_seconds(value: str) -> None:
    with pytest.raises(RetryAfterError):
        parse_retry_after(value, NOW)


# --- HTTP-date formats -------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "Tue, 22 Dec 2026 12:02:00 GMT",
        "Tuesday, 22-Dec-26 12:02:00 GMT",
        "Tue Dec 22 12:02:00 2026",
    ],
)
def test_http_date_formats(value: str) -> None:
    result = parse_retry_after(value, NOW)
    assert result == RetryAfter(kind="http-date", delay_seconds=120, retry_at=EXPECTED)


def test_asctime_single_digit_day_is_space_padded() -> None:
    expected = datetime(1994, 11, 6, 8, 49, 37, tzinfo=timezone.utc)
    assert parse_http_date("Sun Nov  6 08:49:37 1994", NOW) == expected


def test_rfc7231_reference_dates_agree() -> None:
    expected = datetime(1994, 11, 6, 8, 49, 37, tzinfo=timezone.utc)
    assert parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT", NOW) == expected
    assert parse_http_date("Sunday, 06-Nov-94 08:49:37 GMT", NOW) == expected


def test_http_date_in_past_clamps_delay_to_zero() -> None:
    result = parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", NOW)
    assert result.kind == "http-date"
    assert result.delay_seconds == 0
    assert result.retry_at == datetime(1994, 11, 6, 8, 49, 37, tzinfo=timezone.utc)


def test_http_date_equal_to_now_has_zero_delay() -> None:
    assert parse_retry_after("Tue, 22 Dec 2026 12:00:00 GMT", NOW).delay_seconds == 0


def test_fractional_delay_rounds_up() -> None:
    now = NOW + timedelta(microseconds=250_000)
    result = parse_retry_after("Tue, 22 Dec 2026 12:00:10 GMT", now)
    assert result.delay_seconds == 10


def test_leap_day_is_accepted() -> None:
    expected = datetime(2028, 2, 29, 0, 0, 0, tzinfo=timezone.utc)
    assert parse_http_date("Tue, 29 Feb 2028 00:00:00 GMT", NOW) == expected


# --- RFC 850 two-digit years -------------------------------------------------


@pytest.mark.parametrize(
    ("value", "year"),
    [
        ("Wednesday, 01-Jan-76 00:00:00 GMT", 2076),  # exactly 50 years ahead
        ("Saturday, 01-Jan-77 00:00:00 GMT", 1977),  # more than 50 years ahead
        ("Saturday, 01-Jan-00 00:00:00 GMT", 2000),
        ("Friday, 31-Dec-99 00:00:00 GMT", 1999),
    ],
)
def test_rfc850_two_digit_year_window(value: str, year: int) -> None:
    assert parse_http_date(value, NOW).year == year


def test_rfc850_year_window_follows_clock() -> None:
    now = datetime(2090, 1, 1, tzinfo=timezone.utc)
    assert parse_http_date("Saturday, 01-Jan-95 00:00:00 GMT", now).year == 2095
    assert parse_http_date("Saturday, 01-Jan-77 00:00:00 GMT", NOW).year == 1977


# --- invalid HTTP-dates ------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "tue, 22 Dec 2026 12:02:00 GMT",  # case-sensitive weekday
        "Tue, 22 dec 2026 12:02:00 GMT",  # case-sensitive month
        "Tue, 22 Dec 2026 12:02:00 UTC",  # zone must be GMT
        "Tue, 22 Dec 2026 12:02:00 +0000",
        "Tue, 22 Dec 2026 12:02 GMT",  # missing seconds
        "Tue, 2 Dec 2026 12:02:00 GMT",  # IMF day must be two digits
        "Tue,  22 Dec 2026 12:02:00 GMT",  # extra internal space
        "Tue, 22 Dec 26 12:02:00 GMT",  # IMF year must be four digits
        "Tues, 22 Dec 2026 12:02:00 GMT",
        "Tue, 22-Dec-26 12:02:00 GMT",  # RFC 850 needs the long weekday
        "Tuesday, 22-Dec-2026 12:02:00 GMT",
        "Tue Dec 22 12:02:00 2026 GMT",
        "Tue Dec 2 12:02:00 2026",  # asctime day must be space-padded
        "2026-12-22T12:02:00Z",
        "soon",
        "Tue, 22 Dec 2026 12:02:00 GMT, 120",
    ],
)
def test_malformed_http_date(value: str) -> None:
    with pytest.raises(RetryAfterError, match="neither delay-seconds nor HTTP-date"):
        parse_retry_after(value, NOW)


@pytest.mark.parametrize(
    "value",
    [
        "Wed, 31 Feb 2026 00:00:00 GMT",  # no such day
        "Sun, 29 Feb 2026 00:00:00 GMT",  # 2026 is not a leap year
        "Tue, 22 Dec 2026 24:00:00 GMT",
        "Tue, 22 Dec 2026 12:60:00 GMT",
        "Tue, 22 Dec 2026 12:00:60 GMT",  # leap seconds are not representable
        "Mon, 01 Jan 0000 00:00:00 GMT",
    ],
)
def test_impossible_calendar_date(value: str) -> None:
    with pytest.raises(RetryAfterError, match="not a valid calendar date"):
        parse_retry_after(value, NOW)


@pytest.mark.parametrize(
    "value",
    [
        "Mon, 22 Dec 2026 12:02:00 GMT",
        "Monday, 22-Dec-26 12:02:00 GMT",
        "Mon Dec 22 12:02:00 2026",
    ],
)
def test_weekday_mismatch(value: str) -> None:
    with pytest.raises(RetryAfterError, match="weekday does not match"):
        parse_retry_after(value, NOW)


# --- argument validation -----------------------------------------------------


@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_empty_value(value: str) -> None:
    with pytest.raises(RetryAfterError, match="empty"):
        parse_retry_after(value, NOW)


@pytest.mark.parametrize("value", [None, 120, b"120", 1.5])
def test_non_string_value(value: object) -> None:
    with pytest.raises(TypeError, match="must be str"):
        parse_retry_after(value, NOW)  # type: ignore[arg-type]


def test_non_string_http_date() -> None:
    with pytest.raises(TypeError, match="must be str"):
        parse_http_date(None, NOW)  # type: ignore[arg-type]


def test_naive_clock_is_rejected() -> None:
    with pytest.raises(RetryAfterError, match="timezone-aware"):
        parse_retry_after("120", datetime(2026, 12, 22, 12, 0, 0))


def test_non_utc_clock_is_rejected() -> None:
    now = datetime(2026, 12, 22, 13, 0, 0, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(RetryAfterError, match="must be in UTC"):
        parse_retry_after("120", now)


@pytest.mark.parametrize("now", [None, "2026-12-22T12:00:00Z", 0])
def test_non_datetime_clock_is_rejected(now: object) -> None:
    with pytest.raises(TypeError, match="now must be datetime"):
        parse_retry_after("120", now)  # type: ignore[arg-type]


def test_zero_offset_tzinfo_is_normalised_to_utc() -> None:
    now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone(timedelta(0), "Z"))
    result = parse_retry_after("120", now)
    assert result.retry_at == EXPECTED
    assert result.retry_at.tzinfo is timezone.utc


# --- determinism -------------------------------------------------------------


def test_repeated_parsing_is_deterministic() -> None:
    values = ["120", "Tue, 22 Dec 2026 12:02:00 GMT", "Tue Dec 22 12:02:00 2026"]
    first = [parse_retry_after(value, NOW) for value in values]
    second = [parse_retry_after(value, NOW) for value in values]
    assert first == second


def test_result_is_immutable() -> None:
    result = parse_retry_after("120", NOW)
    with pytest.raises(AttributeError):
        result.delay_seconds = 5  # type: ignore[misc]
