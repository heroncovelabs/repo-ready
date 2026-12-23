from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retry_header_after_parser_m23p1 import (
    RetryAfter,
    RetryAfterError,
    parse_http_date,
    parse_retry_after,
)

UTC = timezone.utc
NOW = datetime(1994, 11, 6, 8, 49, 0, tzinfo=UTC)
TARGET = datetime(1994, 11, 6, 8, 49, 37, tzinfo=UTC)


# --- delta-seconds -----------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "seconds"),
    [("0", 0), ("1", 1), ("120", 120), ("007", 7), ("86400", 86400)],
)
def test_delta_seconds(header, seconds):
    result = parse_retry_after(header, NOW)
    assert result == RetryAfter(
        delay_seconds=seconds,
        retry_at=NOW + timedelta(seconds=seconds),
        is_http_date=False,
    )


def test_delta_seconds_strips_surrounding_whitespace():
    assert parse_retry_after(" \t30 ", NOW).delay_seconds == 30


def test_delta_seconds_out_of_range():
    with pytest.raises(RetryAfterError, match="out of range"):
        parse_retry_after("9" * 30, NOW)


@pytest.mark.parametrize("header", ["-5", "+5"])
def test_signed_delta_seconds_rejected(header):
    with pytest.raises(RetryAfterError, match="unsigned"):
        parse_retry_after(header, NOW)


@pytest.mark.parametrize(
    "header", ["1.5", "1e3", "12 34", "0x10", "ten", "120s", "١٢"]
)
def test_malformed_values_rejected(header):
    with pytest.raises(RetryAfterError):
        parse_retry_after(header, NOW)


@pytest.mark.parametrize("header", ["", "   ", "\t"])
def test_empty_value_rejected(header):
    with pytest.raises(RetryAfterError, match="empty"):
        parse_retry_after(header, NOW)


# --- HTTP-date formats -------------------------------------------------------


@pytest.mark.parametrize(
    "header",
    [
        "Sun, 06 Nov 1994 08:49:37 GMT",
        "Sunday, 06-Nov-94 08:49:37 GMT",
        "Sun Nov  6 08:49:37 1994",
    ],
)
def test_all_http_date_formats(header):
    result = parse_retry_after(header, NOW)
    assert result == RetryAfter(delay_seconds=37, retry_at=TARGET, is_http_date=True)


def test_asctime_two_digit_day():
    assert parse_http_date("Thu Nov 17 08:49:37 1994", NOW) == datetime(
        1994, 11, 17, 8, 49, 37, tzinfo=UTC
    )


def test_http_date_result_is_utc_aware():
    parsed = parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT", NOW)
    assert parsed.tzinfo is UTC


def test_http_date_in_past_clamps_to_zero():
    later = NOW + timedelta(hours=1)
    result = parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", later)
    assert result == RetryAfter(delay_seconds=0, retry_at=later, is_http_date=True)


def test_http_date_equal_to_now_is_zero():
    result = parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", TARGET)
    assert result.delay_seconds == 0
    assert result.retry_at == TARGET


def test_http_date_partial_second_rounds_up():
    now = NOW.replace(microsecond=500_000)
    result = parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", now)
    assert result.delay_seconds == 37
    assert result.retry_at == TARGET


def test_http_date_multiple_days_ahead():
    result = parse_retry_after("Wed, 09 Nov 1994 08:49:00 GMT", NOW)
    assert result.delay_seconds == 3 * 86400


def test_leap_second_rolls_into_next_minute():
    assert parse_http_date("Sat, 31 Dec 2016 23:59:60 GMT", NOW) == datetime(
        2017, 1, 1, tzinfo=UTC
    )


def test_result_is_deterministic():
    header = "Sun, 06 Nov 1994 08:49:37 GMT"
    assert parse_retry_after(header, NOW) == parse_retry_after(header, NOW)


# --- RFC 850 two-digit years -------------------------------------------------


@pytest.mark.parametrize(
    ("header", "year"),
    [
        ("Tuesday, 01-Jan-30 00:00:00 GMT", 2030),
        ("Wednesday, 01-Jan-76 00:00:00 GMT", 2076),
        ("Saturday, 01-Jan-77 00:00:00 GMT", 1977),
        ("Thursday, 01-Jan-26 00:00:00 GMT", 2026),
    ],
)
def test_rfc850_year_resolution(header, year):
    now = datetime(2026, 12, 23, tzinfo=UTC)
    assert parse_http_date(header, now).year == year


# --- invalid HTTP-dates ------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("Sun, 06 Foo 1994 08:49:37 GMT", "unknown month"),
        ("Sun, 06 nov 1994 08:49:37 GMT", "unknown month"),
        ("Xyz, 06 Nov 1994 08:49:37 GMT", "unknown day"),
        ("Sunday, 06 Nov 1994 08:49:37 GMT", "not a valid HTTP-date"),
        ("Mon, 06 Nov 1994 08:49:37 GMT", "does not match"),
        ("Monday, 06-Nov-94 08:49:37 GMT", "does not match"),
        ("Sun, 31 Nov 1994 08:49:37 GMT", "invalid calendar"),
        ("Sun, 06 Nov 1994 24:00:00 GMT", "invalid calendar"),
        ("Sun, 06 Nov 1994 08:60:00 GMT", "invalid calendar"),
        ("Sun, 06 Nov 1994 08:49:61 GMT", "invalid calendar"),
        ("Sun, 06 Nov 1994 08:49:37 UTC", "not a valid HTTP-date"),
        ("Sun, 06 Nov 1994 08:49:37 +0000", "not a valid HTTP-date"),
        ("Sun, 6 Nov 1994 08:49:37 GMT", "not a valid HTTP-date"),
        ("Sun,  06 Nov 1994 08:49:37 GMT", "not a valid HTTP-date"),
        ("1994-11-06T08:49:37Z", "not a valid HTTP-date"),
        ("Sun Nov 6 08:49:37 1994", "not a valid HTTP-date"),
    ],
)
def test_invalid_http_dates(header, message):
    with pytest.raises(RetryAfterError, match=message):
        parse_retry_after(header, NOW)


def test_retry_after_error_is_value_error():
    assert issubclass(RetryAfterError, ValueError)


# --- clock and type validation -----------------------------------------------


def test_naive_clock_rejected():
    with pytest.raises(RetryAfterError, match="timezone-aware"):
        parse_retry_after("10", datetime(1994, 11, 6, 8, 49))


def test_non_utc_clock_rejected():
    plus_two = timezone(timedelta(hours=2))
    with pytest.raises(RetryAfterError, match="UTC"):
        parse_retry_after("10", datetime(1994, 11, 6, 10, 49, tzinfo=plus_two))


def test_zero_offset_clock_normalised_to_utc():
    zero = timezone(timedelta(0), "Z")
    result = parse_retry_after("10", datetime(1994, 11, 6, 8, 49, tzinfo=zero))
    assert result.retry_at == NOW + timedelta(seconds=10)
    assert result.retry_at.tzinfo is UTC


@pytest.mark.parametrize("value", [None, 10, b"10", 1.5])
def test_non_string_value_rejected(value):
    with pytest.raises(TypeError, match="value must be a str"):
        parse_retry_after(value, NOW)
    with pytest.raises(TypeError, match="value must be a str"):
        parse_http_date(value, NOW)


@pytest.mark.parametrize("now", [None, "1994-11-06", 784111777])
def test_non_datetime_clock_rejected(now):
    with pytest.raises(TypeError, match="now must be a datetime"):
        parse_retry_after("10", now)
