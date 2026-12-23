from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retry_header_after_parser_c23p1 import (
    RetryAfterError,
    parse_retry_after,
)

UTC = timezone.utc
NOW = datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0", 0),
        ("1", 1),
        ("120", 120),
        ("007", 7),
        ("  30 ", 30),
        ("\t45\t", 45),
        ("99999999999999999999", 99999999999999999999),
    ],
)
def test_delta_seconds(value: str, expected: int) -> None:
    assert parse_retry_after(value, NOW) == expected


def test_delta_seconds_ignores_clock_value() -> None:
    other = datetime(1990, 1, 1, tzinfo=UTC)
    assert parse_retry_after("42", other) == 42


@pytest.mark.parametrize(
    "value",
    [
        "Wed, 23 Dec 2026 12:01:30 GMT",
        "Wed, 23 Dec 2026 12:01:30 GMT ",
    ],
)
def test_imf_fixdate_future(value: str) -> None:
    assert parse_retry_after(value, NOW) == 90


def test_imf_fixdate_exact_now_is_zero() -> None:
    assert parse_retry_after("Wed, 23 Dec 2026 12:00:00 GMT", NOW) == 0


def test_imf_fixdate_in_past_is_zero() -> None:
    assert parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", NOW) == 0


def test_imf_fixdate_far_future() -> None:
    assert parse_retry_after("Sat, 01 Jan 2028 00:00:00 GMT", NOW) == (
        int((datetime(2028, 1, 1, tzinfo=UTC) - NOW).total_seconds())
    )


def test_imf_fixdate_fraction_rounds_up() -> None:
    now = datetime(2026, 12, 23, 12, 0, 0, 500000, tzinfo=UTC)
    assert parse_retry_after("Wed, 23 Dec 2026 12:00:01 GMT", now) == 1


def test_imf_fixdate_leap_day() -> None:
    now = datetime(2028, 2, 28, 0, 0, 0, tzinfo=UTC)
    assert parse_retry_after("Tue, 29 Feb 2028 00:00:10 GMT", now) == 86410


def test_rfc850_future() -> None:
    assert parse_retry_after("Wednesday, 23-Dec-26 12:02:00 GMT", NOW) == 120


def test_rfc850_two_digit_year_within_window_is_future() -> None:
    # 2026 + 50 = 2076 is the cutoff; 2030 is well inside it.
    assert parse_retry_after("Tuesday, 01-Jan-30 00:00:00 GMT", NOW) == int(
        (datetime(2030, 1, 1, tzinfo=UTC) - NOW).total_seconds()
    )


def test_rfc850_two_digit_year_beyond_window_maps_to_past() -> None:
    # 2099 is more than 50 years ahead of 2026, so it means 1999 -> past.
    assert parse_retry_after("Friday, 01-Jan-99 00:00:00 GMT", NOW) == 0


def test_rfc850_two_digit_year_uses_now_century() -> None:
    late = datetime(2099, 6, 1, tzinfo=UTC)
    # 2001 is in the current century window for 2099 and is in the past.
    assert parse_retry_after("Monday, 01-Jan-01 00:00:00 GMT", late) == 0
    # 2040 is inside the window for 2099, so it stays 2040 and is in the past.
    assert parse_retry_after("Monday, 01-Jan-40 00:00:00 GMT", late) == 0


def test_asctime_future() -> None:
    assert parse_retry_after("Wed Dec 23 12:05:00 2026", NOW) == 300


def test_asctime_single_digit_day_space_padded() -> None:
    now = datetime(2026, 12, 6, 0, 0, 0, tzinfo=UTC)
    assert parse_retry_after("Sun Dec  6 00:00:07 2026", now) == 7


def test_asctime_in_past_is_zero() -> None:
    assert parse_retry_after("Sun Nov  6 08:49:37 1994", NOW) == 0


def test_non_utc_aware_clock_is_accepted_when_offset_zero() -> None:
    now = datetime(2026, 12, 23, 13, 0, 0, tzinfo=timezone(timedelta(0), "Z"))
    assert parse_retry_after("Wed, 23 Dec 2026 13:00:30 GMT", now) == 30


@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_empty_value_rejected(value: str) -> None:
    with pytest.raises(RetryAfterError, match="empty"):
        parse_retry_after(value, NOW)


@pytest.mark.parametrize(
    "value",
    [
        "-1",
        "+3",
        "1.5",
        "1e3",
        "12 3",
        "abc",
        "١٢",  # non-ASCII digits are not delta-seconds
        "Wed, 23 Dec 2026 12:01:30",  # missing GMT
        "Wed, 23 Dec 2026 12:01:30 PST",  # non-GMT zone
        "Wed, 23 Dec 2026 12:01:30 gmt",  # case-sensitive zone
        "Wed, 23 Dec 2026 12:01 GMT",  # missing seconds
        "Wed, 23 Dec 26 12:01:30 GMT",  # two-digit year in IMF-fixdate
        "Wed, 23 Foo 2026 12:01:30 GMT",  # unknown month
        "Xyz, 23 Dec 2026 12:01:30 GMT",  # unknown weekday
        "Wed, 23 Dec 2026 12:01:30 GMT extra",
        "Sun Dec 23 12:05:00 2026 GMT",
    ],
)
def test_malformed_value_rejected(value: str) -> None:
    with pytest.raises(RetryAfterError, match="invalid Retry-After"):
        parse_retry_after(value, NOW)


@pytest.mark.parametrize(
    "value",
    [
        "Wed, 30 Feb 2026 12:00:00 GMT",
        "Wed, 32 Dec 2026 12:00:00 GMT",
        "Wed, 00 Dec 2026 12:00:00 GMT",
        "Wed, 23 Dec 2026 24:00:00 GMT",
        "Wed, 23 Dec 2026 12:60:00 GMT",
        "Wed, 23 Dec 2026 12:00:60 GMT",
        "Tuesday, 29-Feb-27 00:00:00 GMT",
    ],
)
def test_out_of_range_date_rejected(value: str) -> None:
    with pytest.raises(RetryAfterError):
        parse_retry_after(value, NOW)


def test_non_leap_feb_29_rfc850_rejected() -> None:
    with pytest.raises(RetryAfterError, match="invalid HTTP-date"):
        parse_retry_after("Monday, 29-Feb-27 00:00:00 GMT", NOW)


@pytest.mark.parametrize("value", [None, 5, b"10", 1.5])
def test_non_string_value_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="must be str"):
        parse_retry_after(value, NOW)  # type: ignore[arg-type]


@pytest.mark.parametrize("now", [None, "2026-12-23", 0])
def test_non_datetime_clock_raises_type_error(now: object) -> None:
    with pytest.raises(TypeError, match="now must be datetime"):
        parse_retry_after("10", now)  # type: ignore[arg-type]


def test_naive_clock_rejected() -> None:
    naive = datetime(2026, 12, 23, 12, 0, 0)
    with pytest.raises(RetryAfterError, match="timezone-aware UTC"):
        parse_retry_after("Wed, 23 Dec 2026 12:01:30 GMT", naive)


def test_non_utc_clock_rejected() -> None:
    plus_one = datetime(2026, 12, 23, 13, 0, 0, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(RetryAfterError, match="timezone-aware UTC"):
        parse_retry_after("Wed, 23 Dec 2026 12:01:30 GMT", plus_one)


def test_clock_check_applies_to_delta_seconds_too() -> None:
    naive = datetime(2026, 12, 23, 12, 0, 0)
    with pytest.raises(RetryAfterError):
        parse_retry_after("5", naive)


def test_retry_after_error_is_value_error() -> None:
    assert issubclass(RetryAfterError, ValueError)


def test_output_is_int_and_deterministic() -> None:
    first = parse_retry_after("Wed, 23 Dec 2026 12:10:00 GMT", NOW)
    second = parse_retry_after("Wed, 23 Dec 2026 12:10:00 GMT", NOW)
    assert isinstance(first, int)
    assert first == second == 600
