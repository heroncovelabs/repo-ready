from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timedelta, timezone, tzinfo

import pytest

from repo_ready.hmac_signed_url_verifier_a23p2 import (
    ExpiredUrlError,
    InvalidSignatureError,
    SignedUrlError,
    sign_url,
    verify_url,
)

SECRET = b"test-secret"
EXPIRES = datetime(2030, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
BEFORE = EXPIRES - timedelta(seconds=1)
URL = "https://example.com/files/a?b=2&a=1"


def _signed(url: str = URL) -> str:
    return sign_url(url, SECRET, EXPIRES)


def test_sign_output_matches_documented_form() -> None:
    message = (
        b'["https","example.com","/files/a",'
        b'[["a","1"],["b","2"],["expires","2030-01-02T03:04:05Z"]]]'
    )
    digest = hmac.new(SECRET, message, hashlib.sha256).hexdigest()
    assert _signed() == f"{URL}&expires=2030-01-02T03:04:05Z&signature={digest}"


@pytest.mark.parametrize(
    "url",
    [
        URL,
        "https://example.com",
        "https://example.com/p?",
        "https://example.com/p?a=1&",
        "/relative/path?x=",
        "https://example.com/p?flag&q=a+b%20c&u=%C3%A9",
        "https://[::1]:8080/p?a=1&a=2",
        "https://example.com/p#frag?not=query",
    ],
)
def test_round_trip(url: str) -> None:
    assert verify_url(_signed(url), SECRET, BEFORE) == EXPIRES


@pytest.mark.parametrize(
    ("url", "prefix"),
    [
        ("/p", "/p?expires="),
        ("/p?", "/p?expires="),
        ("/p?a=1&", "/p?a=1&expires="),
    ],
)
def test_separator(url: str, prefix: str) -> None:
    assert _signed(url).startswith(prefix)


class _SummerTimeZone(tzinfo):
    """Zero offset in winter, +01:00 from April to September."""

    def utcoffset(self, dt: datetime | None) -> timedelta:
        return timedelta(hours=1 if dt and 4 <= dt.month <= 9 else 0)

    def dst(self, dt: datetime | None) -> timedelta:
        return self.utcoffset(dt)


def test_returned_expiry_is_utc_when_now_is_in_a_dst_zone() -> None:
    expires = datetime(2030, 7, 1, 12, tzinfo=timezone.utc)
    now = datetime(2030, 1, 15, tzinfo=_SummerTimeZone())
    result = verify_url(sign_url("/p", SECRET, expires), SECRET, now)
    assert result.tzinfo is timezone.utc
    assert result == expires


def test_fragment_is_kept_last_and_not_signed() -> None:
    signed = _signed("/p?a=1#top")
    assert signed.endswith("#top")
    assert verify_url(signed.replace("#top", "#other"), SECRET, BEFORE) == EXPIRES


def test_distinct_parameters_may_be_reordered() -> None:
    reordered = _signed().replace("b=2&a=1", "a=1&b=2")
    assert verify_url(reordered, SECRET, BEFORE) == EXPIRES


def test_repeated_parameter_order_is_significant() -> None:
    tampered = _signed("/p?a=1&a=2").replace("a=1&a=2", "a=2&a=1")
    with pytest.raises(InvalidSignatureError):
        verify_url(tampered, SECRET, BEFORE)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("https:", "http:"),
        ("example.com", "example.org"),
        ("/files/a", "/files/b"),
        ("b=2", "b=3"),
        ("&a=1", ""),
        ("&a=1", "&a=1&c=3"),
        ("2030-01-02", "2031-01-02"),
    ],
)
def test_tampering_is_rejected(old: str, new: str) -> None:
    with pytest.raises(InvalidSignatureError):
        verify_url(_signed().replace(old, new), SECRET, BEFORE)


def test_wrong_secret_is_rejected() -> None:
    with pytest.raises(InvalidSignatureError):
        verify_url(_signed(), b"other", BEFORE)


@pytest.mark.parametrize("bad", ["", "abc", "A" * 64, "g" * 64, "%C3%A9" * 64])
def test_malformed_signature(bad: str) -> None:
    unsigned = _signed().rsplit("=", 1)[0]
    with pytest.raises(InvalidSignatureError):
        verify_url(f"{unsigned}={bad}", SECRET, BEFORE)


@pytest.mark.parametrize("now", [EXPIRES, EXPIRES + timedelta(days=1)])
def test_expired(now: datetime) -> None:
    with pytest.raises(ExpiredUrlError):
        verify_url(_signed(), SECRET, now)


def test_tampered_expired_url_reports_signature_error() -> None:
    with pytest.raises(InvalidSignatureError):
        verify_url(_signed().replace("b=2", "b=3"), SECRET, EXPIRES)


@pytest.mark.parametrize(
    "query",
    [
        "a=1",
        "expires=2030-01-02T03:04:05Z",
        "signature=" + "0" * 64,
        "expires=2030-01-02T03:04:05Z&expires=2030-01-02T03:04:05Z&signature="
        + "0" * 64,
        "expires=2030-01-02T03:04:05Z&signature=" + "0" * 64 + "&signature=x",
        "expires=1893553445&signature=" + "0" * 64,
        "expires=2030-01-02T03:04:05%2B00:00&signature=" + "0" * 64,
        "expires=2030-02-30T03:04:05Z&signature=" + "0" * 64,
    ],
)
def test_malformed_signed_query(query: str) -> None:
    with pytest.raises(SignedUrlError) as info:
        verify_url(f"/p?{query}", SECRET, BEFORE)
    assert type(info.value) is SignedUrlError


@pytest.mark.parametrize(
    "url",
    ["", "/a b", " /p", "/p\n", "/p\x7f", "http://[::1", "/p?a=%FF"],
)
def test_invalid_url(url: str) -> None:
    with pytest.raises(SignedUrlError):
        sign_url(url, SECRET, EXPIRES)
    with pytest.raises(SignedUrlError):
        verify_url(url, SECRET, BEFORE)


@pytest.mark.parametrize("url", ["/p?expires=1", "/p?signature=x", "/p?%65xpires="])
def test_sign_rejects_reserved_parameters(url: str) -> None:
    with pytest.raises(SignedUrlError):
        sign_url(url, SECRET, EXPIRES)


@pytest.mark.parametrize(
    "when",
    [
        datetime(2030, 1, 1),
        datetime(2030, 1, 1, tzinfo=timezone(timedelta(hours=1))),
    ],
)
def test_non_utc_datetimes_are_rejected(when: datetime) -> None:
    with pytest.raises(SignedUrlError):
        sign_url(URL, SECRET, when)
    with pytest.raises(SignedUrlError):
        verify_url(_signed(), SECRET, when)


def test_fractional_expiry_is_rejected() -> None:
    with pytest.raises(SignedUrlError):
        sign_url(URL, SECRET, EXPIRES.replace(microsecond=1))


def test_empty_secret_is_rejected() -> None:
    with pytest.raises(SignedUrlError):
        sign_url(URL, b"", EXPIRES)
    with pytest.raises(SignedUrlError):
        verify_url(_signed(), b"", BEFORE)


@pytest.mark.parametrize(
    ("url", "secret", "when"),
    [
        (b"/p", SECRET, EXPIRES),
        ("/p", "text", EXPIRES),
        ("/p", SECRET, "2030-01-01"),
    ],
)
def test_wrong_types(url: object, secret: object, when: object) -> None:
    with pytest.raises(TypeError):
        sign_url(url, secret, when)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_url(url, secret, when)  # type: ignore[arg-type]
