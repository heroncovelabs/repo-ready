"""Sign and verify expiring URLs with HMAC-SHA256.

``sign_url`` appends ``expires`` (UTC, ``YYYY-MM-DDTHH:MM:SSZ``) and
``signature`` (64 lowercase hex digits) to a URL's query, leaving the existing
text untouched.  ``verify_url`` checks them against a caller-supplied ``now``,
so no clock is read.

The signature covers the scheme, network location, path and every decoded query
parameter including ``expires``.  Parameters with different names may be
reordered; the relative order of repeated names is significant.  The fragment is
not signed, since clients do not send it to servers.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import SplitResult, parse_qsl, urlsplit

EXPIRES_PARAM = "expires"
SIGNATURE_PARAM = "signature"

_TIMESTAMP = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})Z"
)
_SIGNATURE = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_CHARS = re.compile(r"[\x00-\x20\x7f]")


class SignedUrlError(ValueError):
    """Raised when a URL, secret or timestamp is invalid or malformed."""


class InvalidSignatureError(SignedUrlError):
    """Raised when the signature does not match the URL."""


class ExpiredUrlError(SignedUrlError):
    """Raised when an authentic URL has reached its expiration time."""


def sign_url(url: str, secret: bytes, expires_at: datetime) -> str:
    """Return ``url`` with ``expires`` and ``signature`` query parameters added.

    ``expires_at`` must be a UTC datetime with whole seconds.  ``url`` must not
    already contain either reserved parameter.
    """
    _check_secret(secret)
    _check_utc(expires_at, "expires_at")
    if expires_at.microsecond:
        raise SignedUrlError("expires_at must not have fractional seconds")
    parts, params = _split(url)
    if any(name in (EXPIRES_PARAM, SIGNATURE_PARAM) for name, _ in params):
        raise SignedUrlError("url already contains a reserved query parameter")

    expires = expires_at.replace(tzinfo=None).isoformat() + "Z"
    signature = _signature(parts, [*params, (EXPIRES_PARAM, expires)], secret)

    base, hash_mark, fragment = url.partition("#")
    if "?" not in base:
        separator = "?"
    elif base.endswith(("?", "&")):
        separator = ""
    else:
        separator = "&"
    added = f"{EXPIRES_PARAM}={expires}&{SIGNATURE_PARAM}={signature}"
    return f"{base}{separator}{added}{hash_mark}{fragment}"


def verify_url(url: str, secret: bytes, now: datetime) -> datetime:
    """Verify a signed URL and return its UTC expiration time.

    The URL is valid only while ``now`` is strictly before the expiration.
    The signature is checked before expiry, so ``ExpiredUrlError`` is raised
    only for authentic URLs.

    Raises ``InvalidSignatureError``, ``ExpiredUrlError``, or
    ``SignedUrlError`` for malformed input.
    """
    _check_secret(secret)
    _check_utc(now, "now")
    parts, params = _split(url)
    signature = _single(params, SIGNATURE_PARAM)
    expires = _single(params, EXPIRES_PARAM)
    if not _SIGNATURE.fullmatch(signature):
        raise InvalidSignatureError("signature must be 64 lowercase hex digits")
    expires_at = _parse_timestamp(expires)

    signed = [pair for pair in params if pair[0] != SIGNATURE_PARAM]
    if not hmac.compare_digest(_signature(parts, signed, secret), signature):
        raise InvalidSignatureError("signature does not match")
    if now >= expires_at:
        raise ExpiredUrlError("url has expired")
    return expires_at


def _check_secret(secret: bytes) -> None:
    if not isinstance(secret, bytes):
        raise TypeError("secret must be bytes")
    if not secret:
        raise SignedUrlError("secret must not be empty")


def _check_utc(value: datetime, label: str) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{label} must be a datetime")
    if value.utcoffset() != timedelta(0):
        raise SignedUrlError(f"{label} must be a timezone-aware UTC datetime")


def _split(url: str) -> tuple[SplitResult, list[tuple[str, str]]]:
    """Return the parsed URL and its decoded query pairs."""
    if not isinstance(url, str):
        raise TypeError("url must be a str")
    if not url:
        raise SignedUrlError("url must not be empty")
    # urlsplit silently strips some of these, which would alter what is signed.
    if _FORBIDDEN_CHARS.search(url):
        raise SignedUrlError("url must not contain spaces or control characters")
    try:
        parts = urlsplit(url)
        # Strict decoding stops distinct invalid bytes from comparing equal.
        params = parse_qsl(parts.query, keep_blank_values=True, errors="strict")
    except ValueError as exc:
        raise SignedUrlError("url is malformed") from exc
    return parts, params


def _single(params: list[tuple[str, str]], name: str) -> str:
    values = [value for key, value in params if key == name]
    if len(values) != 1:
        raise SignedUrlError(f"url must contain exactly one {name!r} parameter")
    return values[0]


def _parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM:SSZ`` as a ``timezone.utc`` datetime."""
    match = _TIMESTAMP.fullmatch(text)
    if match is None:
        raise SignedUrlError("expires must use the form YYYY-MM-DDTHH:MM:SSZ")
    try:
        return datetime(*map(int, match.groups()), tzinfo=timezone.utc)
    except ValueError as exc:
        raise SignedUrlError("expires is not a real date and time") from exc


def _signature(
    parts: SplitResult, params: list[tuple[str, str]], secret: bytes
) -> str:
    """HMAC-SHA256 hex digest of an unambiguous JSON form of the URL."""
    # The sort is stable and keyed on name only: repeated names keep their order.
    ordered = sorted(params, key=lambda pair: pair[0])
    message = json.dumps(
        [parts.scheme, parts.netloc, parts.path, ordered], separators=(",", ":")
    )
    return hmac.new(secret, message.encode("ascii"), hashlib.sha256).hexdigest()
