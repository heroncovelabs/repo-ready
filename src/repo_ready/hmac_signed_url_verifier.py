"""Sign and verify URL query parameters with HMAC-SHA256 and a UTC expiry.

:func:`sign_url` appends ``expires`` (``YYYY-MM-DDTHH:MM:SSZ``) and
``signature`` (lowercase hex HMAC-SHA256) to a URL; :func:`verify_url` checks
both.  The signature covers the scheme, authority, path, every query parameter
and the expiry, so changing any of them invalidates the URL.  It does not cover
the HTTP method, and a signed URL can be replayed until it expires.

Parameters are signed in decoded form, sorted by name.  Parameters with
different names may be reordered and re-encoded without breaking the
signature; the relative order of repeated names is significant.

The path is signed exactly as written, so it is not normalized.  A verifier
must be given the same scheme and authority that were signed, which matters
behind a proxy that rewrites them.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import SplitResult, parse_qsl, urlencode, urlsplit, urlunsplit

EXPIRES_PARAM = "expires"
SIGNATURE_PARAM = "signature"

_RESERVED = frozenset((EXPIRES_PARAM, SIGNATURE_PARAM))
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


class SignedURLError(ValueError):
    """Raised for malformed URLs, secrets or timestamps."""


class InvalidSignatureError(SignedURLError):
    """Raised when the signature is missing, repeated or does not match."""


class ExpiredURLError(SignedURLError):
    """Raised when an authentically signed URL is past its expiry."""


@dataclass(frozen=True)
class VerifiedURL:
    """The authenticated contents of a signed URL.

    ``params`` holds the decoded ``(name, value)`` pairs in the order they
    appear in the URL, without ``expires`` and ``signature``.
    """

    params: tuple[tuple[str, str], ...]
    expires_at: datetime


def sign_url(url: str, secret: bytes, expires_at: datetime) -> str:
    """Return ``url`` with ``expires`` and ``signature`` parameters appended.

    ``expires_at`` must be timezone-aware with a zero UTC offset.  Fractions of
    a second are truncated, never extending the lifetime.  The query string is
    re-encoded.  Raises :class:`SignedURLError` for invalid input, including a
    URL that has a fragment or already uses a reserved parameter name.
    """
    _check_secret(secret)
    _check_utc(expires_at, "expires_at")
    parts, params = _parse(url)
    if any(name in _RESERVED for name, _ in params):
        raise SignedURLError("URL already has an expires or signature parameter")

    expires = expires_at.replace(microsecond=0, tzinfo=None).isoformat() + "Z"
    params.append((EXPIRES_PARAM, expires))
    params.append((SIGNATURE_PARAM, _signature(secret, parts, params)))
    try:
        query = urlencode(params, errors="strict")
    except UnicodeError:
        raise SignedURLError("query parameters must be valid UTF-8") from None
    return urlunsplit(parts._replace(query=query))


def verify_url(url: str, secret: bytes, now: datetime | None = None) -> VerifiedURL:
    """Return the contents of ``url`` if it is authentic and unexpired.

    ``now`` defaults to the current time and must otherwise be UTC.  A URL is
    expired from the instant named by ``expires`` onwards.  The signature is
    checked, in constant time, before the expiry is interpreted.

    Raises :class:`InvalidSignatureError`, :class:`ExpiredURLError`, or their
    base :class:`SignedURLError` for otherwise malformed input.
    """
    _check_secret(secret)
    if now is None:
        now = datetime.now(timezone.utc)
    else:
        _check_utc(now, "now")
    parts, params = _parse(url)

    signatures = [value for name, value in params if name == SIGNATURE_PARAM]
    if len(signatures) != 1:
        raise InvalidSignatureError("URL must have exactly one signature parameter")
    signed = [pair for pair in params if pair[0] != SIGNATURE_PARAM]
    expected = _signature(secret, parts, signed)
    # Compare bytes: compare_digest rejects non-ASCII str with TypeError.
    if not hmac.compare_digest(expected.encode("ascii"), signatures[0].encode("utf-8")):
        raise InvalidSignatureError("signature does not match")

    expiries = [value for name, value in signed if name == EXPIRES_PARAM]
    if len(expiries) != 1:
        raise SignedURLError("URL must have exactly one expires parameter")
    expires_at = _parse_timestamp(expiries[0])
    if now >= expires_at:
        raise ExpiredURLError("signed URL has expired")

    return VerifiedURL(
        tuple(pair for pair in signed if pair[0] != EXPIRES_PARAM), expires_at
    )


def _check_secret(secret: bytes) -> None:
    if not isinstance(secret, bytes) or not secret:
        raise SignedURLError("secret must be non-empty bytes")


def _check_utc(value: datetime, label: str) -> None:
    if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
        raise SignedURLError(f"{label} must be a timezone-aware UTC datetime")


def _parse(url: str) -> tuple[SplitResult, list[tuple[str, str]]]:
    if not isinstance(url, str):
        raise SignedURLError("URL must be a string")
    # urlsplit silently strips some of these, so two URLs could sign alike.
    if not url or " " in url or not url.isprintable():
        raise SignedURLError("URL must be non-empty without spaces or control characters")
    if "#" in url:
        raise SignedURLError("URL must not have a fragment")
    try:
        parts = urlsplit(url)
        params = parse_qsl(parts.query, keep_blank_values=True, errors="strict")
    except ValueError:
        raise SignedURLError("URL could not be parsed") from None
    # Such a path would be read back as an authority after reassembly.
    if not parts.netloc and parts.path.startswith("//"):
        raise SignedURLError("URL path must not start with // without a host")
    return parts, params


def _signature(secret: bytes, parts: SplitResult, params: list[tuple[str, str]]) -> str:
    # JSON keeps field boundaries unambiguous; the stable sort by name alone
    # preserves the order of repeated names.
    message = json.dumps(
        [parts.scheme, parts.netloc, parts.path, sorted(params, key=lambda p: p[0])],
        separators=(",", ":"),
    )
    return hmac.new(secret, message.encode("ascii"), hashlib.sha256).hexdigest()


def _parse_timestamp(text: str) -> datetime:
    if _TIMESTAMP.fullmatch(text):
        try:
            return datetime.fromisoformat(text[:-1]).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise SignedURLError("expires must be a YYYY-MM-DDTHH:MM:SSZ UTC timestamp")
