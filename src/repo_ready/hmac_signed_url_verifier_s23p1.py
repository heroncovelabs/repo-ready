"""Sign and verify expiring URLs with HMAC-SHA256.

``sign_url`` appends two query parameters: ``expires``, an explicit UTC
timestamp written as ``YYYY-MM-DDTHH:MM:SSZ``, and ``signature``, a lowercase
hex HMAC-SHA256. ``verify_url`` checks them and compares signatures in
constant time.

The signature covers the scheme, the authority, the path (as written, without
percent-decoding) and every decoded query parameter, including ``expires``.
Parameters with different names may be reordered or re-encoded without breaking
the signature; repeated values of one name must keep their relative order. The
HTTP method is not covered.

Only the standard library is used and nothing touches the network.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit

EXPIRES_PARAM = "expires"
SIGNATURE_PARAM = "signature"

OK = "ok"
MALFORMED_URL = "malformed_url"
MISSING_SIGNATURE = "missing_signature"
BAD_SIGNATURE = "bad_signature"
BAD_EXPIRES = "bad_expires"
EXPIRED = "expired"

TIMESTAMP_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
# Whitespace and control characters are silently dropped by some URL parsers.
UNSAFE_CHARS_RE = re.compile(r"[\x00-\x20\x7f]")


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of :func:`verify_url`.

    ``reason`` is one of the module-level reason constants. ``expires_at`` is
    set only when the signature is authentic and the timestamp is well formed.
    ``params`` holds the signed application parameters, in URL order, and is
    empty unless the URL is valid.
    """

    reason: str
    expires_at: datetime | None = None
    params: tuple[tuple[str, str], ...] = ()

    @property
    def is_valid(self) -> bool:
        """Whether the URL is authentic and not yet expired."""
        return self.reason == OK


def sign_url(url: str, secret: bytes, expires_at: datetime) -> str:
    """Return ``url`` with ``expires`` and ``signature`` parameters appended.

    ``expires_at`` must be a timezone-aware UTC ``datetime`` in whole seconds.
    Raises ``ValueError`` for an empty secret, a non-UTC or fractional
    timestamp, or a URL that is malformed, has a fragment or already uses a
    reserved parameter name. Wrong argument types raise ``TypeError``.
    """
    _check_secret(secret)
    _check_utc(expires_at, "expires_at")
    if expires_at.microsecond:
        raise ValueError("expires_at must not have fractional seconds")
    scheme, netloc, path, params = _split(url)
    if any(name in (EXPIRES_PARAM, SIGNATURE_PARAM) for name, _ in params):
        raise ValueError("url already contains a reserved parameter")

    timestamp = expires_at.replace(tzinfo=None).isoformat() + "Z"
    params.append((EXPIRES_PARAM, timestamp))
    signature = _signature(secret, scheme, netloc, path, params)
    params.append((SIGNATURE_PARAM, signature))
    return url.partition("?")[0] + "?" + urlencode(params)


def verify_url(url: str, secret: bytes, now: datetime | None = None) -> VerificationResult:
    """Check the signature and expiry of a signed URL.

    A URL is expired from the instant named by ``expires`` onwards. ``now``
    defaults to the current UTC time and must otherwise be an aware UTC
    ``datetime``. Untrusted URL content never raises; it is reported through
    :attr:`VerificationResult.reason`. Invalid ``secret`` or ``now`` arguments
    and a non-``str`` URL raise ``TypeError`` or ``ValueError``.
    """
    _check_secret(secret)
    if now is None:
        now = datetime.now(timezone.utc)
    _check_utc(now, "now")
    if not isinstance(url, str):
        raise TypeError(f"url must be str, not {type(url).__name__}")
    try:
        scheme, netloc, path, params = _split(url)
    except ValueError:
        return VerificationResult(MALFORMED_URL)

    signatures = [value for name, value in params if name == SIGNATURE_PARAM]
    if not signatures:
        return VerificationResult(MISSING_SIGNATURE)
    signed = [pair for pair in params if pair[0] != SIGNATURE_PARAM]
    expected = _signature(secret, scheme, netloc, path, signed)
    # Compare bytes: compare_digest rejects non-ASCII str arguments.
    if len(signatures) != 1 or not hmac.compare_digest(
        expected.encode("ascii"), signatures[0].encode("utf-8")
    ):
        return VerificationResult(BAD_SIGNATURE)

    timestamps = [value for name, value in signed if name == EXPIRES_PARAM]
    expires_at = _parse_timestamp(timestamps[0]) if len(timestamps) == 1 else None
    if expires_at is None:
        return VerificationResult(BAD_EXPIRES)
    if now >= expires_at:
        return VerificationResult(EXPIRED, expires_at)
    application = tuple(pair for pair in signed if pair[0] != EXPIRES_PARAM)
    return VerificationResult(OK, expires_at, application)


def _split(url: str) -> tuple[str, str, str, list[tuple[str, str]]]:
    """Split a URL into scheme, authority, raw path and decoded parameters."""
    if not isinstance(url, str):
        raise TypeError(f"url must be str, not {type(url).__name__}")
    if UNSAFE_CHARS_RE.search(url) or "#" in url:
        raise ValueError("url contains whitespace, control characters or a fragment")
    # Unencodable text such as lone surrogates raises UnicodeEncodeError.
    url.encode("utf-8")
    parts = urlsplit(url)
    params: list[tuple[str, str]] = []
    if parts.query:
        # Strict decoding stops distinct invalid byte sequences from collapsing
        # into the same replacement character, and so the same signature.
        params = parse_qsl(
            parts.query, keep_blank_values=True, strict_parsing=True, errors="strict"
        )
    return parts.scheme, parts.netloc, parts.path, params


def _signature(
    secret: bytes,
    scheme: str,
    netloc: str,
    path: str,
    params: list[tuple[str, str]],
) -> str:
    """Return the hex HMAC-SHA256 of an unambiguous canonical encoding."""
    # The sort is stable and by name only, so repeated values keep their order.
    ordered = sorted(params, key=lambda pair: pair[0])
    message = json.dumps([scheme, netloc, path, ordered], separators=(",", ":"))
    return hmac.new(secret, message.encode("ascii"), hashlib.sha256).hexdigest()


def _parse_timestamp(text: str) -> datetime | None:
    """Parse ``YYYY-MM-DDTHH:MM:SSZ``, returning ``None`` if it is invalid."""
    if not TIMESTAMP_RE.fullmatch(text):
        return None
    try:
        return datetime.fromisoformat(text[:-1]).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _check_secret(secret: bytes) -> None:
    if not isinstance(secret, bytes):
        raise TypeError(f"secret must be bytes, not {type(secret).__name__}")
    if not secret:
        raise ValueError("secret must not be empty")


def _check_utc(value: datetime, name: str) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC")
