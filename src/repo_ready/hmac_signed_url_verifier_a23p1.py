"""Sign and verify URL query parameters with HMAC-SHA256 and UTC expiry.

``sign_url`` adds an ``exp`` query parameter (integer Unix seconds, UTC) and a
``sig`` parameter (lowercase hex HMAC-SHA256) to an absolute http(s) URL.  The
signed message covers the scheme, the lower-cased host, the path, and every
query parameter other than ``sig`` (``exp`` included), sorted by name and
value, so editing, adding, removing or reordering any of them invalidates the
signature.  The fragment is never sent to a server and is not signed.

``verify_url`` reports attacker-controlled problems through ``VerifyResult``
instead of raising.  Invalid caller input (an empty secret, a naive datetime,
or a URL that cannot be signed) raises ``SignedUrlError``.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

SIG_PARAM: Final = "sig"
EXP_PARAM: Final = "exp"

REASON_VALID: Final = "valid"
REASON_MALFORMED_URL: Final = "malformed_url"
REASON_MALFORMED_QUERY: Final = "malformed_query"
REASON_MISSING_SIGNATURE: Final = "missing_signature"
REASON_MISSING_EXPIRATION: Final = "missing_expiration"
REASON_MALFORMED_EXPIRATION: Final = "malformed_expiration"
REASON_BAD_SIGNATURE: Final = "bad_signature"
REASON_EXPIRED: Final = "expired"

_ALLOWED_SCHEMES: Final = frozenset({"http", "https"})
_EXP_PATTERN: Final = re.compile(r"[0-9]{1,12}")
# 9999-12-31T23:59:59Z, the last instant datetime can represent.
_MAX_EXPIRATION: Final = 253402300799


class SignedUrlError(ValueError):
    """Raised when the caller supplies input that cannot be signed or verified."""


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of ``verify_url``.

    ``expires_at`` is the parsed expiry in UTC whenever the ``exp`` parameter
    was well formed, and ``None`` otherwise.
    """

    valid: bool
    reason: str
    expires_at: datetime | None = None


def sign_url(url: str, secret: bytes, expires_at: datetime) -> str:
    """Return ``url`` with ``exp`` and ``sig`` query parameters appended.

    ``expires_at`` must be timezone-aware; it is converted to whole UTC Unix
    seconds, rounding down.  Raises ``SignedUrlError`` if the URL is not an
    absolute http(s) URL without credentials, already carries ``exp`` or
    ``sig``, or the expiry is outside the representable range.
    """
    if not isinstance(url, str):
        raise TypeError("url must be a str")
    _require_secret(secret)
    scheme, netloc, path, pairs, fragment = _split_url(url)
    if any(key in (EXP_PARAM, SIG_PARAM) for key, _ in pairs):
        raise SignedUrlError(
            f"URL must not already contain '{EXP_PARAM}' or '{SIG_PARAM}' parameters"
        )
    exp = _expiry_seconds(expires_at)
    signed_pairs = sorted([*pairs, (EXP_PARAM, str(exp))])
    sig = _hmac_hex(secret, _signing_input(scheme, netloc, path, signed_pairs))
    query = urlencode([*signed_pairs, (SIG_PARAM, sig)])
    return urlunsplit((scheme, netloc, path, query, fragment))


def verify_url(
    url: str, secret: bytes, *, now: datetime | None = None
) -> VerifyResult:
    """Check the ``sig`` and ``exp`` parameters of ``url``.

    ``now`` defaults to the current UTC time and must be timezone-aware when
    given.  A URL is expired once ``now`` is at or after its ``exp`` instant.
    The signature is checked before expiry, and compared in constant time.
    """
    if not isinstance(url, str):
        raise TypeError("url must be a str")
    _require_secret(secret)
    current = _aware_now(now)
    try:
        scheme, netloc, path, pairs, _ = _split_url(url)
    except SignedUrlError:
        return VerifyResult(False, REASON_MALFORMED_URL)

    sigs = [value for key, value in pairs if key == SIG_PARAM]
    exps = [value for key, value in pairs if key == EXP_PARAM]
    if len(sigs) > 1 or len(exps) > 1:
        return VerifyResult(False, REASON_MALFORMED_QUERY)
    if not sigs:
        return VerifyResult(False, REASON_MISSING_SIGNATURE)
    if not exps:
        return VerifyResult(False, REASON_MISSING_EXPIRATION)
    if not _EXP_PATTERN.fullmatch(exps[0]) or int(exps[0]) > _MAX_EXPIRATION:
        return VerifyResult(False, REASON_MALFORMED_EXPIRATION)

    expires_at = datetime.fromtimestamp(int(exps[0]), tz=timezone.utc)
    signed_pairs = [(key, value) for key, value in pairs if key != SIG_PARAM]
    expected = _hmac_hex(secret, _signing_input(scheme, netloc, path, signed_pairs))
    if not hmac.compare_digest(expected.encode("ascii"), sigs[0].encode("utf-8")):
        return VerifyResult(False, REASON_BAD_SIGNATURE, expires_at)
    if current >= expires_at:
        return VerifyResult(False, REASON_EXPIRED, expires_at)
    return VerifyResult(True, REASON_VALID, expires_at)


def _require_secret(secret: bytes) -> None:
    if not isinstance(secret, bytes):
        raise TypeError("secret must be bytes")
    if not secret:
        raise SignedUrlError("secret must not be empty")


def _aware_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise SignedUrlError("now must be a timezone-aware datetime")
    return now


def _expiry_seconds(expires_at: datetime) -> int:
    if not isinstance(expires_at, datetime):
        raise TypeError("expires_at must be a datetime")
    if expires_at.utcoffset() is None:
        raise SignedUrlError("expires_at must be a timezone-aware datetime")
    seconds = math.floor(expires_at.timestamp())
    if seconds < 0 or seconds > _MAX_EXPIRATION:
        raise SignedUrlError("expires_at is outside the supported UTC range")
    return seconds


def _split_url(url: str) -> tuple[str, str, str, list[tuple[str, str]], str]:
    """Return (scheme, netloc, path, query pairs, fragment) for an http(s) URL."""
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise SignedUrlError("URL cannot be parsed") from exc
    if parts.scheme not in _ALLOWED_SCHEMES or not parts.netloc:
        raise SignedUrlError("URL must be an absolute http or https URL")
    if "@" in parts.netloc:
        raise SignedUrlError("URL must not contain credentials")
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    return parts.scheme, parts.netloc.lower(), parts.path, pairs, parts.fragment


def _signing_input(
    scheme: str, netloc: str, path: str, pairs: list[tuple[str, str]]
) -> bytes:
    query = urlencode(sorted(pairs))
    return "\n".join((scheme, netloc, path, query)).encode("utf-8")


def _hmac_hex(secret: bytes, message: bytes) -> str:
    return hmac.new(secret, message, hashlib.sha256).hexdigest()
