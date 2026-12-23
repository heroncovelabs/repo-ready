"""Sign and verify URL query parameters with HMAC-SHA256 and UTC expiry.

``sign_url(url, secret, expires_at)`` returns a copy of ``url`` whose query
string carries an expiry parameter ``exp`` (whole Unix seconds, UTC) and a
signature parameter ``sig`` (lowercase hex HMAC-SHA256).  The query parameters
are sorted by name and value, so the same inputs always give the same URL.

``verify_signed_url(url, secret, now)`` checks a signed URL and returns a
:class:`VerificationResult`.  The signature is the HMAC over the scheme, the
network location, the path and the canonical query (every parameter except
``sig``, including ``exp``).  It is compared in constant time.  The signature
is checked before the expiry, so an expired link with a forged signature is
reported as ``bad_signature``.  A link expires at the instant ``exp``: it is
valid while ``now < exp`` and expired once ``now >= exp``.

Errors
------
``TypeError`` for wrongly typed inputs and ``ValueError`` for empty or
malformed values, naive datetimes, datetimes with sub-second precision,
URLs that already carry ``sig`` or ``exp``, and URLs with a fragment.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

__all__ = [
    "EXPIRES_PARAM",
    "SIGNATURE_PARAM",
    "VerificationResult",
    "sign_url",
    "verify_signed_url",
]

SIGNATURE_PARAM = "sig"
EXPIRES_PARAM = "exp"

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_DIGITS = re.compile(r"[0-9]+")
_REASON_OK = "ok"

Pair = tuple[str, str]


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of :func:`verify_signed_url`.

    ``valid`` is true only when ``reason`` is ``"ok"``.  Other reasons are
    ``"missing_signature"``, ``"malformed_signature"``, ``"missing_expiry"``,
    ``"malformed_expiry"``, ``"bad_signature"`` and ``"expired"``.
    """

    valid: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the result."""
        return {"valid": self.valid, "reason": self.reason}


def sign_url(url: str, secret: str | bytes, expires_at: datetime) -> str:
    """Return ``url`` with ``exp`` and ``sig`` query parameters added.

    ``expires_at`` must be an aware datetime with whole-second precision; it
    is converted to UTC and stored as Unix seconds.
    """
    scheme, netloc, path, pairs = _split_url(url)
    for name, _ in pairs:
        if name in (SIGNATURE_PARAM, EXPIRES_PARAM):
            raise ValueError(f"url already carries the reserved parameter '{name}'")
    key = _secret_bytes(secret)
    expiry = _expiry_seconds(expires_at)

    unsigned = _canonical(pairs + [(EXPIRES_PARAM, str(expiry))])
    signature = _digest(key, scheme, netloc, path, unsigned)
    signed = _canonical(pairs + [(EXPIRES_PARAM, str(expiry)), (SIGNATURE_PARAM, signature)])
    return urlunsplit((scheme, netloc, path, signed, ""))


def verify_signed_url(url: str, secret: str | bytes, now: datetime) -> VerificationResult:
    """Check the signature and expiry of a URL produced by :func:`sign_url`.

    ``now`` must be an aware datetime.  Returns a :class:`VerificationResult`
    rather than raising for a bad or expired link.
    """
    scheme, netloc, path, pairs = _split_url(url)
    key = _secret_bytes(secret)
    current = _unix_seconds(now)

    signatures = [value for name, value in pairs if name == SIGNATURE_PARAM]
    expiries = [value for name, value in pairs if name == EXPIRES_PARAM]
    if not signatures:
        return VerificationResult(False, "missing_signature")
    if len(signatures) > 1:
        return VerificationResult(False, "malformed_signature")
    if not expiries:
        return VerificationResult(False, "missing_expiry")
    if len(expiries) > 1 or not _DIGITS.fullmatch(expiries[0]):
        return VerificationResult(False, "malformed_expiry")

    unsigned_pairs = [(name, value) for name, value in pairs if name != SIGNATURE_PARAM]
    expected = _digest(key, scheme, netloc, path, _canonical(unsigned_pairs))
    if not hmac.compare_digest(expected.encode("ascii"), signatures[0].encode("utf-8")):
        return VerificationResult(False, "bad_signature")
    if current >= int(expiries[0]):
        return VerificationResult(False, "expired")
    return VerificationResult(True, _REASON_OK)


def _split_url(url: object) -> tuple[str, str, str, list[Pair]]:
    if not isinstance(url, str):
        raise TypeError("url must be a string")
    if not url.strip():
        raise ValueError("url must not be empty")
    parts = urlsplit(url)
    if parts.fragment:
        raise ValueError("url must not carry a fragment; fragments are not signed")
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    return parts.scheme, parts.netloc, parts.path, pairs


def _secret_bytes(secret: object) -> bytes:
    if isinstance(secret, str):
        raw = secret.encode("utf-8")
    elif isinstance(secret, bytes):
        raw = secret
    else:
        raise TypeError("secret must be a string or bytes")
    if not raw:
        raise ValueError("secret must not be empty")
    return raw


def _aware(moment: object, name: str) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"{name} must be a datetime")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return moment


def _expiry_seconds(expires_at: object) -> int:
    moment = _aware(expires_at, "expires_at")
    if moment.microsecond:
        raise ValueError("expires_at must have whole-second precision")
    return _unix_seconds(moment)


def _unix_seconds(now: object) -> int:
    moment = _aware(now, "now")
    return (moment.astimezone(timezone.utc) - _EPOCH) // timedelta(seconds=1)


def _canonical(pairs: list[Pair]) -> str:
    return urlencode(sorted(pairs), doseq=False)


def _digest(key: bytes, scheme: str, netloc: str, path: str, query: str) -> str:
    payload = urlunsplit((scheme, netloc, path, query, ""))
    return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
