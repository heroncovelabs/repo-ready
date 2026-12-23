"""HMAC-SHA256 signing and verification of URL query parameters.

``sign_url`` appends an explicit expiry parameter ``exp`` (integer Unix
seconds in UTC) and a signature parameter ``sig`` (lowercase hex HMAC-SHA256)
to a URL.  ``verify_signed_url`` recomputes the signature over the same
canonical payload and compares it with :func:`hmac.compare_digest`, so the
comparison does not leak timing information.

The signed payload is the URL without its query, followed by every query
parameter other than ``sig`` (including ``exp``) as sorted, URL-encoded
``key=value`` pairs.  Parameter order therefore does not change the signature, while any added, removed or altered parameter
does.

Invalid programmer input (a non-bytes or empty key, a naive datetime, a URL
that already carries ``exp`` or ``sig``) raises an exception.  Untrusted
input given to the verifier (malformed, tampered, missing or expired
signatures) returns ``False`` and never raises.  Only the standard library is
used.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Sequence
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

__all__ = [
    "EXPIRES_PARAM",
    "SIGNATURE_PARAM",
    "sign_url",
    "verify_signed_url",
]

EXPIRES_PARAM = "exp"
SIGNATURE_PARAM = "sig"


def _check_key(key: bytes) -> None:
    if not isinstance(key, bytes):
        raise TypeError("key must be bytes")
    if not key:
        raise ValueError("key must not be empty")


def _require_aware(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _signature(key: bytes, base: str, pairs: Sequence[tuple[str, str]]) -> str:
    payload = base + "?" + urlencode(sorted(pairs))
    digest = hmac.new(key, payload.encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()


def _base_url(scheme: str, netloc: str, path: str) -> str:
    return urlunsplit((scheme, netloc, path, "", ""))


def sign_url(url: str, key: bytes, expires_at: datetime) -> str:
    """Return ``url`` with ``exp`` and ``sig`` query parameters appended.

    ``expires_at`` must be timezone-aware; it is converted to UTC and stored
    as integer Unix seconds.  The URL must not contain a fragment, and must
    not already carry an ``exp`` or ``sig`` parameter.  Raises ``TypeError``
    for wrong argument types and ``ValueError`` for invalid values.
    """
    if not isinstance(url, str):
        raise TypeError("url must be a str")
    _check_key(key)
    expires = int(_require_aware(expires_at, "expires_at").timestamp())
    if expires < 0:
        raise ValueError("expires_at must not be before the Unix epoch")

    parts = urlsplit(url)
    if parts.fragment:
        raise ValueError("url must not contain a fragment")
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    names = {name for name, _ in pairs}
    if EXPIRES_PARAM in names or SIGNATURE_PARAM in names:
        raise ValueError(
            f"url must not already contain '{EXPIRES_PARAM}' or '{SIGNATURE_PARAM}'"
        )

    base = _base_url(parts.scheme, parts.netloc, parts.path)
    signed_pairs = [*pairs, (EXPIRES_PARAM, str(expires))]
    signature = _signature(key, base, signed_pairs)
    query = urlencode([*signed_pairs, (SIGNATURE_PARAM, signature)])
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


def verify_signed_url(
    url: str,
    key: bytes,
    *,
    now: datetime | None = None,
) -> bool:
    """Return ``True`` only if ``url`` carries a valid, unexpired signature.

    The signature must match the URL's path and query, and the link is valid
    only while the current time (``now``, defaulting to the UTC clock) is
    strictly before the ``exp`` timestamp.  Malformed, tampered, missing or
    expired signatures return ``False``.  Raises ``TypeError`` or
    ``ValueError`` only for invalid arguments such as an empty key or a naive
    ``now``.
    """
    if not isinstance(url, str):
        raise TypeError("url must be a str")
    _check_key(key)
    current = (
        datetime.now(timezone.utc)
        if now is None
        else _require_aware(now, "now")
    )

    parts = urlsplit(url)
    if parts.fragment:
        return False
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    signatures = [value for name, value in pairs if name == SIGNATURE_PARAM]
    expiries = [value for name, value in pairs if name == EXPIRES_PARAM]
    if len(signatures) != 1 or len(expiries) != 1:
        return False
    expiry_text = expiries[0]
    if not (expiry_text.isascii() and expiry_text.isdigit()):
        return False
    if int(expiry_text) <= int(current.timestamp()):
        return False

    unsigned_pairs = [(n, v) for n, v in pairs if n != SIGNATURE_PARAM]
    base = _base_url(parts.scheme, parts.netloc, parts.path)
    expected = _signature(key, base, unsigned_pairs)
    provided = signatures[0]
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("ascii"))

