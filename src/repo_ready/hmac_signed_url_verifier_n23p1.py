"""Sign and verify URL query parameters with HMAC-SHA256 and UTC expirations.

``sign_url`` appends two reserved query parameters to an absolute
``http``/``https`` URL:

- ``expires``: the expiration instant as an explicit UTC timestamp in the form
  ``YYYY-MM-DDTHH:MM:SSZ`` (sub-second precision is truncated, so a URL never
  outlives the requested instant);
- ``signature``: the lowercase hex HMAC-SHA256 of a canonical message.

The canonical message covers the lowercased scheme, the network location, the
path, and every decoded query parameter except ``signature`` (including
``expires``), sorted by name then value and re-encoded with ``quote``.  The
signature therefore does not depend on parameter order or percent-encoding
choices, and the same inputs always produce the same signed URL.

``verify_url`` recomputes the signature, compares it with
``hmac.compare_digest`` before trusting any other value, then rejects the URL
when ``now`` is at or after its expiration.  Every failure raises a
``SignedUrlError`` subclass; messages never include key material.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timezone
from urllib.parse import (
    SplitResult,
    parse_qsl,
    quote,
    urlencode,
    urlsplit,
    urlunsplit,
)

EXPIRES_PARAM = "expires"
SIGNATURE_PARAM = "signature"
RESERVED_PARAMS = frozenset({EXPIRES_PARAM, SIGNATURE_PARAM})

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_SIGNATURE_LENGTH = hashlib.sha256().digest_size * 2
_HEX_DIGITS = frozenset("0123456789abcdef")

QueryPairs = tuple[tuple[str, str], ...]


class SignedUrlError(ValueError):
    """Raised when a URL, key, or timestamp cannot be signed or verified."""


class InvalidSignatureError(SignedUrlError):
    """Raised when the signature is missing, malformed, or does not match."""


class ExpiredUrlError(SignedUrlError):
    """Raised when a correctly signed URL has reached its expiration."""


def format_utc_timestamp(moment: datetime) -> str:
    """Return ``moment`` as ``YYYY-MM-DDTHH:MM:SSZ`` in UTC.

    ``moment`` must be timezone-aware; sub-second precision is truncated.
    """
    return _require_aware(moment, "moment").strftime(_TIMESTAMP_FORMAT)


def parse_utc_timestamp(value: str) -> datetime:
    """Parse a strict ``YYYY-MM-DDTHH:MM:SSZ`` string into an aware UTC datetime."""
    if not isinstance(value, str):
        raise TypeError("timestamp must be a str")
    try:
        parsed = datetime.strptime(value, _TIMESTAMP_FORMAT)
    except ValueError:
        raise SignedUrlError("timestamp must match YYYY-MM-DDTHH:MM:SSZ") from None
    # strptime tolerates unpadded fields; require the exact canonical spelling.
    if parsed.strftime(_TIMESTAMP_FORMAT) != value:
        raise SignedUrlError("timestamp must match YYYY-MM-DDTHH:MM:SSZ")
    return parsed.replace(tzinfo=timezone.utc)


def sign_url(url: str, key: bytes, expires_at: datetime) -> str:
    """Return ``url`` with ``expires`` and ``signature`` query parameters added.

    Existing parameters keep their order and are re-encoded; the URL must not
    already contain a reserved parameter or a fragment.
    """
    _require_key(key)
    parts, pairs = _split_url(url)
    reserved = sorted({name for name, _ in pairs} & RESERVED_PARAMS)
    if reserved:
        raise SignedUrlError(f"url already contains reserved parameter: {reserved[0]}")
    signed_pairs = pairs + ((EXPIRES_PARAM, format_utc_timestamp(expires_at)),)
    signature = _compute_signature(key, parts.scheme, parts.netloc, parts.path, signed_pairs)
    query = _encode(signed_pairs + ((SIGNATURE_PARAM, signature),))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


def verify_url(url: str, key: bytes, now: datetime) -> QueryPairs:
    """Verify a URL produced by ``sign_url`` and return its non-reserved parameters.

    Parameters are returned in their original order.  Raises
    ``InvalidSignatureError`` when the signature does not authenticate the
    URL, ``ExpiredUrlError`` when ``now`` is at or after the expiration, and
    ``SignedUrlError`` for any other malformed input.
    """
    _require_key(key)
    current = _require_aware(now, "now")
    parts, pairs = _split_url(url)

    signatures = [value for name, value in pairs if name == SIGNATURE_PARAM]
    if len(signatures) != 1:
        raise InvalidSignatureError("url must contain exactly one signature parameter")
    expirations = [value for name, value in pairs if name == EXPIRES_PARAM]
    if len(expirations) != 1:
        raise InvalidSignatureError("url must contain exactly one expires parameter")
    provided = signatures[0]
    if len(provided) != _SIGNATURE_LENGTH or not set(provided) <= _HEX_DIGITS:
        raise InvalidSignatureError("signature must be 64 lowercase hex characters")

    signed_pairs = tuple(pair for pair in pairs if pair[0] != SIGNATURE_PARAM)
    expected = _compute_signature(key, parts.scheme, parts.netloc, parts.path, signed_pairs)
    if not hmac.compare_digest(expected.encode("ascii"), provided.encode("ascii")):
        raise InvalidSignatureError("signature does not match")

    expires_at = parse_utc_timestamp(expirations[0])
    if current >= expires_at:
        raise ExpiredUrlError(f"url expired at {expirations[0]}")
    return tuple(pair for pair in pairs if pair[0] not in RESERVED_PARAMS)


def _compute_signature(
    key: bytes, scheme: str, netloc: str, path: str, pairs: QueryPairs
) -> str:
    message = "\n".join((scheme.lower(), netloc, path, _encode(tuple(sorted(pairs)))))
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()


def _encode(pairs: QueryPairs) -> str:
    return urlencode(pairs, quote_via=quote, safe="")


def _split_url(url: str) -> tuple[SplitResult, QueryPairs]:
    if not isinstance(url, str):
        raise TypeError("url must be a str")
    try:
        parts = urlsplit(url)
    except ValueError:
        raise SignedUrlError("url is malformed") from None
    if parts.scheme.lower() not in _ALLOWED_SCHEMES or not parts.netloc:
        raise SignedUrlError("url must be an absolute http or https URL")
    if parts.fragment or url.endswith("#"):
        raise SignedUrlError("url must not contain a fragment")
    try:
        pairs = parse_qsl(
            parts.query,
            keep_blank_values=True,
            strict_parsing=bool(parts.query),
            errors="strict",
        )
    except (ValueError, UnicodeDecodeError):
        raise SignedUrlError("url query string is malformed") from None
    return parts, tuple(pairs)


def _require_key(key: bytes) -> None:
    if not isinstance(key, bytes):
        raise TypeError("key must be bytes")
    if not key:
        raise SignedUrlError("key must not be empty")


def _require_aware(moment: datetime, name: str) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"{name} must be a datetime")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise SignedUrlError(f"{name} must be timezone-aware")
    return moment.astimezone(timezone.utc)
