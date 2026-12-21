"""HMAC-SHA256 webhook signature verification with a replay window.

A bot bridge delivers webhook events for a public repo or a private repo with
two headers: a Unix timestamp and a signature of the form ``sha256=<hex>``.
The signature is the HMAC-SHA256 of ``b"<timestamp>." + body`` keyed with the
shared secret, so the timestamp cannot be swapped without breaking it.

``verify_webhook`` returns a :class:`VerificationResult` whose ``reason`` is
one of :data:`REASONS`.  Untrusted header values never raise; they produce a
failing result instead.  Caller mistakes (wrong argument types, an empty
secret, a negative tolerance) raise ``TypeError`` or ``ValueError``.

Signatures are compared with :func:`hmac.compare_digest`, and the current
time is always passed in explicitly, so results are deterministic.  Only the
Python standard library is used.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

__all__ = [
    "DEFAULT_TOLERANCE_S",
    "MALFORMED_SIGNATURE",
    "MALFORMED_TIMESTAMP",
    "MISSING_SIGNATURE",
    "MISSING_TIMESTAMP",
    "OK",
    "REASONS",
    "SIGNATURE_MISMATCH",
    "SIGNATURE_PREFIX",
    "TIMESTAMP_IN_FUTURE",
    "TIMESTAMP_TOO_OLD",
    "VerificationResult",
    "compute_signature",
    "verify_webhook",
]

SIGNATURE_PREFIX = "sha256="
DEFAULT_TOLERANCE_S = 300

OK = "ok"
MISSING_SIGNATURE = "missing-signature"
MALFORMED_SIGNATURE = "malformed-signature"
MISSING_TIMESTAMP = "missing-timestamp"
MALFORMED_TIMESTAMP = "malformed-timestamp"
TIMESTAMP_TOO_OLD = "timestamp-too-old"
TIMESTAMP_IN_FUTURE = "timestamp-in-future"
SIGNATURE_MISMATCH = "signature-mismatch"

REASONS: tuple[str, ...] = (
    OK,
    MISSING_SIGNATURE,
    MALFORMED_SIGNATURE,
    MISSING_TIMESTAMP,
    MALFORMED_TIMESTAMP,
    TIMESTAMP_TOO_OLD,
    TIMESTAMP_IN_FUTURE,
    SIGNATURE_MISMATCH,
)

_HEX_DIGITS = frozenset("0123456789abcdef")
_DIGEST_HEX_LENGTH = hashlib.sha256().digest_size * 2


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying one webhook delivery."""

    valid: bool
    reason: str
    timestamp: int | None = None

    def __bool__(self) -> bool:
        return self.valid


def _check_secret(secret: object) -> bytes:
    if not isinstance(secret, (bytes, bytearray)):
        raise TypeError("secret must be bytes")
    if not secret:
        raise ValueError("secret must not be empty")
    return bytes(secret)


def _check_body(body: object) -> bytes:
    if not isinstance(body, (bytes, bytearray)):
        raise TypeError("body must be bytes")
    return bytes(body)


def _check_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _parse_timestamp(value: str) -> int | None:
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return int(text)


def _parse_signature(value: str) -> str | None:
    text = value.strip()
    if text[: len(SIGNATURE_PREFIX)].lower() != SIGNATURE_PREFIX:
        return None
    digest = text[len(SIGNATURE_PREFIX) :].lower()
    if len(digest) != _DIGEST_HEX_LENGTH or not set(digest) <= _HEX_DIGITS:
        return None
    return digest


def compute_signature(secret: bytes, timestamp: int, body: bytes) -> str:
    """Return the ``sha256=<hex>`` signature header for a delivery."""
    key = _check_secret(secret)
    stamp = _check_int(timestamp, "timestamp")
    payload = f"{stamp}.".encode("ascii") + _check_body(body)
    return SIGNATURE_PREFIX + hmac.new(key, payload, hashlib.sha256).hexdigest()


def verify_webhook(
    secret: bytes,
    body: bytes,
    signature_header: str | None,
    timestamp_header: str | None,
    *,
    now: int,
    tolerance_s: int = DEFAULT_TOLERANCE_S,
) -> VerificationResult:
    """Verify a webhook delivery's signature and replay-window timestamp.

    ``now`` is the receiver's current Unix time in seconds.  A delivery is
    accepted only when its timestamp lies within ``tolerance_s`` seconds of
    ``now`` (inclusive, in either direction) and its signature matches.
    """
    key = _check_secret(secret)
    payload = _check_body(body)
    current = _check_int(now, "now")
    tolerance = _check_int(tolerance_s, "tolerance_s")
    for field, header in (
        ("signature_header", signature_header),
        ("timestamp_header", timestamp_header),
    ):
        if header is not None and not isinstance(header, str):
            raise TypeError(f"{field} must be a str or None")

    if timestamp_header is None or not timestamp_header.strip():
        return VerificationResult(False, MISSING_TIMESTAMP)
    stamp = _parse_timestamp(timestamp_header)
    if stamp is None:
        return VerificationResult(False, MALFORMED_TIMESTAMP)
    if signature_header is None or not signature_header.strip():
        return VerificationResult(False, MISSING_SIGNATURE, stamp)
    digest = _parse_signature(signature_header)
    if digest is None:
        return VerificationResult(False, MALFORMED_SIGNATURE, stamp)
    if current - stamp > tolerance:
        return VerificationResult(False, TIMESTAMP_TOO_OLD, stamp)
    if stamp - current > tolerance:
        return VerificationResult(False, TIMESTAMP_IN_FUTURE, stamp)

    expected = compute_signature(key, stamp, payload)[len(SIGNATURE_PREFIX) :]
    if not hmac.compare_digest(expected.encode("ascii"), digest.encode("ascii")):
        return VerificationResult(False, SIGNATURE_MISMATCH, stamp)
    return VerificationResult(True, OK, stamp)
