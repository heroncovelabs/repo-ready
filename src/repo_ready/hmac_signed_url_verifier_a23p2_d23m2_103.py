"""Sign and verify URL query parameters with HMAC-SHA256 and UTC expiry.

A signed parameter set is a plain mapping of string keys to string values
that additionally carries two reserved parameters:

* ``exp`` - the expiration instant as whole seconds since the Unix epoch (UTC).
* ``sig`` - the lowercase hex HMAC-SHA256 of the canonical query string.

The canonical query string is built from every other parameter plus ``exp``,
sorted by key, percent-encoded with :func:`urllib.parse.quote` and joined with
``&``. A signature is valid only when it matches under constant-time comparison
and the verification instant is strictly before the expiration instant.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Mapping
from urllib.parse import quote, urlencode

__all__ = [
    "EXPIRES_PARAM",
    "SIGNATURE_PARAM",
    "REASON_OK",
    "REASON_MISSING_SIGNATURE",
    "REASON_MISSING_EXPIRATION",
    "REASON_MALFORMED_EXPIRATION",
    "REASON_BAD_SIGNATURE",
    "REASON_EXPIRED",
    "VerificationResult",
    "sign_params",
    "verify_params",
]

SIGNATURE_PARAM = "sig"
EXPIRES_PARAM = "exp"

REASON_OK = "ok"
REASON_MISSING_SIGNATURE = "missing_signature"
REASON_MISSING_EXPIRATION = "missing_expiration"
REASON_MALFORMED_EXPIRATION = "malformed_expiration"
REASON_BAD_SIGNATURE = "bad_signature"
REASON_EXPIRED = "expired"

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_SECOND = timedelta(seconds=1)
_EXPIRY_PATTERN = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of :func:`verify_params`.

    ``valid`` is True only when ``reason`` is :data:`REASON_OK`.
    ``expires_at`` is the parsed expiration in epoch seconds when the ``exp``
    parameter was well formed, otherwise None.
    """

    valid: bool
    reason: str
    expires_at: int | None


def _validate_secret(secret: object) -> bytes:
    if not isinstance(secret, bytes):
        raise TypeError("secret must be bytes")
    if len(secret) == 0:
        raise ValueError("secret must not be empty")
    return secret


def _validate_params(params: object) -> Dict[str, str]:
    if not isinstance(params, Mapping):
        raise TypeError("params must be a mapping of str to str")
    checked: Dict[str, str] = {}
    for key, value in params.items():
        if not isinstance(key, str):
            raise TypeError("parameter names must be str")
        if key == "":
            raise ValueError("parameter names must not be empty")
        if not isinstance(value, str):
            raise TypeError(f"value for parameter {key!r} must be str")
        checked[key] = value
    return checked


def _validate_instant(instant: object, name: str) -> int:
    if not isinstance(instant, datetime):
        raise TypeError(f"{name} must be a datetime")
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return (instant - _EPOCH) // _ONE_SECOND


def _canonical_query(params: Mapping[str, str]) -> str:
    return urlencode(sorted(params.items()), quote_via=quote, safe="")


def _sign(secret: bytes, params: Mapping[str, str]) -> str:
    message = _canonical_query(params).encode("utf-8")
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def sign_params(
    params: Mapping[str, str], secret: bytes, expires_at: datetime
) -> Dict[str, str]:
    """Return a new mapping with ``exp`` and ``sig`` added to ``params``.

    ``expires_at`` must be timezone-aware; it is converted to whole UTC epoch
    seconds (fractional seconds are truncated toward the past). The input
    mapping is not modified. Raises TypeError for wrong argument types,
    ValueError for an empty secret, naive ``expires_at``, or when ``params``
    already contains the reserved ``exp`` or ``sig`` names.
    """
    key_bytes = _validate_secret(secret)
    checked = _validate_params(params)
    exp_seconds = _validate_instant(expires_at, "expires_at")
    for reserved in (EXPIRES_PARAM, SIGNATURE_PARAM):
        if reserved in checked:
            raise ValueError(f"parameter name {reserved!r} is reserved")
    signed: Dict[str, str] = dict(checked)
    signed[EXPIRES_PARAM] = str(exp_seconds)
    signed[SIGNATURE_PARAM] = _sign(key_bytes, signed)
    return signed


def verify_params(
    params: Mapping[str, str], secret: bytes, now: datetime
) -> VerificationResult:
    """Check a signed parameter set against the instant ``now``.

    Checks run in this order: presence of ``sig``, presence of ``exp``,
    well-formedness of ``exp`` (ASCII digits only), signature (constant-time
    comparison), then expiry (valid only while ``now`` is strictly before the
    expiration instant). Failures are reported through the returned
    :class:`VerificationResult`, never by exception. Raises TypeError or
    ValueError only for invalid arguments such as a naive ``now`` or an empty
    secret.
    """
    key_bytes = _validate_secret(secret)
    checked = _validate_params(params)
    now_seconds = _validate_instant(now, "now")

    provided_sig = checked.get(SIGNATURE_PARAM)
    if provided_sig is None:
        return VerificationResult(False, REASON_MISSING_SIGNATURE, None)

    raw_exp = checked.get(EXPIRES_PARAM)
    if raw_exp is None:
        return VerificationResult(False, REASON_MISSING_EXPIRATION, None)
    if _EXPIRY_PATTERN.fullmatch(raw_exp) is None:
        return VerificationResult(False, REASON_MALFORMED_EXPIRATION, None)
    exp_seconds = int(raw_exp)

    unsigned = {k: v for k, v in checked.items() if k != SIGNATURE_PARAM}
    expected_sig = _sign(key_bytes, unsigned)
    if not hmac.compare_digest(
        provided_sig.encode("utf-8"), expected_sig.encode("utf-8")
    ):
        return VerificationResult(False, REASON_BAD_SIGNATURE, exp_seconds)

    if now_seconds >= exp_seconds:
        return VerificationResult(False, REASON_EXPIRED, exp_seconds)
    return VerificationResult(True, REASON_OK, exp_seconds)
