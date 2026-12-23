"""Decode JWT header and payload segments without verifying signatures.

A JWT is three dot-separated segments: ``header.payload.signature``.  This
module decodes the header and payload and never checks the signature, so the
result must not be trusted as an authenticated claim set.

Strictness rules
----------------
* Header and payload segments must be non-empty and use the unpadded
  base64url alphabet (``A-Z``, ``a-z``, ``0-9``, ``-``, ``_``).  Padding
  (``=``), standard base64 characters (``+``, ``/``), whitespace and any other
  character are rejected.
* A segment whose length is ``1 mod 4`` is impossible and is rejected.
* The segment must be canonical: re-encoding the decoded bytes must reproduce
  the input exactly, so non-zero trailing bits are rejected.
* Decoded bytes must be UTF-8 JSON whose top-level value is an object.
  ``NaN``, ``Infinity`` and ``-Infinity`` are rejected.
* The signature segment may be empty (unsecured tokens) or must use the
  unpadded base64url alphabet.  It is never decoded.

Errors
------
Malformed input raises :class:`JWTInspectionError` (a ``ValueError``).  A
non-``str`` argument raises ``TypeError``.

Only the Python standard library is used; results are deterministic.
"""

import base64
import binascii
import json
import re
from typing import Any

__all__ = ["JWTInspectionError", "decode_base64url_segment", "inspect_jwt"]

_BASE64URL_RE = re.compile(r"[A-Za-z0-9_-]*")


class JWTInspectionError(ValueError):
    """Raised when a JWT or one of its segments is malformed."""


def _reject_constant(name: str) -> Any:
    """Reject the non-standard JSON constants ``NaN`` and ``Infinity``."""
    raise ValueError(f"non-finite JSON constant {name} is not allowed")


def decode_base64url_segment(segment: str, *, name: str = "segment") -> bytes:
    """Decode one unpadded, canonical base64url segment into bytes.

    Args:
        segment: Text to decode.  Must be non-empty and use only the unpadded
            base64url alphabet.
        name: Label used in error messages.

    Returns:
        The decoded bytes.

    Raises:
        TypeError: ``segment`` is not a ``str``.
        JWTInspectionError: The segment is empty, uses characters outside the
            base64url alphabet, has an impossible length, or is non-canonical.
    """
    if not isinstance(segment, str):
        raise TypeError(f"{name} must be a str, got {type(segment).__name__}")
    if not segment:
        raise JWTInspectionError(f"{name} is empty")
    if _BASE64URL_RE.fullmatch(segment) is None:
        raise JWTInspectionError(
            f"{name} contains characters outside the unpadded base64url alphabet"
        )
    if len(segment) % 4 == 1:
        raise JWTInspectionError(f"{name} has an impossible base64 length {len(segment)}")

    padded = segment + "=" * (-len(segment) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded)
    except (binascii.Error, ValueError) as exc:
        raise JWTInspectionError(f"{name} is not valid base64url") from exc

    if base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii") != segment:
        raise JWTInspectionError(f"{name} is not canonical base64url")
    return decoded


def _decode_json_object(raw: bytes, name: str) -> dict[str, Any]:
    """Parse UTF-8 JSON bytes and require the top-level value to be an object."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise JWTInspectionError(f"{name} is not valid UTF-8") from exc

    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise JWTInspectionError(f"{name} is not valid JSON: {exc}") from exc

    if not isinstance(value, dict):
        raise JWTInspectionError(f"{name} must be a JSON object, got {type(value).__name__}")
    return value


def inspect_jwt(token: str) -> dict[str, Any]:
    """Decode the header and payload of a JWT without verifying its signature.

    Args:
        token: A compact JWT string of the form ``header.payload.signature``.
            The string is not stripped; surrounding whitespace is an error.

    Returns:
        A dict with keys ``header`` and ``payload`` (both JSON objects) and
        ``signature_present`` (``True`` when the signature segment is
        non-empty).  The signature itself is not decoded or verified.

    Raises:
        TypeError: ``token`` is not a ``str``.
        JWTInspectionError: The token does not have exactly three segments, a
            header, payload or signature segment is malformed, or the header
            or payload is not a UTF-8 JSON object.
    """
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")

    parts = token.split(".")
    if len(parts) != 3:
        raise JWTInspectionError(f"expected 3 dot-separated segments, got {len(parts)}")
    header_segment, payload_segment, signature_segment = parts

    header = _decode_json_object(
        decode_base64url_segment(header_segment, name="header"), "header"
    )
    payload = _decode_json_object(
        decode_base64url_segment(payload_segment, name="payload"), "payload"
    )

    if signature_segment and _BASE64URL_RE.fullmatch(signature_segment) is None:
        raise JWTInspectionError(
            "signature contains characters outside the unpadded base64url alphabet"
        )

    return {
        "header": header,
        "payload": payload,
        "signature_present": bool(signature_segment),
    }
