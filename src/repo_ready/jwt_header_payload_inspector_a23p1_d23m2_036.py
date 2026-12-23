"""Decode the header and payload segments of a JSON Web Token without verifying it.

A compact JWT is three base64url segments joined by ``.``:
``header.payload.signature``.  This module only inspects the first two.  It
never checks the signature, the ``alg`` value or any claim, so its output must
not be used as proof of authenticity.

Segment rules (strict RFC 7515 base64url, no padding):

* The alphabet is ``A-Z a-z 0-9 - _`` only.  ``+``, ``/``, ``=`` and whitespace
  are rejected.
* The segment must not be empty.
* A length with remainder 1 modulo 4 can never come from a whole number of
  bytes and is rejected.
* The final character must not carry non-zero padding bits, so every segment
  has exactly one canonical spelling.

Each decoded segment must be UTF-8 JSON whose top-level value is an object.

Only the Python standard library is used; results are fully deterministic.
"""

import base64
import binascii
import json

__all__ = ["JwtFormatError", "decode_jwt_segment", "inspect_jwt"]

_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


class JwtFormatError(ValueError):
    """Raised when a token or one of its segments is malformed."""


def _reject_constant(name: str) -> None:
    raise JwtFormatError(f"non-standard JSON constant {name}")


def decode_jwt_segment(segment: str) -> bytes:
    """Decode one unpadded base64url segment into bytes.

    Args:
        segment: The raw segment text.

    Returns:
        The decoded bytes.

    Raises:
        TypeError: If ``segment`` is not a ``str``.
        JwtFormatError: If the segment is empty, uses characters outside the
            base64url alphabet, has an impossible length, or is not the
            canonical encoding of its bytes.
    """
    if not isinstance(segment, str):
        raise TypeError(f"segment must be a str, got {type(segment).__name__}")
    if not segment:
        raise JwtFormatError("segment is empty")
    bad = sorted({char for char in segment if char not in _ALPHABET})
    if bad:
        raise JwtFormatError(f"segment contains characters outside base64url: {bad!r}")
    if len(segment) % 4 == 1:
        raise JwtFormatError(f"segment length {len(segment)} is not a valid base64url length")
    padded = segment + "=" * (-len(segment) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    except binascii.Error as exc:
        raise JwtFormatError(f"invalid base64url segment: {exc}") from exc
    if base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii") != segment:
        raise JwtFormatError("segment has non-zero trailing padding bits")
    return raw


def _decode_object(segment: str, name: str) -> dict:
    raw = decode_jwt_segment(segment)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise JwtFormatError(f"{name} is not valid UTF-8: {exc.reason}") from exc
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except JwtFormatError:
        raise
    except json.JSONDecodeError as exc:
        raise JwtFormatError(f"{name} is not valid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise JwtFormatError(f"{name} must be a JSON object, got {type(value).__name__}")
    return value


def inspect_jwt(token: str) -> dict:
    """Decode the header and payload of a compact JWT without verifying it.

    Args:
        token: A compact serialisation with exactly three ``.``-separated
            parts.  The signature part is not decoded or checked, but it may
            be empty (as in an unsecured JWT).

    Returns:
        A dict with ``header`` and ``payload``, each a JSON object (``dict``)
        decoded from the matching segment.

    Raises:
        TypeError: If ``token`` is not a ``str``.
        JwtFormatError: If the token does not have three parts, or the header
            or payload segment is not strict base64url encoding of a JSON
            object.
    """
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    parts = token.split(".")
    if len(parts) != 3:
        raise JwtFormatError(f"token must have 3 dot-separated parts, got {len(parts)}")
    header_segment, payload_segment, _signature = parts
    return {
        "header": _decode_object(header_segment, "header"),
        "payload": _decode_object(payload_segment, "payload"),
    }
