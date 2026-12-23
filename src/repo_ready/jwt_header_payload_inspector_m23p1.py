"""Inspect the header and payload of a JSON Web Token without verifying it.

``inspect_jwt`` splits a compact-serialized JWT (``header.payload.signature``)
and decodes the first two segments into JSON objects.  The signature is never
checked: the result must not be trusted as proof of authenticity.

Segments must be strict, unpadded base64url (RFC 7515 section 2): only the
characters ``A-Z a-z 0-9 - _`` are accepted, no ``=`` padding, no whitespace,
no length that is impossible for base64, and no non-canonical trailing bits.
Each decoded header or payload must be UTF-8 encoded JSON whose top level is
an object.  Any violation raises ``ValueError``.  Only the standard library is
used, and identical input always yields identical output.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_SEGMENT_LENGTH",
    "MAX_TOKEN_LENGTH",
    "JWTParts",
    "decode_base64url",
    "decode_json_object",
    "inspect_jwt",
]

MAX_SEGMENT_LENGTH = 8192
MAX_TOKEN_LENGTH = 3 * MAX_SEGMENT_LENGTH + 2

_BASE64URL_RE = re.compile(r"[A-Za-z0-9_-]*")


@dataclass(frozen=True)
class JWTParts:
    """Decoded header and payload of a JWT plus the raw signature segment.

    ``signature`` is the undecoded, validated base64url text; it may be empty
    for an unsecured token.  The signature is not verified.
    """

    header: dict[str, Any]
    payload: dict[str, Any]
    signature: str


def inspect_jwt(token: str) -> JWTParts:
    """Decode the header and payload of ``token`` without verifying it.

    Raises ``ValueError`` when ``token`` is not a string, is longer than
    :data:`MAX_TOKEN_LENGTH`, does not have exactly three dot-separated
    segments, or when the header or payload is not strict base64url encoding
    of a JSON object.  The signature segment must be strict base64url text
    but may be empty.
    """
    if not isinstance(token, str):
        raise ValueError("token must be a string")
    if len(token) > MAX_TOKEN_LENGTH:
        raise ValueError(f"token must be at most {MAX_TOKEN_LENGTH} characters")
    segments = token.split(".")
    if len(segments) != 3:
        raise ValueError("token must have exactly three dot-separated segments")
    header_segment, payload_segment, signature = segments
    header = decode_json_object(header_segment, "header")
    payload = decode_json_object(payload_segment, "payload")
    _check_base64url(signature, "signature", allow_empty=True)
    return JWTParts(header=header, payload=payload, signature=signature)


def decode_json_object(segment: str, name: str = "segment") -> dict[str, Any]:
    """Decode a base64url ``segment`` that must hold a UTF-8 JSON object."""
    raw = decode_base64url(segment, name)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{name} is not valid UTF-8") from None
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise ValueError(f"{name} is not valid JSON") from None
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def decode_base64url(segment: str, name: str = "segment") -> bytes:
    """Strictly decode unpadded base64url ``segment`` to bytes.

    Empty input, padding, non-alphabet characters, impossible lengths and
    non-canonical trailing bits all raise ``ValueError``.
    """
    _check_base64url(segment, name, allow_empty=False)
    padded = segment + "=" * (-len(segment) % 4)
    try:
        decoded = base64.b64decode(padded, altchars=b"-_", validate=True)
    except binascii.Error:
        raise ValueError(f"{name} is not valid base64url") from None
    if base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii") != segment:
        raise ValueError(f"{name} is not canonical base64url")
    return decoded


def _check_base64url(segment: str, name: str, *, allow_empty: bool) -> None:
    if not isinstance(segment, str):
        raise ValueError(f"{name} must be a string")
    if not segment:
        if allow_empty:
            return
        raise ValueError(f"{name} must not be empty")
    if len(segment) > MAX_SEGMENT_LENGTH:
        raise ValueError(f"{name} must be at most {MAX_SEGMENT_LENGTH} characters")
    if _BASE64URL_RE.fullmatch(segment) is None:
        raise ValueError(f"{name} contains characters outside unpadded base64url")
    if len(segment) % 4 == 1:
        raise ValueError(f"{name} has an impossible base64url length")


def _reject_constant(name: str) -> Any:
    raise ValueError(f"JSON constant {name} is not allowed")
