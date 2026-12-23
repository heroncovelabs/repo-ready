"""Decode JWT header and payload segments without verifying signatures.

The inspector splits a compact JWS/JWT (``header.payload.signature``) and
decodes the first two segments.  Signatures are never verified; the third
segment is only checked for the strict base64url alphabet.

Strictness rules
----------------
* Each header/payload segment must be non-empty, use only the base64url
  alphabet (``A-Z a-z 0-9 - _``) and carry no padding (``=``).
* The segment length must be a valid base64 length (not ``1 mod 4``).
* The segment must be canonical: re-encoding the decoded bytes yields the
  exact input, so non-zero trailing bits are rejected.
* The decoded bytes must be UTF-8 and parse as a single JSON object.
  ``NaN``, ``Infinity`` and ``-Infinity`` literals and duplicate member
  names are rejected.
* The token must have exactly three dot-separated segments.  The signature
  segment may be empty (unsecured tokens) but must otherwise use the
  base64url alphabet.

Every failure raises :class:`JWTSegmentError` with a message naming the
offending part.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JWTSegmentError",
    "JWTInspection",
    "decode_segment",
    "inspect_token",
]

_BASE64URL_RE = re.compile(r"[A-Za-z0-9_-]*\Z")


class JWTSegmentError(ValueError):
    """Raised when a JWT or one of its segments is malformed."""


@dataclass(frozen=True)
class JWTInspection:
    """Decoded header and payload objects of a compact JWT."""

    header: dict[str, Any]
    payload: dict[str, Any]


def _reject_constant(name: str) -> Any:
    raise JWTSegmentError(f"JSON constant {name} is not allowed")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JWTSegmentError(f"duplicate JSON member name {key!r}")
        result[key] = value
    return result


def decode_segment(segment: str, *, name: str = "segment") -> dict[str, Any]:
    """Decode one strict base64url segment whose content must be a JSON object.

    ``name`` is used only in error messages.  Raises :class:`JWTSegmentError`
    for any non-string input, empty or non-base64url text, padding, invalid
    lengths, non-canonical encodings, invalid UTF-8, invalid JSON, or a JSON
    value that is not an object.
    """
    if not isinstance(segment, str):
        raise JWTSegmentError(f"{name} must be a str, not {type(segment).__name__}")
    if segment == "":
        raise JWTSegmentError(f"{name} is empty")
    if not _BASE64URL_RE.match(segment):
        raise JWTSegmentError(f"{name} contains characters outside strict base64url")
    if len(segment) % 4 == 1:
        raise JWTSegmentError(f"{name} has an invalid base64url length")

    padded = segment + "=" * (-len(segment) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (binascii.Error, ValueError) as exc:
        raise JWTSegmentError(f"{name} is not valid base64url: {exc}") from exc

    canonical = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    if canonical != segment:
        raise JWTSegmentError(f"{name} is not canonical base64url")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise JWTSegmentError(f"{name} is not valid UTF-8") from exc

    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except JWTSegmentError as exc:
        raise JWTSegmentError(f"{name} JSON is invalid: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise JWTSegmentError(f"{name} is not valid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise JWTSegmentError(f"{name} JSON is nested too deeply") from exc

    if not isinstance(value, dict):
        raise JWTSegmentError(f"{name} must decode to a JSON object")
    return value


def inspect_token(token: str) -> JWTInspection:
    """Split a compact JWT and decode its header and payload without verification.

    Raises :class:`JWTSegmentError` unless ``token`` is a ``str`` with exactly
    three dot-separated segments, a valid header and payload (see
    :func:`decode_segment`), and a signature segment that is either empty or
    uses only the base64url alphabet.
    """
    if not isinstance(token, str):
        raise JWTSegmentError(f"token must be a str, not {type(token).__name__}")

    parts = token.split(".")
    if len(parts) != 3:
        raise JWTSegmentError(
            f"token must have 3 dot-separated segments, found {len(parts)}"
        )
    header_part, payload_part, signature_part = parts

    header = decode_segment(header_part, name="header")
    payload = decode_segment(payload_part, name="payload")

    if not _BASE64URL_RE.match(signature_part):
        raise JWTSegmentError("signature contains characters outside strict base64url")

    return JWTInspection(header=header, payload=payload)
