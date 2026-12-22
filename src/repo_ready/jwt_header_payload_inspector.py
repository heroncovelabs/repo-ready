"""Decode the header and payload of a compact JWT without verifying it.

The inspector splits a JWS compact serialization (``header.payload.signature``)
and decodes the first two segments for inspection.  **No signature is
verified**; the result must never be used to make trust decisions.

Strictness rules
----------------
* The token must be a ``str`` with exactly three ``.``-separated segments.
* Header and payload segments must be non-empty, paddingless base64url
  (``A-Z``, ``a-z``, ``0-9``, ``-``, ``_``).  ``=`` padding, standard base64
  characters (``+`` and ``/``), whitespace, impossible lengths (``len % 4 ==
  1``) and non-canonical encodings (non-zero unused trailing bits) are all
  rejected.
* The signature segment may be empty (unsecured JWTs); otherwise it obeys the
  same base64url rules but is never decoded further.
* Decoded header and payload bytes must be UTF-8 and parse as a single JSON
  object.  Duplicate member names and the non-standard ``NaN``/``Infinity``
  literals are rejected.

All failures raise :class:`JwtInspectionError` (a :class:`ValueError`) naming
the offending segment; a non-``str`` token raises :class:`TypeError`.

Only the Python standard library is used; results are fully deterministic.
"""

import base64
import binascii
import json
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JwtInspection",
    "JwtInspectionError",
    "decode_base64url_segment",
    "decode_json_object_segment",
    "inspect_jwt",
]

_BASE64URL_RE = re.compile(r"[A-Za-z0-9_-]*")


class JwtInspectionError(ValueError):
    """Raised when a token or one of its segments is malformed."""


@dataclass(frozen=True)
class JwtInspection:
    """Decoded, unverified view of a compact JWT."""

    header: dict[str, Any]
    payload: dict[str, Any]
    signature: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for deterministic serialization."""
        return {
            "header": self.header,
            "payload": self.payload,
            "signature": self.signature,
            "verified": False,
        }

    def to_json(self) -> str:
        """Return the inspection as JSON with sorted keys."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def decode_base64url_segment(segment: str, name: str = "segment") -> bytes:
    """Decode a strict, paddingless base64url ``segment`` into bytes."""
    if not isinstance(segment, str):
        raise TypeError(f"{name} must be a str, got {type(segment).__name__}")
    if "=" in segment:
        raise JwtInspectionError(f"{name} must not contain base64 padding")
    if not _BASE64URL_RE.fullmatch(segment):
        raise JwtInspectionError(f"{name} contains non-base64url characters")
    if len(segment) % 4 == 1:
        raise JwtInspectionError(f"{name} has an invalid base64url length")
    padded = segment + "=" * (-len(segment) % 4)
    try:
        data = base64.urlsafe_b64decode(padded)
    except binascii.Error as exc:  # pragma: no cover - guarded by checks above
        raise JwtInspectionError(f"{name} is not valid base64url") from exc
    if base64.urlsafe_b64encode(data).decode("ascii").rstrip("=") != segment:
        raise JwtInspectionError(f"{name} is not canonical base64url")
    return data


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JwtInspectionError(f"duplicate JSON member name {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise JwtInspectionError(f"non-standard JSON constant {name}")


def decode_json_object_segment(segment: str, name: str = "segment") -> dict[str, Any]:
    """Decode a base64url ``segment`` that must hold a UTF-8 JSON object."""
    if segment == "":
        raise JwtInspectionError(f"{name} must not be empty")
    data = decode_base64url_segment(segment, name)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise JwtInspectionError(f"{name} is not valid UTF-8") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except JwtInspectionError as exc:
        raise JwtInspectionError(f"{name}: {exc}") from exc
    except (ValueError, RecursionError) as exc:
        raise JwtInspectionError(f"{name} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise JwtInspectionError(f"{name} must be a JSON object, got {type(value).__name__}")
    return value


def inspect_jwt(token: str) -> JwtInspection:
    """Split ``token`` and decode its header and payload without verification."""
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    parts = token.split(".")
    if len(parts) != 3:
        raise JwtInspectionError(f"token must have exactly 3 segments, got {len(parts)}")
    header_segment, payload_segment, signature = parts
    header = decode_json_object_segment(header_segment, "header")
    payload = decode_json_object_segment(payload_segment, "payload")
    if signature:
        decode_base64url_segment(signature, "signature")
    return JwtInspection(header=header, payload=payload, signature=signature)
