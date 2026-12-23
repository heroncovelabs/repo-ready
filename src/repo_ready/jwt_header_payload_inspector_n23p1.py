"""Inspect the header and payload of a compact JWT without verifying it.

**Nothing returned here is authenticated.**  The signature is never verified and
claims such as ``exp``, ``nbf`` or ``aud`` are never evaluated, so the result
must not drive any authentication or authorization decision.

A token must be a string of exactly three ``.``-separated segments
(``header.payload.signature``).  Surrounding whitespace and prefixes such as
``Bearer `` are not stripped.  Five-segment encrypted tokens are rejected.

Every segment must be canonical, paddingless base64url (RFC 4648 section 5,
as used by RFC 7515): only ``A-Z a-z 0-9 - _``, no ``=`` padding, no
whitespace, a length that is not ``1`` modulo ``4`` and zero unused trailing
bits.  The signature segment may be empty (an unsecured token).

The decoded header and payload must each be a single JSON object encoded as
UTF-8 without a byte order mark.  Duplicate member names (at any depth),
``NaN``, ``Infinity``, numbers that overflow to infinity and documents too
large or deeply nested for :mod:`json` to parse are rejected.

Error messages name the offending segment but never echo token contents.
Only the Python standard library is used; results are fully deterministic.
"""

import base64
import json
import math
import re

__all__ = ["JwtFormatError", "inspect_jwt"]

_BASE64URL = re.compile(r"[A-Za-z0-9_-]*")


class JwtFormatError(ValueError):
    """Raised when a token is not a well-formed, strictly encoded JWT."""


def _decode_segment(segment: str, name: str) -> bytes:
    """Decode one canonical, paddingless base64url segment."""
    if not _BASE64URL.fullmatch(segment):
        raise JwtFormatError(f"{name}: invalid base64url character or padding")
    if len(segment) % 4 == 1:
        raise JwtFormatError(f"{name}: invalid base64url length")
    data = base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
    # The decoder ignores unused trailing bits, so require a round trip.
    if base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii") != segment:
        raise JwtFormatError(f"{name}: non-canonical base64url trailing bits")
    return data


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise JwtFormatError("duplicate member name")
    return result


def _reject_constant(_name: str) -> None:
    raise JwtFormatError("non-standard JSON constant")


def _finite_float(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):
        raise JwtFormatError("number out of range")
    return value


def _decode_object(segment: str, name: str) -> dict:
    """Decode a segment that must contain a single JSON object."""
    if not segment:
        raise JwtFormatError(f"{name}: segment is empty")
    data = _decode_segment(segment, name)
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except UnicodeDecodeError:
        raise JwtFormatError(f"{name}: invalid UTF-8") from None
    except JwtFormatError as exc:
        raise JwtFormatError(f"{name}: {exc}") from None
    except (ValueError, RecursionError):
        # Syntax errors, over-long integers and excessive nesting.
        raise JwtFormatError(f"{name}: invalid or unparseable JSON") from None
    if not isinstance(value, dict):
        raise JwtFormatError(f"{name}: JSON value is not an object")
    return value


def inspect_jwt(token: str) -> dict:
    """Decode the header and payload of ``token`` without verifying it.

    Args:
        token: A compact-serialization JWT.  Non-``str`` values raise
            ``TypeError``.

    Returns:
        A dict with ``header`` and ``payload`` (the decoded JSON objects),
        ``signature_present`` (true when the third segment is non-empty) and
        ``signature_verified``, which is always false.

    Raises:
        JwtFormatError: The token violates any rule in the module docstring.
    """
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    segments = token.split(".")
    if len(segments) != 3:
        raise JwtFormatError(f"expected 3 segments, got {len(segments)}")
    header_segment, payload_segment, signature_segment = segments
    header = _decode_object(header_segment, "header")
    payload = _decode_object(payload_segment, "payload")
    _decode_segment(signature_segment, "signature")
    return {
        "header": header,
        "payload": payload,
        "signature_present": bool(signature_segment),
        "signature_verified": False,
    }
