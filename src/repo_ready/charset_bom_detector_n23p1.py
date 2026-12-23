"""Detect Unicode byte-order marks and decode payloads without guessing.

Only a leading byte-order mark (BOM) is used to identify an encoding: UTF-8,
UTF-16LE/BE, or UTF-32LE/BE.  Payload contents are never sniffed.  Data with no
BOM is decoded only when the caller names an encoding explicitly.

The UTF-32LE BOM (``FF FE 00 00``) begins with the UTF-16LE BOM (``FF FE``), so
the longer mark is matched first.  Consequently, UTF-16LE text whose first
character is U+0000 is reported as UTF-32LE.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass

__all__ = [
    "BomMatch",
    "DecodedPayload",
    "MissingBomError",
    "decode_payload",
    "detect_bom",
]


@dataclass(frozen=True)
class BomMatch:
    """A recognized byte-order mark and the codec for the bytes after it."""

    encoding: str
    bom: bytes


@dataclass(frozen=True)
class DecodedPayload:
    """Decoded text, the codec used, and the BOM removed (``b""`` if none)."""

    text: str
    encoding: str
    bom: bytes


class MissingBomError(ValueError):
    """Raised when data has no BOM and no fallback encoding was given."""


# Longest marks first: the UTF-32LE mark starts with the UTF-16LE mark.
_MARKS = (
    BomMatch("utf-32-le", codecs.BOM_UTF32_LE),
    BomMatch("utf-32-be", codecs.BOM_UTF32_BE),
    BomMatch("utf-8", codecs.BOM_UTF8),
    BomMatch("utf-16-le", codecs.BOM_UTF16_LE),
    BomMatch("utf-16-be", codecs.BOM_UTF16_BE),
)

# Without a BOM these codecs silently assume the platform's byte order.
_AMBIGUOUS_FALLBACKS = frozenset({"utf-16", "utf-32"})


def detect_bom(data: bytes | bytearray | memoryview) -> BomMatch | None:
    """Return the BOM at the start of ``data``, or ``None`` if there is none."""
    head = bytes(memoryview(data)[:4])
    for match in _MARKS:
        if head.startswith(match.bom):
            return match
    return None


def decode_payload(
    data: bytes | bytearray | memoryview,
    *,
    fallback: str | None = None,
) -> DecodedPayload:
    """Strictly decode ``data`` according to its BOM.

    Exactly one leading BOM is removed; any later U+FEFF is kept as content.
    A BOM always takes precedence over ``fallback``, which applies only to data
    without one.

    Raises:
        MissingBomError: there is no BOM and ``fallback`` is ``None``.
        UnicodeDecodeError: the payload is malformed or truncated.  Its
            ``object``, ``start`` and ``end`` refer to the original ``data``,
            including the BOM.
        ValueError: ``fallback`` is ``utf-16`` or ``utf-32``, which do not
            specify a byte order.
        LookupError: ``fallback`` is not a known text encoding.
        TypeError: ``data`` is not bytes-like.
    """
    if fallback is not None and codecs.lookup(fallback).name in _AMBIGUOUS_FALLBACKS:
        raise ValueError(f"fallback {fallback!r} does not specify a byte order")

    raw = bytes(memoryview(data))
    match = detect_bom(raw)
    if match is None:
        if fallback is None:
            raise MissingBomError("no byte-order mark and no fallback encoding given")
        return DecodedPayload(raw.decode(fallback), fallback, b"")

    offset = len(match.bom)
    try:
        text = raw[offset:].decode(match.encoding)
    except UnicodeDecodeError as exc:
        raise UnicodeDecodeError(
            exc.encoding, raw, exc.start + offset, exc.end + offset, exc.reason
        ) from None
    return DecodedPayload(text, match.encoding, match.bom)
