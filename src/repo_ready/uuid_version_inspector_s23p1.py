"""Inspect canonical UUID strings: version, variant and RFC 9562 v7 timestamps.

Pure standard library. ``parse_uuid`` accepts only the canonical 8-4-4-4-12
hyphenated hexadecimal form (either letter case; no braces, ``urn:uuid:``
prefix, or missing hyphens) and returns a ``UUIDInfo``. Any other input raises
``UUIDParseError`` (a ``ValueError`` subclass), including non-string values.

- ``version``: the 4-bit version field (0-15).
- ``variant``: one of ``"NCS"``, ``"RFC 9562"``, ``"Microsoft"`` or
  ``"Future"``, decoded from the leading bits of the clock-sequence byte.
- ``timestamp_ms``: for RFC 9562 version 7 UUIDs only, the 48-bit big-endian
  Unix epoch millisecond timestamp; ``None`` for every other UUID.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["UUIDInfo", "UUIDParseError", "parse_uuid"]

_CANONICAL_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


class UUIDParseError(ValueError):
    """Raised when the input is not a canonical UUID string."""


@dataclass(frozen=True)
class UUIDInfo:
    """Decoded properties of a canonical UUID.

    ``value`` is the normalised lowercase canonical string.
    """

    value: str
    version: int
    variant: str
    timestamp_ms: int | None


def _variant_name(variant_byte: int) -> str:
    """Decode the RFC 9562 variant from the clock-sequence byte."""
    if variant_byte & 0x80 == 0x00:
        return "NCS"
    if variant_byte & 0xC0 == 0x80:
        return "RFC 9562"
    if variant_byte & 0xE0 == 0xC0:
        return "Microsoft"
    return "Future"


def parse_uuid(text: object) -> UUIDInfo:
    """Parse a canonical UUID string and report its version, variant and v7 time.

    Raises ``UUIDParseError`` if ``text`` is not a string in canonical
    8-4-4-4-12 hexadecimal form.
    """
    if not isinstance(text, str):
        raise UUIDParseError(
            "UUID must be a str, got {}".format(type(text).__name__)
        )
    if _CANONICAL_RE.fullmatch(text) is None:
        raise UUIDParseError("not a canonical UUID string: {!r}".format(text))

    value = text.lower()
    digits = value.replace("-", "")
    version = int(digits[12], 16)
    variant = _variant_name(int(digits[16:18], 16))

    timestamp_ms: int | None = None
    if version == 7 and variant == "RFC 9562":
        timestamp_ms = int(digits[0:12], 16)

    return UUIDInfo(
        value=value,
        version=version,
        variant=variant,
        timestamp_ms=timestamp_ms,
    )
