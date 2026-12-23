"""Inspect canonical UUID strings: version, variant, and RFC 9562 v7 timestamps.

Only the canonical ``8-4-4-4-12`` hexadecimal form is accepted (either case).
Braced, URN-prefixed, hyphen-less, or whitespace-padded inputs are rejected so
callers get a single, unambiguous representation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "UUIDInfo",
    "UUIDInspectionError",
    "VARIANT_FUTURE",
    "VARIANT_MICROSOFT",
    "VARIANT_NCS",
    "VARIANT_RFC9562",
    "inspect_uuid",
    "v7_timestamp_ms",
]

VARIANT_NCS = "ncs"
VARIANT_RFC9562 = "rfc9562"
VARIANT_MICROSOFT = "microsoft"
VARIANT_FUTURE = "future"

_CANONICAL_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


class UUIDInspectionError(ValueError):
    """Raised when a string is not a canonical UUID or lacks a requested field."""


@dataclass(frozen=True)
class UUIDInfo:
    """Decoded fields of a canonical UUID string.

    ``version`` is only reported for the RFC 9562 variant, where the version
    nibble is defined; it is ``None`` otherwise. ``timestamp_ms`` holds the
    Unix epoch milliseconds for version 7 UUIDs and is ``None`` otherwise.
    """

    canonical: str
    value: int
    variant: str
    version: Optional[int]
    timestamp_ms: Optional[int]
    is_nil: bool
    is_max: bool


def _parse_canonical(text: object) -> tuple[str, int]:
    if not isinstance(text, str):
        raise TypeError(f"UUID must be a str, got {type(text).__name__}")
    if not _CANONICAL_RE.fullmatch(text):
        raise UUIDInspectionError(f"not a canonical UUID string: {text!r}")
    canonical = text.lower()
    return canonical, int(canonical.replace("-", ""), 16)


def _variant(value: int) -> str:
    # The variant lives in the top bits of octet 8 (bits 56..63 from the right).
    octet = (value >> 56) & 0xFF
    if octet & 0x80 == 0:
        return VARIANT_NCS
    if octet & 0x40 == 0:
        return VARIANT_RFC9562
    if octet & 0x20 == 0:
        return VARIANT_MICROSOFT
    return VARIANT_FUTURE


def inspect_uuid(text: str) -> UUIDInfo:
    """Parse ``text`` and report its version, variant, and v7 timestamp.

    Raises ``TypeError`` for non-string input and ``UUIDInspectionError`` for
    strings that are not in canonical form.
    """
    canonical, value = _parse_canonical(text)
    variant = _variant(value)
    version: Optional[int] = None
    timestamp_ms: Optional[int] = None
    if variant == VARIANT_RFC9562:
        version = (value >> 76) & 0xF
        if version == 7:
            timestamp_ms = value >> 80
    return UUIDInfo(
        canonical=canonical,
        value=value,
        variant=variant,
        version=version,
        timestamp_ms=timestamp_ms,
        is_nil=value == 0,
        is_max=value == (1 << 128) - 1,
    )


def v7_timestamp_ms(text: str) -> int:
    """Return the Unix epoch milliseconds embedded in a version 7 UUID.

    Raises ``UUIDInspectionError`` if ``text`` is not a canonical RFC 9562
    version 7 UUID.
    """
    info = inspect_uuid(text)
    if info.timestamp_ms is None:
        raise UUIDInspectionError(
            f"not a version 7 UUID (variant={info.variant}, version={info.version}): {text!r}"
        )
    return info.timestamp_ms
