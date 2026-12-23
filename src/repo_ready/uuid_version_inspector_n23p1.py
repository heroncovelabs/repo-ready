"""Inspect canonical UUID strings: version, variant and RFC 9562 v7 timestamps.

``inspect_uuid`` accepts only the canonical 36-character textual form
``xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`` (hex digits in either case) and
returns a :class:`UuidInfo` with the lowercase canonical text, the variant
name, the version number and, for version 7, the embedded Unix timestamp in
milliseconds.  Braced, URN-prefixed, hyphen-less or otherwise non-canonical
input is rejected with :class:`ValueError`; non-string input raises
:class:`TypeError`.

The version field is only defined for the RFC 9562 variant, so ``version`` is
``None`` for every other variant (including the Nil and Max UUIDs).  Only the
standard library is used and output is fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "VARIANT_FUTURE",
    "VARIANT_MICROSOFT",
    "VARIANT_NCS",
    "VARIANT_RFC9562",
    "UuidInfo",
    "inspect_uuid",
    "uuid7_timestamp_ms",
]

VARIANT_NCS = "ncs"
VARIANT_RFC9562 = "rfc9562"
VARIANT_MICROSOFT = "microsoft"
VARIANT_FUTURE = "future"

_CANONICAL_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


@dataclass(frozen=True)
class UuidInfo:
    """Result of inspecting one canonical UUID string."""

    canonical: str
    variant: str
    version: int | None
    timestamp_ms: int | None


def _variant_of(value: int) -> str:
    """Classify the variant from the top bits of octet 8."""
    octet = (value >> 56) & 0xFF
    if octet & 0x80 == 0:
        return VARIANT_NCS
    if octet & 0x40 == 0:
        return VARIANT_RFC9562
    if octet & 0x20 == 0:
        return VARIANT_MICROSOFT
    return VARIANT_FUTURE


def inspect_uuid(text: str) -> UuidInfo:
    """Parse a canonical UUID string and report its variant, version and v7 time.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for strings that are not in canonical 8-4-4-4-12 hexadecimal form.
    """
    if not isinstance(text, str):
        raise TypeError(f"UUID must be a str, got {type(text).__name__}")
    if _CANONICAL_RE.fullmatch(text) is None:
        raise ValueError(f"not a canonical UUID string: {text!r}")
    value = int(text.replace("-", ""), 16)
    variant = _variant_of(value)
    version: int | None = None
    timestamp_ms: int | None = None
    if variant == VARIANT_RFC9562:
        version = (value >> 76) & 0xF
        if version == 7:
            timestamp_ms = value >> 80
    return UuidInfo(
        canonical=text.lower(),
        variant=variant,
        version=version,
        timestamp_ms=timestamp_ms,
    )


def uuid7_timestamp_ms(text: str) -> int:
    """Return the 48-bit Unix millisecond timestamp embedded in a v7 UUID.

    Raises :class:`ValueError` if ``text`` is not a canonical RFC 9562
    version 7 UUID (and :class:`TypeError` for non-string input).
    """
    info = inspect_uuid(text)
    if info.timestamp_ms is None:
        raise ValueError(
            f"not an RFC 9562 version 7 UUID (variant={info.variant}, "
            f"version={info.version}): {text!r}"
        )
    return info.timestamp_ms
