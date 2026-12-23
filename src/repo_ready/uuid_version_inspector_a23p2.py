"""Inspect canonical UUID strings: version, variant and RFC-9562 v7 timestamp.

Pure standard library. Only the canonical 8-4-4-4-12 hexadecimal form is
accepted (case-insensitive); anything else raises ``ValueError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = ["UuidInfo", "inspect_uuid", "uuid_version", "uuid_variant", "uuid_v7_timestamp_ms"]

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


@dataclass(frozen=True)
class UuidInfo:
    uuid: str
    version: int
    variant: str
    timestamp_ms: int | None
    timestamp_iso: str | None


def _parse(value: object) -> int:
    if not isinstance(value, str):
        raise TypeError("uuid must be a str")
    if _UUID_RE.fullmatch(value) is None:
        raise ValueError(f"not a canonical UUID string: {value!r}")
    return int(value.replace("-", ""), 16)


def uuid_version(value: str) -> int:
    """Return the 4-bit version field (0-15)."""
    return (_parse(value) >> 76) & 0xF


def uuid_variant(value: str) -> str:
    """Return 'ncs', 'rfc4122' (RFC 9562), 'microsoft' or 'future'."""
    n = _parse(value)
    top = (n >> 61) & 0x7
    if top < 4:
        return "ncs"
    if top < 6:
        return "rfc4122"
    if top == 6:
        return "microsoft"
    return "future"


def uuid_v7_timestamp_ms(value: str) -> int:
    """Return the 48-bit Unix ms timestamp of an RFC variant version-7 UUID."""
    n = _parse(value)
    if (n >> 76) & 0xF != 7:
        raise ValueError("not a version 7 UUID")
    if (n >> 62) & 0x3 != 0b10:
        raise ValueError("not an RFC 9562 variant UUID")
    return n >> 80


def inspect_uuid(value: str) -> UuidInfo:
    """Return version, variant and (for RFC v7) the embedded timestamp."""
    version = uuid_version(value)
    variant = uuid_variant(value)
    ms: int | None = None
    iso: str | None = None
    if version == 7 and variant == "rfc4122":
        ms = uuid_v7_timestamp_ms(value)
        dt = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
            milliseconds=ms
        )
        iso = dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return UuidInfo(value.lower(), version, variant, ms, iso)
