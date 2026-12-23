"""Inspect canonical UUID strings: version, variant, and RFC 9562 v7 timestamp."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = ["UuidInfo", "inspect_uuid", "v7_timestamp_ms", "v7_datetime"]

_CANON_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


@dataclass(frozen=True)
class UuidInfo:
    canonical: str
    version: int | None  # None if variant is not RFC (and for nil/max)
    variant: str
    timestamp_ms: int | None


def _parse(value: object) -> int:
    if not isinstance(value, str):
        raise TypeError("UUID must be a string")
    if _CANON_RE.fullmatch(value) is None:
        raise ValueError(f"invalid canonical UUID: {value!r}")
    return int(value.replace("-", ""), 16)


def _variant(n: int) -> str:
    if n == 0:
        return "nil"
    if n == (1 << 128) - 1:
        return "max"
    top = (n >> 62) & 0x3
    if top >> 1 == 0:
        return "ncs"
    if top == 0b10:
        return "rfc"
    if (n >> 61) & 0x7 == 0b110:
        return "microsoft"
    return "future"


def inspect_uuid(value: str) -> UuidInfo:
    """Parse a canonical UUID; raise TypeError/ValueError on invalid input."""
    n = _parse(value)
    variant = _variant(n)
    version: int | None = None
    ts: int | None = None
    if variant == "rfc":
        version = (n >> 76) & 0xF
        if version == 7:
            ts = n >> 80
    return UuidInfo(value.lower(), version, variant, ts)


def v7_timestamp_ms(value: str) -> int:
    """Return the unix millisecond timestamp of an RFC variant UUIDv7."""
    info = inspect_uuid(value)
    if info.timestamp_ms is None:
        raise ValueError(f"not a version 7 RFC UUID: {value!r}")
    return info.timestamp_ms


def v7_datetime(value: str) -> datetime:
    """Return the UTC datetime of a UUIDv7."""
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
        milliseconds=v7_timestamp_ms(value)
    )
