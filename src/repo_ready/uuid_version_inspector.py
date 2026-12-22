"""Inspect canonical UUID strings: version, variant and v7 timestamps.

Pure standard library.  :func:`inspect_uuid` accepts only the canonical
36-character ``8-4-4-4-12`` hexadecimal form (either case), for example::

    "01890a5d-ac96-774b-bcce-b302099a8057"

and returns a :class:`UuidInfo` with:

- ``variant``: one of :data:`VARIANTS` (``ncs``, ``rfc9562``, ``microsoft``
  or ``future``), taken from the top bits of octet 8;
- ``version``: the 4-bit version field (1-15), reported only for the
  ``rfc9562`` variant since other variants do not define it;
- ``timestamp_ms``: for RFC 9562 version 7 UUIDs, the 48-bit big-endian count
  of milliseconds since the Unix epoch held in the first six octets.

Braces, ``urn:uuid:`` prefixes, missing hyphens and surrounding whitespace are
rejected with :class:`InvalidUuidError` so that callers see exactly what was
wrong.  :func:`uuid7_timestamp_ms` and :func:`uuid7_datetime` extract the v7
timestamp directly and raise if the UUID is not an RFC 9562 version 7 UUID.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "VARIANTS",
    "InvalidUuidError",
    "UuidInfo",
    "inspect_uuid",
    "uuid7_datetime",
    "uuid7_timestamp_ms",
]

#: Variant names in order of the octet-8 bit patterns 0xx, 10x, 110, 111.
VARIANTS: tuple[str, ...] = ("ncs", "rfc9562", "microsoft", "future")

_CANONICAL = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class InvalidUuidError(ValueError):
    """Raised when a value is not a canonical UUID string or not a v7 UUID."""


@dataclass(frozen=True)
class UuidInfo:
    """Decoded fields of one canonical UUID string."""

    uuid: str
    variant: str
    version: int | None
    timestamp_ms: int | None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as a plain dictionary (stable key order)."""
        return asdict(self)


def _variant(value: int) -> str:
    """Name the variant encoded in the top bits of octet 8 of ``value``."""
    octet8 = (value >> 56) & 0xFF
    if octet8 < 0x80:
        return "ncs"
    if octet8 < 0xC0:
        return "rfc9562"
    if octet8 < 0xE0:
        return "microsoft"
    return "future"


def inspect_uuid(text: str) -> UuidInfo:
    """Parse a canonical UUID string and report its variant, version and v7 time.

    The returned ``uuid`` is the lower-cased input.  Raises :class:`TypeError`
    for non-string input and :class:`InvalidUuidError` for any string that is
    not in canonical ``8-4-4-4-12`` hexadecimal form.
    """
    if not isinstance(text, str):
        raise TypeError(f"UUID must be a str, not {type(text).__name__}")
    if _CANONICAL.fullmatch(text) is None:
        raise InvalidUuidError(f"not a canonical 8-4-4-4-12 hex UUID: {text!r}")
    canonical = text.lower()
    value = int(canonical.replace("-", ""), 16)
    variant = _variant(value)
    version = (value >> 76) & 0xF if variant == "rfc9562" else None
    timestamp_ms = value >> 80 if version == 7 else None
    return UuidInfo(uuid=canonical, variant=variant, version=version, timestamp_ms=timestamp_ms)


def uuid7_timestamp_ms(text: str) -> int:
    """Return the Unix millisecond timestamp embedded in an RFC 9562 v7 UUID.

    Raises :class:`InvalidUuidError` if ``text`` is not canonical or is not a
    version 7 UUID of the RFC 9562 variant.
    """
    info = inspect_uuid(text)
    if info.timestamp_ms is None:
        raise InvalidUuidError(
            f"not an RFC 9562 version 7 UUID (variant={info.variant}, version={info.version}): {text!r}"
        )
    return info.timestamp_ms


def uuid7_datetime(text: str) -> datetime:
    """Return the embedded v7 timestamp as a timezone-aware UTC datetime.

    Computed by integer arithmetic from the epoch, so it is exact to the
    millisecond and covers the full 48-bit range representable by datetime.
    """
    timestamp_ms = uuid7_timestamp_ms(text)
    try:
        return _UNIX_EPOCH + timedelta(milliseconds=timestamp_ms)
    except OverflowError as exc:
        raise InvalidUuidError(f"v7 timestamp {timestamp_ms} ms is beyond datetime range: {text!r}") from exc
