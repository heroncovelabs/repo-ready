"""Inspect canonical UUID strings: variant, version and UUIDv7 timestamp.

Pure standard library. The only accepted input form is the RFC 9562 text
representation, ``xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx``, with hex digits in
either case. Braces, ``urn:uuid:`` prefixes, missing hyphens and surrounding
whitespace are rejected.

``inspect_uuid`` reports:

- ``uuid``: the input, normalised to lowercase.
- ``variant``: ``"ncs"`` (0xx), ``"rfc9562"`` (10x), ``"microsoft"`` (110)
  or ``"future"`` (111).
- ``version``: the version nibble (0-15) for the ``"rfc9562"`` variant, else
  ``None``, since RFC 9562 defines the version field only for that variant.
  This includes the Nil and Max UUIDs.
- ``timestamp_ms``: for version 7, the 48-bit Unix timestamp in milliseconds,
  else ``None``. It is an integer because its range exceeds ``datetime``'s.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["UuidInfo", "inspect_uuid"]

_CANONICAL_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


@dataclass(frozen=True)
class UuidInfo:
    """Decoded fields of one UUID."""

    uuid: str
    variant: str
    version: int | None
    timestamp_ms: int | None

    def to_dict(self) -> dict[str, str | int | None]:
        """Return the fields as a JSON-serialisable dictionary."""
        return asdict(self)


def _variant(nibble: int) -> str:
    """Classify the variant from the first hex digit of the fourth group."""
    if nibble < 0x8:
        return "ncs"
    if nibble < 0xC:
        return "rfc9562"
    if nibble < 0xE:
        return "microsoft"
    return "future"


def inspect_uuid(value: str) -> UuidInfo:
    """Parse a canonical UUID string.

    Raises ``TypeError`` if ``value`` is not a string and ``ValueError`` if it
    is not in canonical 8-4-4-4-12 form.
    """
    if not isinstance(value, str):
        raise TypeError(f"UUID must be a str, not {type(value).__name__}")
    if _CANONICAL_RE.fullmatch(value) is None:
        raise ValueError(f"not a canonical UUID string: {value!r}")

    text = value.lower()
    digits = text.replace("-", "")
    variant = _variant(int(digits[16], 16))
    version = int(digits[12], 16) if variant == "rfc9562" else None
    timestamp_ms = int(digits[:12], 16) if version == 7 else None
    return UuidInfo(text, variant, version, timestamp_ms)
