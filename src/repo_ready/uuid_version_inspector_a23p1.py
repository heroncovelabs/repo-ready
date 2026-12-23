"""Inspect canonical UUID strings: version, variant and RFC 9562 v7 timestamps.

Pure standard library.  :func:`inspect_uuid` accepts only the canonical
8-4-4-4-12 hexadecimal form (either letter case).  Braces, ``urn:uuid:``
prefixes, missing hyphens, surrounding whitespace and any other deviation are
rejected with :class:`InvalidUUIDError`; a non-string argument raises
:class:`TypeError`.

The returned dict is JSON-serializable with keys:

- ``uuid``: the canonical lowercase form;
- ``version``: the high nibble of the ``time_hi_and_version`` octet (0-15);
- ``variant``: ``"ncs"`` (top bit 0), ``"rfc9562"`` (``10``), ``"microsoft"``
  (``110``) or ``"reserved"`` (``111``), read from the top bits of octet 8;
- ``timestamp_ms``: for an RFC 9562 variant UUID of version 7, the 48-bit
  big-endian Unix millisecond timestamp embedded in the first six octets;
  ``None`` otherwise.
"""

from __future__ import annotations

import re

__all__ = ["InvalidUUIDError", "inspect_uuid"]

VARIANT_NCS = "ncs"
VARIANT_RFC9562 = "rfc9562"
VARIANT_MICROSOFT = "microsoft"
VARIANT_RESERVED = "reserved"

_CANONICAL_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


class InvalidUUIDError(ValueError):
    """Raised when a value is not a canonical UUID string."""


def _variant(octet: int) -> str:
    if octet & 0x80 == 0x00:
        return VARIANT_NCS
    if octet & 0xC0 == 0x80:
        return VARIANT_RFC9562
    if octet & 0xE0 == 0xC0:
        return VARIANT_MICROSOFT
    return VARIANT_RESERVED


def inspect_uuid(value: str) -> dict[str, object]:
    """Return the version, variant and (for v7) embedded millisecond timestamp of ``value``.

    Raises :class:`TypeError` if ``value`` is not a ``str`` and
    :class:`InvalidUUIDError` if it is empty or not in canonical form.
    """
    if not isinstance(value, str):
        raise TypeError(f"UUID must be a str, not {type(value).__name__}")
    if not value:
        raise InvalidUUIDError("UUID must not be empty")
    if not _CANONICAL_RE.fullmatch(value):
        raise InvalidUUIDError(f"not a canonical UUID string: {value!r}")

    raw = bytes.fromhex(value.replace("-", ""))
    version = raw[6] >> 4
    variant = _variant(raw[8])
    timestamp_ms: int | None = None
    if version == 7 and variant == VARIANT_RFC9562:
        timestamp_ms = int.from_bytes(raw[:6], "big")
    return {
        "uuid": value.lower(),
        "version": version,
        "variant": variant,
        "timestamp_ms": timestamp_ms,
    }
