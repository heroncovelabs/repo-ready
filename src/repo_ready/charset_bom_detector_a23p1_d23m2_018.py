"""Detect byte-order marks and decode payloads without guessing encodings."""

from __future__ import annotations

import codecs
from dataclasses import dataclass

# Order matters: UTF-32LE (FF FE 00 00) must be tested before UTF-16LE (FF FE).
_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)


class BomError(ValueError):
    """Raised for invalid input or undecodable payloads."""


@dataclass(frozen=True)
class BomResult:
    encoding: str
    bom_length: int


def _check_bytes(data: object) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes-like")
    return bytes(data)


def detect_bom(data: bytes) -> BomResult | None:
    """Return the BOM encoding and length, or None when no BOM is present."""
    raw = _check_bytes(data)
    for bom, name in _BOMS:
        if raw.startswith(bom):
            return BomResult(encoding=name, bom_length=len(bom))
    return None


def decode_with_bom(data: bytes, fallback: str | None = None) -> str:
    """Decode ``data`` using its BOM (which is stripped).

    Without a BOM, ``fallback`` must name an encoding; no guessing is done.
    """
    raw = _check_bytes(data)
    found = detect_bom(raw)
    if found is None:
        if fallback is None:
            raise BomError("no byte-order mark found and no fallback encoding given")
        if not isinstance(fallback, str) or not fallback:
            raise BomError("fallback must be a non-empty encoding name")
        try:
            codecs.lookup(fallback)
        except LookupError as exc:
            raise BomError(f"unknown fallback encoding: {fallback}") from exc
        encoding, payload = fallback, raw
    else:
        encoding, payload = found.encoding, raw[found.bom_length :]
    try:
        return payload.decode(encoding)
    except UnicodeDecodeError as exc:
        raise BomError(f"payload is not valid {encoding}: {exc}") from exc
