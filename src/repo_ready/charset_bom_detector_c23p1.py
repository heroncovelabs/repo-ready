"""Detect Unicode byte-order marks and decode payloads strictly.

Only a BOM selects the encoding; content is never sniffed. UTF-32 marks are
tested before UTF-16 because the UTF-32LE mark (``FF FE 00 00``) begins with
the UTF-16LE mark (``FF FE``); input starting with that sequence is treated as
UTF-32LE. Decoding is strict and raises :class:`BomDecodeError` on bad data.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["BomDecodeError", "BomResult", "detect_bom", "decode_with_bom"]


class BomDecodeError(ValueError):
    """Raised for invalid input, a missing BOM, or undecodable payloads."""


@dataclass(frozen=True)
class BomResult:
    encoding: str
    bom_length: int


# Order matters: longer / UTF-32 marks first.
_BOMS: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xef\xbb\xbf", "utf-8"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
)

_CODECS = {
    "utf-8": "utf-8",
    "utf-16-le": "utf-16-le",
    "utf-16-be": "utf-16-be",
    "utf-32-le": "utf-32-le",
    "utf-32-be": "utf-32-be",
}


def _check_bytes(data: object) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise BomDecodeError("data must be bytes-like, got " + type(data).__name__)
    return bytes(data)


def detect_bom(data: bytes) -> BomResult | None:
    """Return the BOM encoding and mark length, or None when no BOM is present."""
    raw = _check_bytes(data)
    for mark, name in _BOMS:
        if raw.startswith(mark):
            return BomResult(encoding=name, bom_length=len(mark))
    return None


def decode_with_bom(data: bytes, default_encoding: str | None = None) -> str:
    """Decode ``data`` using its BOM (which is stripped) strictly.

    Without a BOM, ``default_encoding`` (one of the supported names) must be
    supplied by the caller; otherwise :class:`BomDecodeError` is raised.
    """
    raw = _check_bytes(data)
    found = detect_bom(raw)
    if found is None:
        if default_encoding is None:
            raise BomDecodeError("no byte-order mark found and no default encoding given")
        if default_encoding not in _CODECS:
            raise BomDecodeError("unsupported default encoding: " + repr(default_encoding))
        name, payload = default_encoding, raw
    else:
        name, payload = found.encoding, raw[found.bom_length :]
    try:
        return payload.decode(_CODECS[name], errors="strict")
    except UnicodeDecodeError as exc:
        raise BomDecodeError("invalid " + name + " payload: " + str(exc)) from exc
