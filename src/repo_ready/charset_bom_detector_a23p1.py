"""Byte-order-mark (BOM) detection for UTF-8, UTF-16 and UTF-32 payloads.

Only an explicit BOM at the start of a payload selects an encoding; nothing is
guessed from byte patterns in the body.  Payloads without a BOM are reported as
such so callers can choose their own fallback.

Ambiguity note: ``FF FE 00 00`` is both the UTF-32LE BOM and a UTF-16LE BOM
followed by a NUL code unit.  Following the Unicode recommendation, the UTF-32
interpretation wins, so a UTF-16LE payload that begins with U+0000 is reported
as UTF-32LE.  The same applies to ``00 00 FE FF`` (UTF-32BE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "BomDecodeError",
    "BomMatch",
    "DecodedPayload",
    "decode_bom_payload",
    "detect_bom",
]

# Ordered so that longer signatures are tested before their prefixes.
_BOM_TABLE: Final[tuple[tuple[bytes, str], ...]] = (
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\xef\xbb\xbf", "utf-8"),
    (b"\xfe\xff", "utf-16-be"),
    (b"\xff\xfe", "utf-16-le"),
)


class BomDecodeError(ValueError):
    """Raised when a payload cannot be decoded using its detected BOM."""


@dataclass(frozen=True)
class BomMatch:
    """A detected byte-order mark.

    ``encoding`` is the Python codec name and ``length`` is the number of
    leading bytes the BOM occupies.
    """

    encoding: str
    length: int


@dataclass(frozen=True)
class DecodedPayload:
    """Text decoded from a payload whose BOM was detected."""

    encoding: str
    text: str


def _as_bytes(data: object) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"expected bytes-like payload, got {type(data).__name__}")


def detect_bom(data: bytes | bytearray | memoryview) -> BomMatch | None:
    """Return the BOM at the start of ``data``, or ``None`` if there is none.

    Raises ``TypeError`` when ``data`` is not bytes-like.
    """
    payload = _as_bytes(data)
    for signature, encoding in _BOM_TABLE:
        if payload.startswith(signature):
            return BomMatch(encoding=encoding, length=len(signature))
    return None


def decode_bom_payload(data: bytes | bytearray | memoryview) -> DecodedPayload | None:
    """Decode ``data`` using the encoding its BOM declares.

    The BOM itself is stripped from the returned text.  Returns ``None`` when
    the payload has no BOM, so no encoding is guessed.

    Raises ``TypeError`` for non-bytes input and ``BomDecodeError`` (a
    ``ValueError``) when the body is not valid in the declared encoding.
    """
    payload = _as_bytes(data)
    match = detect_bom(payload)
    if match is None:
        return None
    body = payload[match.length :]
    try:
        text = body.decode(match.encoding, errors="strict")
    except UnicodeDecodeError as exc:
        raise BomDecodeError(
            f"payload is not valid {match.encoding} after its byte-order mark"
        ) from exc
    return DecodedPayload(encoding=match.encoding, text=text)
