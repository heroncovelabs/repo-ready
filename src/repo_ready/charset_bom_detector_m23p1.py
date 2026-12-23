"""Detect byte-order marks (BOMs) and decode payloads that carry one.

``detect_bom(data)`` inspects the first bytes of a payload and reports which
Unicode encoding its BOM declares: UTF-8, UTF-16LE, UTF-16BE, UTF-32LE or
UTF-32BE.  It returns ``None`` when no BOM is present.

``decode_with_bom(data)`` decodes a payload using only the encoding its BOM
declares, strips the BOM and returns the text.  It never guesses: a payload
without a recognised BOM is rejected, and so is a payload whose bytes are not
valid in the declared encoding.

Recognition order
-----------------
The UTF-32LE BOM (``FF FE 00 00``) begins with the UTF-16LE BOM (``FF FE``),
so the four-byte marks are checked first.  A payload that starts with
``FF FE 00 00`` is therefore UTF-32LE, never UTF-16LE followed by a NUL.

Errors
------
``TypeError`` when ``data`` is not bytes-like.
``ValueError`` when no BOM is present, or when the bytes after the BOM are
not valid in the declared encoding (including a truncated code unit).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["BomInfo", "DecodedText", "detect_bom", "decode_with_bom"]


@dataclass(frozen=True)
class BomInfo:
    """A byte-order mark found at the start of a payload."""

    encoding: str
    bom: bytes

    @property
    def length(self) -> int:
        """Number of bytes the BOM occupies."""
        return len(self.bom)

    def to_dict(self) -> dict[str, Any]:
        return {"encoding": self.encoding, "bom": self.bom.hex()}


@dataclass(frozen=True)
class DecodedText:
    """Text decoded from a payload whose BOM declared its encoding."""

    encoding: str
    text: str
    bom_length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "encoding": self.encoding,
            "text": self.text,
            "bom_length": self.bom_length,
        }


# Ordered longest first: UTF-32LE must win over UTF-16LE (shared prefix).
_BOMS: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xef\xbb\xbf", "utf-8"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
)


def _as_bytes(data: object) -> bytes:
    """Return ``data`` as immutable bytes, rejecting non bytes-like values."""
    if isinstance(data, bool) or not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
    return bytes(data)


def detect_bom(data: bytes | bytearray | memoryview) -> BomInfo | None:
    """Return the BOM at the start of ``data``, or ``None`` if there is none.

    Raises:
        TypeError: ``data`` is not bytes-like.
    """
    payload = _as_bytes(data)
    for bom, encoding in _BOMS:
        if payload.startswith(bom):
            return BomInfo(encoding=encoding, bom=bom)
    return None


def decode_with_bom(data: bytes | bytearray | memoryview) -> DecodedText:
    """Decode ``data`` in the encoding its BOM declares, without the BOM.

    Raises:
        TypeError: ``data`` is not bytes-like.
        ValueError: ``data`` has no recognised BOM, or its bytes after the
            BOM are not valid in the declared encoding.
    """
    payload = _as_bytes(data)
    info = detect_bom(payload)
    if info is None:
        raise ValueError("payload has no recognised byte-order mark")
    body = payload[info.length :]
    try:
        text = body.decode(info.encoding)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"payload is not valid {info.encoding} after its BOM: {exc.reason}"
        ) from exc
    return DecodedText(encoding=info.encoding, text=text, bom_length=info.length)
