"""Detect Unicode byte-order marks and decode payloads without guessing.

Only an explicit byte-order mark (BOM) selects an encoding. Payloads without a
recognised BOM are never guessed at: :func:`decode_payload` raises
:class:`UnknownEncodingError` for them.

Recognised BOMs (checked longest-first so that the UTF-32LE mark
``FF FE 00 00`` is not mistaken for the UTF-16LE mark ``FF FE``):

* ``utf-8``      : ``EF BB BF``
* ``utf-32-le``  : ``FF FE 00 00``
* ``utf-32-be``  : ``00 00 FE FF``
* ``utf-16-le``  : ``FF FE``
* ``utf-16-be``  : ``FE FF``

Decoding is strict: malformed payloads raise :class:`DecodeError` instead of
being replaced or silently repaired. The BOM is stripped from the decoded text.
Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BOM_TABLE",
    "BomError",
    "DecodeError",
    "DecodedPayload",
    "UnknownEncodingError",
    "decode_payload",
    "detect_bom",
]


class BomError(ValueError):
    """Base class for BOM detection and decoding errors."""


class UnknownEncodingError(BomError):
    """Raised when a payload has no recognised byte-order mark."""


class DecodeError(BomError):
    """Raised when a payload is malformed for the encoding its BOM declares."""


# Ordered longest-first: UTF-32LE (FF FE 00 00) must be tested before UTF-16LE (FF FE).
BOM_TABLE: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xef\xbb\xbf", "utf-8"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
)


@dataclass(frozen=True)
class DecodedPayload:
    """Result of :func:`decode_payload`.

    * ``encoding``: codec name declared by the BOM (e.g. ``"utf-16-le"``).
    * ``text``: decoded text with the BOM removed.
    * ``bom_length``: number of bytes the BOM occupied (2, 3 or 4).
    """

    encoding: str
    text: str
    bom_length: int


def _as_bytes(data: object) -> bytes:
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"payload must be bytes-like, got {type(data).__name__}")


def detect_bom(data: bytes | bytearray | memoryview) -> tuple[str, int] | None:
    """Return ``(encoding, bom_length)`` for the BOM at the start of ``data``.

    Returns ``None`` when no recognised BOM is present, including for empty
    input. Raises :class:`TypeError` for non-bytes-like input.
    """
    raw = _as_bytes(data)
    for mark, encoding in BOM_TABLE:
        if raw.startswith(mark):
            return encoding, len(mark)
    return None


def decode_payload(data: bytes | bytearray | memoryview) -> DecodedPayload:
    """Decode ``data`` using the encoding declared by its byte-order mark.

    Raises :class:`UnknownEncodingError` when no BOM is present (nothing is
    guessed) and :class:`DecodeError` when the body is not valid for the
    declared encoding. Raises :class:`TypeError` for non-bytes-like input.
    """
    raw = _as_bytes(data)
    found = detect_bom(raw)
    if found is None:
        raise UnknownEncodingError("no recognised byte-order mark; refusing to guess encoding")
    encoding, bom_length = found
    body = raw[bom_length:]
    try:
        text = body.decode(encoding, errors="strict")
    except UnicodeDecodeError as exc:
        raise DecodeError(f"payload is not valid {encoding}: {exc.reason} at byte {exc.start}") from exc
    return DecodedPayload(encoding=encoding, text=text, bom_length=bom_length)
