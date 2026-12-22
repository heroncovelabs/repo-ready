"""Detect byte-order marks (BOMs) and decode payloads strictly.

Only explicit byte-order marks are recognised.  There is no statistical or
heuristic guessing: a payload without a recognised BOM is never assumed to be
UTF-16 or UTF-32, and is decoded as strict UTF-8 by default.

Recognised marks (checked longest-first so that prefixes do not collide):

* ``UTF-32LE``: ``FF FE 00 00``
* ``UTF-32BE``: ``00 00 FE FF``
* ``UTF-8``: ``EF BB BF``
* ``UTF-16LE``: ``FF FE``
* ``UTF-16BE``: ``FE FF``

Note that ``FF FE 00 00`` is also a valid UTF-16LE BOM followed by U+0000.
By the same convention as the Unicode specification, it is reported as
``UTF-32LE``.

Decoding is always strict: malformed input raises :class:`BomDecodeError`
rather than being replaced or ignored.  Only the Python standard library is
used and all results are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BomDecodeError",
    "DecodedPayload",
    "DEFAULT_ENCODING",
    "detect_bom",
    "decode_payload",
]

DEFAULT_ENCODING = "utf-8"

# Ordered longest-first: UTF-32LE (FF FE 00 00) must be tested before UTF-16LE (FF FE).
_BOM_TABLE: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xef\xbb\xbf", "utf-8"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
)


class BomDecodeError(ValueError):
    """Raised when a payload cannot be decoded strictly in its detected encoding."""


@dataclass(frozen=True)
class DecodedPayload:
    """Result of :func:`decode_payload`.

    * ``text``: decoded text with any leading BOM removed.
    * ``encoding``: codec name used, e.g. ``"utf-16-le"``.
    * ``bom_length``: number of bytes of BOM that were stripped (0 if none).
    """

    text: str
    encoding: str
    bom_length: int


def _as_bytes(data: object) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    raise TypeError(f"payload must be bytes or bytearray, not {type(data).__name__}")


def detect_bom(data: bytes | bytearray) -> tuple[str, int] | None:
    """Return ``(codec_name, bom_length)`` for a leading BOM, or ``None``.

    ``codec_name`` is a Python codec suitable for :meth:`bytes.decode` on the
    payload with the BOM removed (e.g. ``"utf-16-le"``).  Returns ``None`` when
    no recognised BOM is present, including for empty input.
    """
    raw = _as_bytes(data)
    for mark, encoding in _BOM_TABLE:
        if raw.startswith(mark):
            return encoding, len(mark)
    return None


def decode_payload(data: bytes | bytearray) -> DecodedPayload:
    """Decode ``data`` using the encoding named by its BOM.

    When no BOM is present the payload is decoded strictly as
    :data:`DEFAULT_ENCODING` (UTF-8) and ``bom_length`` is 0.

    Raises:
        TypeError: if ``data`` is not bytes-like.
        BomDecodeError: if the payload is not valid in the chosen encoding
            (for example an odd byte count for UTF-16, an unpaired surrogate,
            or invalid UTF-8).
    """
    raw = _as_bytes(data)
    detected = detect_bom(raw)
    if detected is None:
        encoding, bom_length = DEFAULT_ENCODING, 0
    else:
        encoding, bom_length = detected

    try:
        text = raw[bom_length:].decode(encoding, errors="strict")
    except UnicodeDecodeError as exc:
        raise BomDecodeError(
            f"payload is not valid {encoding}: {exc.reason} at byte offset "
            f"{exc.start + bom_length}"
        ) from exc
    return DecodedPayload(text=text, encoding=encoding, bom_length=bom_length)
