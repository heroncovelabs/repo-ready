"""Strict BitTorrent bencode encoder and decoder.

Bencode has four value types:

* integers: ``i<decimal>e`` such as ``i42e`` or ``i-7e``
* byte strings: ``<length>:<bytes>`` such as ``4:spam``
* lists: ``l<values>e``
* dictionaries: ``d<key><value>...e`` with byte-string keys

``encode`` always produces the single canonical encoding of a value:
dictionary keys are emitted in ascending raw-byte order, so identical input
always yields byte-identical output.  ``decode`` accepts *only* canonical
input and raises :class:`BencodeError` for anything else, including leading
zeros (``i03e``, ``03:abc``), negative zero (``i-0e``), unsorted or duplicate
dictionary keys, truncated data and trailing bytes.  Because of this,
``encode(decode(data)) == data`` holds for every accepted ``data``.

Nesting is bounded by ``max_depth`` so hostile or cyclic structures fail with
:class:`BencodeError` instead of ``RecursionError``.  Only the standard
library is used.
"""

from __future__ import annotations

from typing import Union

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "BencodeError",
    "BencodeValue",
    "decode",
    "encode",
]

BencodeValue = Union[int, bytes, list["BencodeValue"], dict[bytes, "BencodeValue"]]

DEFAULT_MAX_DEPTH = 256

_DIGITS = b"0123456789"


class BencodeError(ValueError):
    """Raised when a value cannot be encoded or input is not canonical bencode."""


def encode(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical bencoding of ``value``.

    Supported inputs are ``int`` (but not ``bool``), ``bytes`` / ``bytearray``,
    ``list`` / ``tuple`` and ``dict`` with ``bytes`` keys.
    Text strings are rejected: callers must choose an encoding explicitly.
    """
    _check_max_depth(max_depth)
    out = bytearray()
    _encode_into(value, out, max_depth)
    return bytes(out)


def _encode_into(value: object, out: bytearray, depth_left: int) -> None:
    if isinstance(value, bool):
        raise BencodeError("cannot encode bool; use int explicitly")
    if isinstance(value, int):
        out += b"i%de" % value
    elif isinstance(value, (bytes, bytearray)):
        out += b"%d:" % len(value)
        out += value
    elif isinstance(value, (list, tuple)):
        if depth_left <= 0:
            raise BencodeError("maximum nesting depth exceeded")
        out += b"l"
        for item in value:
            _encode_into(item, out, depth_left - 1)
        out += b"e"
    elif isinstance(value, dict):
        if depth_left <= 0:
            raise BencodeError("maximum nesting depth exceeded")
        for key in value:
            if not isinstance(key, bytes):
                raise BencodeError(
                    f"dictionary keys must be bytes, got {type(key).__name__}"
                )
        out += b"d"
        for key, item in sorted(value.items(), key=lambda pair: pair[0]):
            _encode_into(key, out, depth_left - 1)
            _encode_into(item, out, depth_left - 1)
        out += b"e"
    else:
        raise BencodeError(f"cannot encode value of type {type(value).__name__}")


def decode(data: bytes, *, max_depth: int = DEFAULT_MAX_DEPTH) -> BencodeValue:
    """Decode a single canonical bencoded value that spans all of ``data``.

    Raises :class:`BencodeError` for malformed, non-canonical, truncated or
    trailing input, and :class:`TypeError` if ``data`` is not bytes-like.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
    _check_max_depth(max_depth)
    buf = bytes(data)
    value, end = _decode_at(buf, 0, max_depth)
    if end != len(buf):
        raise BencodeError(f"trailing data at offset {end}")
    return value


def _decode_at(buf: bytes, pos: int, depth_left: int) -> tuple[BencodeValue, int]:
    if pos >= len(buf):
        raise BencodeError(f"unexpected end of data at offset {pos}")
    lead = buf[pos : pos + 1]
    if lead == b"i":
        return _decode_int(buf, pos)
    if lead in _DIGITS:
        return _decode_bytes(buf, pos)
    if lead == b"l":
        if depth_left <= 0:
            raise BencodeError("maximum nesting depth exceeded")
        return _decode_list(buf, pos, depth_left - 1)
    if lead == b"d":
        if depth_left <= 0:
            raise BencodeError("maximum nesting depth exceeded")
        return _decode_dict(buf, pos, depth_left - 1)
    raise BencodeError(f"invalid token {lead!r} at offset {pos}")


def _parse_decimal(raw: bytes, offset: int, *, allow_negative: bool) -> int:
    """Parse a canonical decimal: no sign except a leading ``-``, no leading zeros."""
    digits = raw[1:] if allow_negative and raw[:1] == b"-" else raw
    if not digits or any(byte not in _DIGITS for byte in digits):
        raise BencodeError(f"invalid number {raw!r} at offset {offset}")
    if len(digits) > 1 and digits[:1] == b"0":
        raise BencodeError(f"leading zero in number {raw!r} at offset {offset}")
    if digits != raw and digits == b"0":
        raise BencodeError(f"negative zero at offset {offset}")
    return int(raw)


def _decode_int(buf: bytes, pos: int) -> tuple[int, int]:
    end = buf.find(b"e", pos + 1)
    if end == -1:
        raise BencodeError(f"unterminated integer at offset {pos}")
    return _parse_decimal(buf[pos + 1 : end], pos, allow_negative=True), end + 1


def _decode_bytes(buf: bytes, pos: int) -> tuple[bytes, int]:
    colon = buf.find(b":", pos)
    if colon == -1:
        raise BencodeError(f"missing ':' in byte string at offset {pos}")
    length = _parse_decimal(buf[pos:colon], pos, allow_negative=False)
    start = colon + 1
    end = start + length
    if end > len(buf):
        raise BencodeError(f"byte string at offset {pos} is truncated")
    return buf[start:end], end


def _decode_list(buf: bytes, pos: int, depth_left: int) -> tuple[list[BencodeValue], int]:
    items: list[BencodeValue] = []
    pos += 1
    while True:
        if pos >= len(buf):
            raise BencodeError("unterminated list")
        if buf[pos : pos + 1] == b"e":
            return items, pos + 1
        item, pos = _decode_at(buf, pos, depth_left)
        items.append(item)


def _decode_dict(
    buf: bytes, pos: int, depth_left: int
) -> tuple[dict[bytes, BencodeValue], int]:
    result: dict[bytes, BencodeValue] = {}
    previous: bytes | None = None
    pos += 1
    while True:
        if pos >= len(buf):
            raise BencodeError("unterminated dictionary")
        if buf[pos : pos + 1] == b"e":
            return result, pos + 1
        if buf[pos : pos + 1] not in _DIGITS:
            raise BencodeError(f"dictionary key at offset {pos} is not a byte string")
        key_pos = pos
        key, pos = _decode_bytes(buf, pos)
        if previous is not None:
            if key == previous:
                raise BencodeError(f"duplicate dictionary key {key!r} at offset {key_pos}")
            if key < previous:
                raise BencodeError(f"unsorted dictionary key {key!r} at offset {key_pos}")
        result[key], pos = _decode_at(buf, pos, depth_left)
        previous = key


def _check_max_depth(max_depth: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("max_depth must be a non-negative int")
