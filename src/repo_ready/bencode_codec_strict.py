"""Strict BitTorrent bencode encoder/decoder.

Supports ints, bytes, lists and dicts (bytes keys, sorted, unique).
Non-canonical input (leading zeros, ``-0``, unsorted or duplicate keys,
trailing data, ...) is rejected with :class:`BencodeError`.
"""

from __future__ import annotations

from typing import Union

__all__ = ["BencodeError", "BencodeValue", "decode", "encode"]

BencodeValue = Union[int, bytes, list, dict]

_MAX_DEPTH = 256


class BencodeError(ValueError):
    """Raised for unencodable values or invalid/non-canonical input."""


def encode(value: object) -> bytes:
    """Encode ``value`` canonically (dict keys sorted as raw bytes)."""
    out = bytearray()
    _encode(value, out, 0)
    return bytes(out)


def _encode(value: object, out: bytearray, depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise BencodeError("nesting too deep")
    if isinstance(value, bool):
        raise BencodeError("bool is not encodable")
    if isinstance(value, int):
        out += b"i%de" % value
    elif isinstance(value, bytes):
        out += b"%d:" % len(value) + value
    elif isinstance(value, list):
        out += b"l"
        for item in value:
            _encode(item, out, depth + 1)
        out += b"e"
    elif isinstance(value, dict):
        for key in value:
            if not isinstance(key, bytes):
                raise BencodeError("dict keys must be bytes")
        out += b"d"
        for key in sorted(value):
            _encode(key, out, depth + 1)
            _encode(value[key], out, depth + 1)
        out += b"e"
    else:
        raise BencodeError(f"unsupported type: {type(value).__name__}")


def decode(data: bytes) -> BencodeValue:
    """Decode a single canonical bencoded value; reject anything else."""
    if not isinstance(data, (bytes, bytearray)):
        raise BencodeError("input must be bytes")
    data = bytes(data)
    value, pos = _decode(data, 0, 0)
    if pos != len(data):
        raise BencodeError("trailing data after value")
    return value


def _read_int(data: bytes, pos: int, end: int) -> int:
    text = data[pos:end]
    digits = text[1:] if text.startswith(b"-") else text
    if not digits or not all(48 <= c <= 57 for c in digits):
        raise BencodeError("malformed integer")
    if digits[0] == 48 and (len(digits) > 1 or text.startswith(b"-")):
        raise BencodeError("non-canonical integer")
    return int(text)


def _decode(data: bytes, pos: int, depth: int) -> tuple[BencodeValue, int]:
    if depth > _MAX_DEPTH:
        raise BencodeError("nesting too deep")
    if pos >= len(data):
        raise BencodeError("unexpected end of input")
    c = data[pos : pos + 1]
    if c == b"i":
        end = data.find(b"e", pos)
        if end < 0:
            raise BencodeError("unterminated integer")
        return _read_int(data, pos + 1, end), end + 1
    if c.isdigit() and c in b"0123456789":
        colon = data.find(b":", pos)
        if colon < 0:
            raise BencodeError("missing string colon")
        length_text = data[pos:colon]
        if not all(48 <= b <= 57 for b in length_text):
            raise BencodeError("malformed string length")
        if length_text[0] == 48 and len(length_text) > 1:
            raise BencodeError("non-canonical string length")
        length = int(length_text)
        start = colon + 1
        if start + length > len(data):
            raise BencodeError("string truncated")
        return data[start : start + length], start + length
    if c == b"l":
        pos += 1
        items: list = []
        while True:
            if pos >= len(data):
                raise BencodeError("unterminated list")
            if data[pos : pos + 1] == b"e":
                return items, pos + 1
            item, pos = _decode(data, pos, depth + 1)
            items.append(item)
    if c == b"d":
        pos += 1
        result: dict = {}
        prev: bytes | None = None
        while True:
            if pos >= len(data):
                raise BencodeError("unterminated dict")
            if data[pos : pos + 1] == b"e":
                return result, pos + 1
            if not data[pos : pos + 1].isdigit():
                raise BencodeError("dict key must be a byte string")
            key, pos = _decode(data, pos, depth + 1)
            if prev is not None and key <= prev:
                raise BencodeError("dict keys unsorted or duplicate")
            prev = key
            if pos >= len(data) or data[pos : pos + 1] == b"e":
                raise BencodeError("dict key without value")
            result[key], pos = _decode(data, pos, depth + 1)
    raise BencodeError(f"invalid token at offset {pos}")
