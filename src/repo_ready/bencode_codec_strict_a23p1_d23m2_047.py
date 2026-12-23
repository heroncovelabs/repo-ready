"""Strict bencode encoder and decoder.

Pure standard library. Supported values are integers, byte strings, lists and
dictionaries with byte-string keys. ``encode`` also accepts ``bytearray`` as a
byte string and ``tuple`` as a list; ``decode`` always returns ``int``,
``bytes``, ``list`` and ``dict``.

Only the canonical encoding is accepted by ``decode``:

- integers have no leading zeros, no ``+`` sign and no negative zero;
- string lengths have no leading zeros;
- dictionary keys are byte strings in strictly ascending raw-byte order
  (so duplicates are rejected);
- exactly one value is present, with no trailing data.

All failures raise :class:`BencodeError`. Both directions use an explicit
stack, so deeply nested input cannot exhaust the Python recursion limit.
Integers longer than the interpreter's int/str conversion limit are rejected.
"""

from __future__ import annotations

from typing import Iterator, Union

__all__ = ["BencodeError", "BencodeValue", "decode", "encode"]

BencodeValue = Union[int, bytes, "list[BencodeValue]", "dict[bytes, BencodeValue]"]

_DIGITS = frozenset(b"0123456789")


class BencodeError(ValueError):
    """Raised for unsupported values and invalid or non-canonical encodings."""


def _encode_bytes(value: bytes | bytearray) -> bytes:
    raw = bytes(memoryview(value))
    return b"%d:%s" % (len(raw), raw)


def _sorted_items(value: dict) -> Iterator[object]:
    """Yield alternating keys and values of ``value`` in canonical key order."""
    items: list[tuple[bytes, object]] = []
    for key, item in value.items():
        if not isinstance(key, (bytes, bytearray)):
            raise BencodeError(f"dictionary key must be bytes, not {type(key).__name__}")
        items.append((bytes(memoryview(key)), item))
    items.sort(key=lambda pair: pair[0])
    if any(left[0] == right[0] for left, right in zip(items, items[1:])):
        raise BencodeError("duplicate dictionary key")
    return (part for pair in items for part in pair)


def encode(value: object) -> bytes:
    """Return the canonical bencoding of ``value``."""
    out: list[bytes] = []
    # Each frame is (remaining children, id of the container being encoded).
    stack: list[tuple[Iterator[object], int]] = [(iter((value,)), 0)]
    active: set[int] = set()
    end = object()

    while stack:
        children, container_id = stack[-1]
        item = next(children, end)
        if item is end:
            stack.pop()
            if stack:
                active.discard(container_id)
                out.append(b"e")
        elif isinstance(item, bool):
            raise BencodeError("cannot encode bool")
        elif isinstance(item, int):
            try:
                out.append(b"i%de" % item)
            except ValueError as exc:
                raise BencodeError("integer is too large to encode") from exc
        elif isinstance(item, (bytes, bytearray)):
            out.append(_encode_bytes(item))
        elif isinstance(item, (list, tuple, dict)):
            if id(item) in active:
                raise BencodeError("cannot encode a self-referencing container")
            active.add(id(item))
            if isinstance(item, dict):
                out.append(b"d")
                stack.append((_sorted_items(item), id(item)))
            else:
                out.append(b"l")
                stack.append((iter(item), id(item)))
        else:
            raise BencodeError(f"cannot encode {type(item).__name__}")

    return b"".join(out)


def _scan_digits(data: bytes, start: int) -> int:
    """Return the index of the first non-digit at or after ``start``."""
    end = start
    while end < len(data) and data[end] in _DIGITS:
        end += 1
    return end


def _to_int(text: bytes, offset: int) -> int:
    try:
        return int(text)
    except ValueError as exc:
        raise BencodeError(f"integer too large at offset {offset}") from exc


def _decode_int(data: bytes, pos: int) -> tuple[int, int]:
    start = pos + 1
    digits_start = start + 1 if data[start : start + 1] == b"-" else start
    end = _scan_digits(data, digits_start)
    if end == digits_start or data[end : end + 1] != b"e":
        raise BencodeError(f"malformed integer at offset {pos}")
    if data[digits_start : digits_start + 1] == b"0":
        if end - digits_start > 1:
            raise BencodeError(f"leading zero in integer at offset {pos}")
        if digits_start != start:
            raise BencodeError(f"negative zero at offset {pos}")
    return _to_int(data[start:end], pos), end + 1


def _decode_bytes(data: bytes, pos: int) -> tuple[bytes, int]:
    end = _scan_digits(data, pos)
    if data[end : end + 1] != b":":
        raise BencodeError(f"malformed string length at offset {pos}")
    if data[pos : pos + 1] == b"0" and end - pos > 1:
        raise BencodeError(f"leading zero in string length at offset {pos}")
    length = _to_int(data[pos:end], pos)
    start = end + 1
    if length > len(data) - start:
        raise BencodeError(f"truncated string at offset {pos}")
    return data[start : start + length], start + length


def decode(data: bytes | bytearray | memoryview) -> BencodeValue:
    """Decode exactly one canonically bencoded value from ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise BencodeError(f"input must be bytes-like, not {type(data).__name__}")
    data = bytes(data)

    # Open containers, innermost last. ``keys`` runs parallel to ``stack`` and
    # holds, for dictionaries, the latest key read; ``pending`` marks a key
    # that is still waiting for its value.
    stack: list[list | dict] = []
    keys: list[bytes | None] = []
    pending: list[bool] = []
    pos = 0

    while True:
        if pos >= len(data):
            raise BencodeError(f"unexpected end of input at offset {pos}")
        token = data[pos]
        parent = stack[-1] if stack else None
        wants_key = isinstance(parent, dict) and not pending[-1]
        value: BencodeValue

        if token == ord("e") and parent is not None:
            if pending[-1]:
                raise BencodeError(f"dictionary key without value at offset {pos}")
            value = stack.pop()
            keys.pop()
            pending.pop()
            pos += 1
        elif wants_key:
            if token not in _DIGITS:
                raise BencodeError(f"dictionary key must be a string at offset {pos}")
            key, end = _decode_bytes(data, pos)
            previous = keys[-1]
            if previous is not None and key <= previous:
                raise BencodeError(f"unsorted or duplicate dictionary key at offset {pos}")
            keys[-1] = key
            pending[-1] = True
            pos = end
            continue
        elif token in (ord("l"), ord("d")):
            stack.append([] if token == ord("l") else {})
            keys.append(None)
            pending.append(False)
            pos += 1
            continue
        elif token == ord("i"):
            value, pos = _decode_int(data, pos)
        elif token in _DIGITS:
            value, pos = _decode_bytes(data, pos)
        else:
            raise BencodeError(f"invalid token at offset {pos}")

        if not stack:
            if pos != len(data):
                raise BencodeError(f"trailing data at offset {pos}")
            return value
        container = stack[-1]
        if isinstance(container, list):
            container.append(value)
        else:
            container[keys[-1]] = value
            pending[-1] = False
