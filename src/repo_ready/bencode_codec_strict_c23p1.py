"""Strict, canonical BitTorrent bencode encoding and decoding.

The supported values are integers, byte strings, lists and dictionaries with
byte string keys.  Every value has exactly one encoding: :func:`encode` always
emits it, with dictionary keys sorted as raw bytes, and :func:`decode` rejects
everything else, including leading zeros, ``-0``, unsorted or duplicate keys
and trailing data.

Both directions are iterative, so nesting depth is not bounded by the Python
recursion limit.  Integers are converted through :class:`decimal.Decimal`, so
they are not bounded by the interpreter's integer string conversion limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Union

BencodeValue = Union[
    int, bytes, list["BencodeValue"], dict[bytes, "BencodeValue"]
]

_END = ord("e")
_INT = ord("i")
_LIST = ord("l")
_DICT = ord("d")
_DIGITS = b"0123456789"


class BencodeError(ValueError):
    """Raised for non-canonical or malformed data and cyclic containers."""


@dataclass
class _Frame:
    """A list or dictionary that is still being decoded."""

    container: list[BencodeValue] | dict[bytes, BencodeValue]
    key: bytes | None = None
    last_key: bytes | None = None


def encode(value: BencodeValue) -> bytes:
    """Return the canonical bencoding of ``value``.

    Raises :class:`TypeError` for unsupported types (including ``bool``,
    ``str``, ``tuple`` and ``bytearray``) and non-``bytes`` dictionary keys,
    and :class:`BencodeError` if a container contains itself.
    """
    chunks: list[bytes] = []
    open_ids: set[int] = set()
    # Each entry is (closing, object); the last entry is processed first.
    pending: list[tuple[bool, object]] = [(False, value)]
    while pending:
        closing, item = pending.pop()
        if closing:
            chunks.append(b"e")
            open_ids.discard(id(item))
        elif isinstance(item, bool):
            raise TypeError("cannot bencode a value of type bool")
        elif isinstance(item, int):
            chunks.append(b"i" + str(Decimal(item)).encode("ascii") + b"e")
        elif isinstance(item, bytes):
            chunks.append(b"%d:" % len(item))
            chunks.append(item)
        elif isinstance(item, (list, dict)):
            if id(item) in open_ids:
                raise BencodeError("cannot bencode a cyclic container")
            open_ids.add(id(item))
            pending.append((True, item))
            if isinstance(item, list):
                chunks.append(b"l")
                children: list[object] = list(item)
            else:
                chunks.append(b"d")
                for key in item:
                    if not isinstance(key, bytes):
                        raise TypeError(
                            "dictionary keys must be bytes, "
                            f"not {type(key).__name__}"
                        )
                children = [
                    part for key in sorted(item) for part in (key, item[key])
                ]
            pending.extend((False, child) for child in reversed(children))
        else:
            raise TypeError(
                f"cannot bencode a value of type {type(item).__name__}"
            )
    return b"".join(chunks)


def decode(data: bytes) -> BencodeValue:
    """Decode exactly one canonically bencoded value from ``data``.

    Raises :class:`TypeError` if ``data`` is not ``bytes`` and
    :class:`BencodeError` if it is empty, truncated, malformed, non-canonical
    or followed by trailing data.
    """
    if not isinstance(data, bytes):
        raise TypeError(f"data must be bytes, not {type(data).__name__}")

    stack: list[_Frame] = []
    pos = 0
    while True:
        if pos >= len(data):
            raise BencodeError(f"unexpected end of data at offset {pos}")
        token = data[pos]
        frame = stack[-1] if stack else None
        value: BencodeValue

        if frame is not None and token == _END:
            if frame.key is not None:
                raise BencodeError(f"missing dictionary value at offset {pos}")
            value = stack.pop().container
            pos += 1
        elif (
            frame is not None
            and isinstance(frame.container, dict)
            and frame.key is None
        ):
            if token not in _DIGITS:
                raise BencodeError(
                    f"dictionary key must be a byte string at offset {pos}"
                )
            start = pos
            key, pos = _read_bytes(data, pos)
            if frame.last_key is not None and key <= frame.last_key:
                problem = "duplicate" if key == frame.last_key else "unsorted"
                raise BencodeError(
                    f"{problem} dictionary key at offset {start}"
                )
            frame.key = frame.last_key = key
            continue
        elif token == _LIST:
            stack.append(_Frame([]))
            pos += 1
            continue
        elif token == _DICT:
            stack.append(_Frame({}))
            pos += 1
            continue
        elif token == _INT:
            value, pos = _read_int(data, pos)
        elif token in _DIGITS:
            value, pos = _read_bytes(data, pos)
        else:
            raise BencodeError(f"invalid token at offset {pos}")

        if not stack:
            break
        parent = stack[-1]
        if isinstance(parent.container, list):
            parent.container.append(value)
        else:
            assert parent.key is not None  # keys are read before values
            parent.container[parent.key] = value
            parent.key = None

    if pos != len(data):
        raise BencodeError(f"trailing data at offset {pos}")
    return value


def _read_int(data: bytes, pos: int) -> tuple[int, int]:
    """Read the ``i<digits>e`` integer at ``pos``; return it and the end."""
    end = data.find(b"e", pos + 1)
    if end < 0:
        raise BencodeError(f"unterminated integer at offset {pos}")
    text = data[pos + 1 : end]
    digits = text[1:] if text.startswith(b"-") else text
    if not digits.isdigit():
        raise BencodeError(f"invalid integer at offset {pos}")
    if digits.startswith(b"0") and text != b"0":
        raise BencodeError(f"non-canonical integer at offset {pos}")
    return int(Decimal(text.decode("ascii"))), end + 1


def _read_bytes(data: bytes, pos: int) -> tuple[bytes, int]:
    """Read the ``<length>:<bytes>`` string at ``pos``; return it and the end."""
    colon = data.find(b":", pos)
    digits = data[pos:colon] if colon >= 0 else b""
    if not digits.isdigit():
        raise BencodeError(f"invalid string length at offset {pos}")
    if digits.startswith(b"0") and digits != b"0":
        raise BencodeError(f"non-canonical string length at offset {pos}")
    # A length with more digits than len(data) cannot fit; skip converting it.
    if len(digits) > len(str(len(data))):
        raise BencodeError(f"truncated string at offset {pos}")
    end = colon + 1 + int(digits)
    if end > len(data):
        raise BencodeError(f"truncated string at offset {pos}")
    return data[colon + 1 : end], end
