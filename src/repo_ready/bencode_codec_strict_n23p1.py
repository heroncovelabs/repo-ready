"""Strict BitTorrent bencode encoding and decoding.

Supported values
----------------
``int``
    Encoded as ``i<decimal>e``.  ``bool`` is rejected even though it is an
    ``int`` subclass, because it has no bencode meaning.
``bytes`` / ``bytearray``
    Encoded as ``<length>:<raw bytes>``.  Decoding always yields ``bytes``.
    ``str`` is rejected: callers must choose an encoding explicitly.
``list`` / ``tuple``
    Encoded as ``l<items>e``.  Decoding always yields ``list``.
``dict``
    Encoded as ``d<key><value>...e`` with ``bytes`` keys emitted in ascending
    raw byte order, so output is canonical and deterministic.

Decoding is strict and only accepts the canonical form that :func:`encode`
produces.  It rejects integers with leading zeros, ``-0``, empty or signed
string lengths, length prefixes with leading zeros, truncated input, unknown
type markers, dictionary keys that are not byte strings, unsorted or
duplicate dictionary keys, and trailing bytes after the top-level value.

Malformed data raises :class:`BencodeDecodeError` and unencodable values raise
:class:`BencodeEncodeError`; both subclass :class:`BencodeError`, which is a
``ValueError``.  Unsupported argument types raise ``TypeError``.

Only the Python standard library is used.
"""

from typing import Dict, List, Set, Tuple, Union

BencodeValue = Union[int, bytes, List["BencodeValue"], Dict[bytes, "BencodeValue"]]

DEFAULT_MAX_DEPTH = 256

_DIGITS = b"0123456789"


class BencodeError(ValueError):
    """Base class for bencode encoding and decoding failures."""


class BencodeEncodeError(BencodeError):
    """Raised when a value cannot be encoded as bencode."""


class BencodeDecodeError(BencodeError):
    """Raised when input is not strictly canonical bencode.

    ``position`` is the byte offset at which the problem was detected.
    """

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at byte {position}")
        self.position = position


def encode(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical bencode encoding of ``value``.

    Containers may nest at most ``max_depth`` levels deep.  Cyclic containers
    raise :class:`BencodeEncodeError`.
    """
    _check_max_depth(max_depth)
    out: List[bytes] = []
    _encode_into(value, out, 0, max_depth, set())
    return b"".join(out)


def decode(data: Union[bytes, bytearray], *, max_depth: int = DEFAULT_MAX_DEPTH) -> BencodeValue:
    """Decode exactly one canonical bencode value spanning all of ``data``.

    Containers may nest at most ``max_depth`` levels deep.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"bencode input must be bytes or bytearray, not {type(data).__name__}")
    _check_max_depth(max_depth)
    raw = bytes(data)
    if not raw:
        raise BencodeDecodeError("empty input", 0)
    value, end = _decode_at(raw, 0, 0, max_depth)
    if end != len(raw):
        raise BencodeDecodeError("trailing data after value", end)
    return value


def _check_max_depth(max_depth: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError("max_depth must be an int")
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")


def _encode_into(value: object, out: List[bytes], depth: int, max_depth: int, active: Set[int]) -> None:
    if isinstance(value, bool):
        raise TypeError("cannot bencode bool")
    if isinstance(value, int):
        out.append(b"i%de" % value)
        return
    if isinstance(value, (bytes, bytearray)):
        out.append(b"%d:" % len(value))
        out.append(bytes(value))
        return
    if isinstance(value, (list, tuple, dict)):
        _encode_container(value, out, depth, max_depth, active)
        return
    raise TypeError(f"cannot bencode value of type {type(value).__name__}")


def _encode_container(
    value: Union[list, tuple, dict], out: List[bytes], depth: int, max_depth: int, active: Set[int]
) -> None:
    if depth >= max_depth:
        raise BencodeEncodeError(f"nesting exceeds max_depth {max_depth}")
    if id(value) in active:
        raise BencodeEncodeError("cannot bencode a cyclic structure")
    active.add(id(value))
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, bytes):
                raise TypeError(f"dict keys must be bytes, not {type(key).__name__}")
        out.append(b"d")
        for key in sorted(value):
            _encode_into(key, out, depth + 1, max_depth, active)
            _encode_into(value[key], out, depth + 1, max_depth, active)
    else:
        out.append(b"l")
        for item in value:
            _encode_into(item, out, depth + 1, max_depth, active)
    out.append(b"e")
    active.discard(id(value))


def _decode_at(data: bytes, pos: int, depth: int, max_depth: int) -> Tuple[BencodeValue, int]:
    if pos >= len(data):
        raise BencodeDecodeError("unexpected end of input", pos)
    marker = data[pos : pos + 1]
    if marker == b"i":
        return _decode_int(data, pos)
    if marker in (b"l", b"d"):
        if depth >= max_depth:
            raise BencodeDecodeError(f"nesting exceeds max_depth {max_depth}", pos)
        if marker == b"l":
            return _decode_list(data, pos, depth, max_depth)
        return _decode_dict(data, pos, depth, max_depth)
    if marker in _DIGITS:
        return _decode_bytes(data, pos)
    raise BencodeDecodeError(f"unexpected byte {marker!r}", pos)


def _scan_digits(data: bytes, pos: int) -> int:
    """Return the index just past the run of ASCII digits starting at ``pos``."""
    end = pos
    while end < len(data) and data[end : end + 1] in _DIGITS:
        end += 1
    return end


def _parse_decimal(digits: bytes, pos: int) -> int:
    try:
        return int(digits)
    except ValueError as exc:  # e.g. exceeds the interpreter's digit limit
        raise BencodeDecodeError(f"unparseable number: {exc}", pos) from None


def _decode_int(data: bytes, pos: int) -> Tuple[int, int]:
    start = pos + 1
    negative = data[start : start + 1] == b"-"
    digits_start = start + 1 if negative else start
    digits_end = _scan_digits(data, digits_start)
    if digits_end >= len(data):
        raise BencodeDecodeError("unterminated integer", digits_end)
    if data[digits_end : digits_end + 1] != b"e":
        raise BencodeDecodeError("invalid character in integer", digits_end)
    digits = data[digits_start:digits_end]
    if not digits:
        raise BencodeDecodeError("integer has no digits", digits_start)
    if digits[:1] == b"0" and len(digits) > 1:
        raise BencodeDecodeError("integer has leading zero", digits_start)
    if negative and digits == b"0":
        raise BencodeDecodeError("negative zero is not allowed", start)
    number = _parse_decimal(digits, digits_start)
    return (-number if negative else number), digits_end + 1


def _decode_bytes(data: bytes, pos: int) -> Tuple[bytes, int]:
    colon = _scan_digits(data, pos)
    if colon >= len(data):
        raise BencodeDecodeError("unterminated string length", colon)
    if data[colon : colon + 1] != b":":
        raise BencodeDecodeError("invalid character in string length", colon)
    digits = data[pos:colon]
    if digits[:1] == b"0" and len(digits) > 1:
        raise BencodeDecodeError("string length has leading zero", pos)
    length = _parse_decimal(digits, pos)
    start = colon + 1
    end = start + length
    if end > len(data):
        raise BencodeDecodeError(f"string of length {length} exceeds input", start)
    return data[start:end], end


def _decode_list(data: bytes, pos: int, depth: int, max_depth: int) -> Tuple[List[BencodeValue], int]:
    items: List[BencodeValue] = []
    pos += 1
    while data[pos : pos + 1] != b"e":
        if pos >= len(data):
            raise BencodeDecodeError("unterminated list", pos)
        item, pos = _decode_at(data, pos, depth + 1, max_depth)
        items.append(item)
    return items, pos + 1


def _decode_dict(data: bytes, pos: int, depth: int, max_depth: int) -> Tuple[Dict[bytes, BencodeValue], int]:
    result: Dict[bytes, BencodeValue] = {}
    previous_key = None
    pos += 1
    while data[pos : pos + 1] != b"e":
        if pos >= len(data):
            raise BencodeDecodeError("unterminated dict", pos)
        if data[pos : pos + 1] not in _DIGITS:
            raise BencodeDecodeError("dict key must be a byte string", pos)
        key_pos = pos
        key, pos = _decode_bytes(data, pos)
        if previous_key is not None:
            if key == previous_key:
                raise BencodeDecodeError(f"duplicate dict key {key!r}", key_pos)
            if key < previous_key:
                raise BencodeDecodeError(f"dict key {key!r} is out of order", key_pos)
        if pos >= len(data):
            raise BencodeDecodeError(f"missing value for dict key {key!r}", pos)
        result[key], pos = _decode_at(data, pos, depth + 1, max_depth)
        previous_key = key
    return result, pos + 1
