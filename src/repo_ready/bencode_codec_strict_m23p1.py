"""Strict BitTorrent bencode encoder and decoder.

Supported values
----------------
``int``
    Encoded as ``i<digits>e``.  ``bool`` is rejected even though it is an
    ``int`` subclass, because its intent is ambiguous.
``bytes`` / ``bytearray``
    Encoded as ``<length>:<raw bytes>``.  ``str`` is rejected; callers must
    choose an encoding explicitly.
``list`` / ``tuple``
    Encoded as ``l<items>e``.  Decoding always yields ``list``.
``dict``
    Encoded as ``d<key><value>...e`` with byte-string keys emitted in
    ascending raw byte order.  Decoding always yields ``dict``.

Only the canonical encoding of a value is accepted when decoding.  The
decoder rejects integers with leading zeros, ``-0``, empty integers, string
lengths with leading zeros or signs, dictionary keys that are not byte
strings, unsorted or duplicate keys, truncated input, unknown type markers,
trailing data and nesting deeper than ``max_depth``.  Consequently
``encode(decode(data)) == data`` for every accepted ``data``.

Only the Python standard library is used; output is fully deterministic.
"""

from typing import Union

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "BencodeDecodeError",
    "BencodeEncodeError",
    "BencodeError",
    "BencodeValue",
    "decode",
    "encode",
]

DEFAULT_MAX_DEPTH = 256

BencodeValue = Union[int, bytes, list["BencodeValue"], dict[bytes, "BencodeValue"]]

_DIGITS = frozenset(b"0123456789")


class BencodeError(ValueError):
    """Base class for all bencode errors."""


class BencodeEncodeError(BencodeError):
    """Raised when a value cannot be encoded."""


class BencodeDecodeError(BencodeError):
    """Raised when input is not a canonical bencode document.

    ``position`` is the byte offset at which the problem was detected.
    """

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at byte {position}")
        self.position = position


def encode(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical bencoding of ``value``.

    Raises :class:`BencodeEncodeError` for unsupported types, non-bytes
    dictionary keys, or containers nested deeper than ``max_depth`` (which
    also catches self-referencing containers).
    """
    _check_max_depth(max_depth)
    out: list[bytes] = []
    _encode_into(value, out, 0, max_depth)
    return b"".join(out)


def decode(data: bytes | bytearray | memoryview, *, max_depth: int = DEFAULT_MAX_DEPTH) -> BencodeValue:
    """Decode a single canonical bencode document from ``data``.

    Raises :class:`TypeError` if ``data`` is not bytes-like and
    :class:`BencodeDecodeError` if it is not exactly one canonical value.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"decode() expects bytes-like input, got {type(data).__name__}")
    _check_max_depth(max_depth)
    buf = bytes(data)
    if not buf:
        raise BencodeDecodeError("empty input", 0)
    value, end = _Decoder(buf, max_depth).decode_value(0, 0)
    if end != len(buf):
        raise BencodeDecodeError("trailing data after value", end)
    return value


def _check_max_depth(max_depth: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError(f"max_depth must be a positive integer, got {max_depth!r}")


def _encode_into(value: object, out: list[bytes], depth: int, max_depth: int) -> None:
    if isinstance(value, bool):
        raise BencodeEncodeError("cannot encode bool; use int explicitly")
    if isinstance(value, int):
        try:
            out.append(b"i%de" % value)
        except ValueError:
            # Python caps int/str conversion at sys.get_int_max_str_digits().
            raise BencodeEncodeError("integer has too many digits to encode") from None
    elif isinstance(value, (bytes, bytearray)):
        out.append(b"%d:" % len(value))
        out.append(bytes(value))
    elif isinstance(value, (list, tuple)):
        _enter_container(depth, max_depth)
        out.append(b"l")
        for item in value:
            _encode_into(item, out, depth + 1, max_depth)
        out.append(b"e")
    elif isinstance(value, dict):
        _enter_container(depth, max_depth)
        for key in value:
            if not isinstance(key, bytes):
                raise BencodeEncodeError(f"dict keys must be bytes, got {type(key).__name__}")
        out.append(b"d")
        for key in sorted(value):
            out.append(b"%d:" % len(key))
            out.append(key)
            _encode_into(value[key], out, depth + 1, max_depth)
        out.append(b"e")
    else:
        raise BencodeEncodeError(f"cannot encode value of type {type(value).__name__}")


def _enter_container(depth: int, max_depth: int) -> None:
    if depth >= max_depth:
        raise BencodeEncodeError(f"nesting exceeds max_depth={max_depth}")


class _Decoder:
    def __init__(self, data: bytes, max_depth: int) -> None:
        self.data = data
        self.max_depth = max_depth

    def decode_value(self, pos: int, depth: int) -> tuple[BencodeValue, int]:
        if pos >= len(self.data):
            raise BencodeDecodeError("unexpected end of input", pos)
        marker = self.data[pos]
        if marker == ord("i"):
            return self.decode_int(pos)
        if marker in _DIGITS:
            return self.decode_bytes(pos)
        if marker == ord("l"):
            return self.decode_list(pos, depth)
        if marker == ord("d"):
            return self.decode_dict(pos, depth)
        raise BencodeDecodeError(f"invalid type marker {bytes([marker])!r}", pos)

    def decode_int(self, pos: int) -> tuple[int, int]:
        start = pos + 1
        end = self.data.find(b"e", start)
        if end == -1:
            raise BencodeDecodeError("unterminated integer", pos)
        body = self.data[start:end]
        digits = body[1:] if body.startswith(b"-") else body
        if not digits or not all(byte in _DIGITS for byte in digits):
            raise BencodeDecodeError(f"malformed integer {body!r}", start)
        if digits.startswith(b"0") and body != b"0":
            raise BencodeDecodeError(f"non-canonical integer {body!r}", start)
        return self.parse_digits(body, start), end + 1

    def decode_bytes(self, pos: int) -> tuple[bytes, int]:
        colon = self.data.find(b":", pos)
        if colon == -1:
            raise BencodeDecodeError("unterminated string length", pos)
        length_text = self.data[pos:colon]
        if not all(byte in _DIGITS for byte in length_text):
            raise BencodeDecodeError(f"malformed string length {length_text!r}", pos)
        if length_text.startswith(b"0") and length_text != b"0":
            raise BencodeDecodeError(f"non-canonical string length {length_text!r}", pos)
        start = colon + 1
        end = start + self.parse_digits(length_text, pos)
        if end > len(self.data):
            raise BencodeDecodeError("string extends past end of input", start)
        return self.data[start:end], end

    def decode_list(self, pos: int, depth: int) -> tuple[list[BencodeValue], int]:
        self.enter_container(pos, depth)
        items: list[BencodeValue] = []
        pos += 1
        while not self.at_end_marker(pos):
            item, pos = self.decode_value(pos, depth + 1)
            items.append(item)
        return items, pos + 1

    def decode_dict(self, pos: int, depth: int) -> tuple[dict[bytes, BencodeValue], int]:
        self.enter_container(pos, depth)
        result: dict[bytes, BencodeValue] = {}
        previous: bytes | None = None
        pos += 1
        while not self.at_end_marker(pos):
            if self.data[pos] not in _DIGITS:
                raise BencodeDecodeError("dict key must be a byte string", pos)
            key_pos = pos
            key, pos = self.decode_bytes(pos)
            if previous is not None:
                if key == previous:
                    raise BencodeDecodeError(f"duplicate dict key {key!r}", key_pos)
                if key < previous:
                    raise BencodeDecodeError(f"dict key {key!r} is out of order", key_pos)
            value, pos = self.decode_value(pos, depth + 1)
            result[key] = value
            previous = key
        return result, pos + 1

    @staticmethod
    def parse_digits(text: bytes, pos: int) -> int:
        try:
            return int(text)
        except ValueError:
            # Python caps int/str conversion at sys.get_int_max_str_digits().
            raise BencodeDecodeError(f"number too long ({len(text)} digits)", pos) from None

    def at_end_marker(self, pos: int) -> bool:
        if pos >= len(self.data):
            raise BencodeDecodeError("unexpected end of input", pos)
        return self.data[pos] == ord("e")

    def enter_container(self, pos: int, depth: int) -> None:
        if depth >= self.max_depth:
            raise BencodeDecodeError(f"nesting exceeds max_depth={self.max_depth}", pos)
