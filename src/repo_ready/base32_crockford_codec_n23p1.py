"""Crockford Base32 encoding and decoding.

Implements the alphabet described at https://www.crockford.com/base32.html:

* Encoding always emits upper-case symbols from ``0123456789ABCDEFGHJKMNPQRSTVWXYZ``.
* Decoding is case-insensitive, maps the ambiguous letters ``I``/``L`` to ``1``
  and ``O`` to ``0``, and ignores ``-`` separators.
* An optional trailing check symbol encodes the value modulo 37 using the
  extra symbols ``*~$=U``.
* Any other character is rejected with :class:`CrockfordDecodeError`.

Two flavours are provided: integer codecs (``encode_int``/``decode_int``) and
byte codecs (``encode_bytes``/``decode_bytes``). Byte strings are packed as a
big-endian bit stream, five bits per symbol, with the final symbol zero-padded;
no padding characters are emitted.
"""

from __future__ import annotations

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CHECK_ALPHABET = ALPHABET + "*~$=U"
CHECK_MODULUS = 37

_ALIASES = {"I": "1", "L": "1", "O": "0"}
_DECODE_MAP: dict[str, int] = {symbol: value for value, symbol in enumerate(ALPHABET)}
for _alias, _target in _ALIASES.items():
    _DECODE_MAP[_alias] = _DECODE_MAP[_target]
_CHECK_DECODE_MAP: dict[str, int] = {
    symbol: value for value, symbol in enumerate(CHECK_ALPHABET)
}
for _alias, _target in _ALIASES.items():
    _CHECK_DECODE_MAP[_alias] = _CHECK_DECODE_MAP[_target]

_SEPARATOR = "-"


class CrockfordDecodeError(ValueError):
    """Raised when a string is not valid Crockford Base32."""


def check_symbol(value: int) -> str:
    """Return the Crockford check symbol for a non-negative integer."""
    _require_non_negative_int(value)
    return CHECK_ALPHABET[value % CHECK_MODULUS]


def encode_int(value: int, *, checksum: bool = False) -> str:
    """Encode a non-negative integer, optionally appending a check symbol."""
    _require_non_negative_int(value)
    symbols: list[str] = []
    remaining = value
    while True:
        remaining, digit = divmod(remaining, 32)
        symbols.append(ALPHABET[digit])
        if remaining == 0:
            break
    encoded = "".join(reversed(symbols))
    if checksum:
        encoded += check_symbol(value)
    return encoded


def decode_int(text: str, *, checksum: bool = False) -> int:
    """Decode a Crockford Base32 string to an integer.

    When ``checksum`` is true the final symbol is treated as a check symbol
    and verified against the decoded value.
    """
    body, check = _split(text, checksum=checksum)
    if not body:
        raise CrockfordDecodeError("no symbols to decode")
    value = 0
    for symbol in body:
        value = value * 32 + _DECODE_MAP[symbol]
    if check is not None:
        _verify_check(value, check)
    return value


def encode_bytes(data: bytes, *, checksum: bool = False) -> str:
    """Encode bytes as Crockford Base32, optionally appending a check symbol.

    The check symbol is computed over the big-endian integer value of ``data``.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes-like, not {type(data).__name__}")
    raw = bytes(data)
    value = int.from_bytes(raw, "big")
    bit_length = len(raw) * 8
    symbol_count = -(-bit_length // 5)
    padding_bits = symbol_count * 5 - bit_length
    number = value << padding_bits
    encoded = "".join(
        ALPHABET[(number >> (5 * index)) & 0x1F]
        for index in range(symbol_count - 1, -1, -1)
    )
    if checksum:
        encoded += check_symbol(value)
    return encoded


def decode_bytes(text: str, *, checksum: bool = False) -> bytes:
    """Decode a Crockford Base32 string produced by :func:`encode_bytes`.

    Lengths that cannot arise from whole bytes, and non-zero padding bits,
    are rejected so that every byte string has exactly one encoding.
    """
    body, check = _split(text, checksum=checksum)
    bit_length = len(body) * 5
    byte_count = bit_length // 8
    padding_bits = bit_length - byte_count * 8
    if padding_bits >= 5:
        raise CrockfordDecodeError(
            f"invalid length {len(body)}: does not correspond to whole bytes"
        )
    number = 0
    for symbol in body:
        number = (number << 5) | _DECODE_MAP[symbol]
    if number & ((1 << padding_bits) - 1):
        raise CrockfordDecodeError("non-zero padding bits in final symbol")
    number >>= padding_bits
    if check is not None:
        _verify_check(number, check)
    return number.to_bytes(byte_count, "big")


def _require_non_negative_int(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"value must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"value must be non-negative, got {value}")


def _split(text: str, *, checksum: bool) -> tuple[str, str | None]:
    """Normalise ``text`` and split off the check symbol when requested."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    # Upper-case only ASCII so that non-ASCII look-alikes (e.g. dotless i) are rejected.
    symbols = [
        (position, char.upper() if char.isascii() else char)
        for position, char in enumerate(text)
        if char != _SEPARATOR
    ]
    check: str | None = None
    if checksum:
        if not symbols:
            raise CrockfordDecodeError("missing check symbol")
        position, check = symbols.pop()
        if check not in _CHECK_DECODE_MAP:
            raise CrockfordDecodeError(
                f"invalid check symbol {text[position]!r} at position {position}"
            )
    for position, symbol in symbols:
        if symbol not in _DECODE_MAP:
            raise CrockfordDecodeError(
                f"invalid character {text[position]!r} at position {position}"
            )
    return "".join(symbol for _, symbol in symbols), check


def _verify_check(value: int, check: str) -> None:
    expected = value % CHECK_MODULUS
    if _CHECK_DECODE_MAP[check] != expected:
        raise CrockfordDecodeError(
            f"check symbol mismatch: expected {CHECK_ALPHABET[expected]!r}, got {check!r}"
        )
