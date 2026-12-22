"""Crockford Base32 encoding and decoding.

Supports integers and bytes, case-insensitive decoding, the optional check
symbol (value modulo 37, using ``*~$=U`` for 32..36) and strict rejection of
invalid characters.  Decoding accepts the Crockford aliases ``I``/``L`` for
``1`` and ``O`` for ``0``; everything else outside the alphabet (including
hyphens, whitespace and empty input) raises :class:`CrockfordError`.
"""

from __future__ import annotations

__all__ = [
    "ALPHABET",
    "CHECK_ALPHABET",
    "CrockfordError",
    "decode_bytes",
    "decode_int",
    "encode_bytes",
    "encode_int",
]

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CHECK_ALPHABET = ALPHABET + "*~$=U"
_ALIASES = {"I": "1", "L": "1", "O": "0"}
_DECODE = {c: i for i, c in enumerate(CHECK_ALPHABET)}


class CrockfordError(ValueError):
    """Raised for invalid input to the Crockford Base32 codec."""


def _check_symbol(value: int) -> str:
    return CHECK_ALPHABET[value % 37]


def _to_digits(value: int) -> str:
    if value == 0:
        return ALPHABET[0]
    out = []
    while value:
        value, rem = divmod(value, 32)
        out.append(ALPHABET[rem])
    return "".join(reversed(out))


def _normalize(text: str, allow_check: bool) -> list[int]:
    if not isinstance(text, str):
        raise CrockfordError("text must be a str")
    if not text:
        raise CrockfordError("empty input")
    values: list[int] = []
    last = len(text) - 1
    for pos, ch in enumerate(text.upper()):
        ch = _ALIASES.get(ch, ch)
        val = _DECODE.get(ch)
        if val is None or (val >= 32 and not (allow_check and pos == last)):
            raise CrockfordError(f"invalid character {text[pos]!r} at position {pos}")
        values.append(val)
    return values


def _decode_digits(text: str, with_check: bool) -> int:
    values = _normalize(text, with_check)
    check = None
    if with_check:
        if len(values) < 2:
            raise CrockfordError("input too short to contain a check symbol")
        check = values.pop()
    number = 0
    for v in values:
        if v >= 32:
            raise CrockfordError("check symbol not allowed here")
        number = number * 32 + v
    if check is not None and number % 37 != check:
        raise CrockfordError("check symbol mismatch")
    return number


def encode_int(value: int, with_check: bool = False) -> str:
    """Encode a non-negative integer, optionally appending a check symbol."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise CrockfordError("value must be an int")
    if value < 0:
        raise CrockfordError("value must be non-negative")
    text = _to_digits(value)
    return text + _check_symbol(value) if with_check else text


def decode_int(text: str, with_check: bool = False) -> int:
    """Decode text to an integer; verify and strip the check symbol if asked."""
    return _decode_digits(text, with_check)


def encode_bytes(data: bytes, with_check: bool = False) -> str:
    """Encode bytes (5 bits per symbol, zero-padded, no padding characters).

    The optional check symbol is the big-endian integer value of ``data``
    modulo 37.  Empty data encodes to the empty string (no check allowed).
    """
    if not isinstance(data, (bytes, bytearray)):
        raise CrockfordError("data must be bytes")
    if not data:
        if with_check:
            raise CrockfordError("cannot add a check symbol to empty data")
        return ""
    bits = len(data) * 8
    ndigits = -(-bits // 5)
    number = int.from_bytes(data, "big") << (ndigits * 5 - bits)
    chars = []
    for _ in range(ndigits):
        number, rem = divmod(number, 32)
        chars.append(ALPHABET[rem])
    text = "".join(reversed(chars))
    if with_check:
        text += _check_symbol(int.from_bytes(data, "big"))
    return text


def decode_bytes(text: str, with_check: bool = False) -> bytes:
    """Inverse of :func:`encode_bytes`; padding bits must be zero."""
    if isinstance(text, str) and text == "" and not with_check:
        return b""
    values = _normalize(text, with_check)
    check = None
    if with_check:
        if len(values) < 2:
            raise CrockfordError("input too short to contain a check symbol")
        check = values.pop()
    if any(v >= 32 for v in values):
        raise CrockfordError("check symbol not allowed here")
    bits = len(values) * 5
    nbytes = bits // 8
    pad = bits - nbytes * 8
    if nbytes == 0:
        raise CrockfordError("input too short to hold a byte")
    number = 0
    for v in values:
        number = number * 32 + v
    if number & ((1 << pad) - 1):
        raise CrockfordError("non-zero padding bits")
    number >>= pad
    if check is not None and number % 37 != check:
        raise CrockfordError("check symbol mismatch")
    return number.to_bytes(nbytes, "big")
