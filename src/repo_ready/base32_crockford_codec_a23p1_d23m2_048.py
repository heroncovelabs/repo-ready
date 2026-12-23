"""Crockford Base32 codec with case-insensitive decoding and check symbols."""

from __future__ import annotations

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CHECK_ALPHABET = ALPHABET + "*~$=U"
_ALIASES = {"I": "1", "L": "1", "O": "0"}
_VALUES = {c: i for i, c in enumerate(ALPHABET)}
_CHECK_VALUES = {c: i for i, c in enumerate(CHECK_ALPHABET)}


class CrockfordError(ValueError):
    """Raised for invalid input to the Crockford Base32 codec."""


def _normalize(text: str) -> str:
    if not isinstance(text, str):
        raise CrockfordError("text must be a str")
    upper = text.upper() if text.isascii() else text
    return "".join(_ALIASES.get(c, c) for c in upper)


def _decode_symbols(text: str) -> list[int]:
    values: list[int] = []
    for ch in _normalize(text):
        if ch not in _VALUES:
            raise CrockfordError(f"invalid character: {ch!r}")
        values.append(_VALUES[ch])
    return values


def _split_check(text: str, check: bool) -> tuple[str, str | None]:
    if not check:
        return text, None
    if not isinstance(text, str):
        raise CrockfordError("text must be a str")
    if not text:
        raise CrockfordError("missing check symbol")
    return text[:-1], text[-1]


def _verify(value: int, symbol: str) -> None:
    sym = symbol.upper() if symbol.isascii() else symbol
    sym = _ALIASES.get(sym, sym)
    if sym not in _CHECK_VALUES:
        raise CrockfordError(f"invalid check symbol: {symbol!r}")
    if _CHECK_VALUES[sym] != value % 37:
        raise CrockfordError("check symbol mismatch")


def encode_int(value: int, *, check: bool = False) -> str:
    """Encode a non-negative integer; optionally append a check symbol."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise CrockfordError("value must be an int")
    if value < 0:
        raise CrockfordError("value must be non-negative")
    digits = []
    n = value
    while True:
        n, r = divmod(n, 32)
        digits.append(ALPHABET[r])
        if n == 0:
            break
    out = "".join(reversed(digits))
    if check:
        out += CHECK_ALPHABET[value % 37]
    return out


def decode_int(text: str, *, check: bool = False) -> int:
    """Decode a Crockford Base32 integer, case-insensitively."""
    body, symbol = _split_check(text, check)
    values = _decode_symbols(body)
    if not values:
        raise CrockfordError("empty input")
    result = 0
    for v in values:
        result = result * 32 + v
    if symbol is not None:
        _verify(result, symbol)
    return result


def encode_bytes(data: bytes, *, check: bool = False) -> str:
    """Encode bytes (zero-padded to a 5-bit boundary); optional check symbol."""
    if not isinstance(data, (bytes, bytearray)):
        raise CrockfordError("data must be bytes")
    data = bytes(data)
    acc = 0
    bits = 0
    out = []
    for b in data:
        acc = (acc << 8) | b
        bits += 8
        while bits >= 5:
            bits -= 5
            out.append(ALPHABET[(acc >> bits) & 31])
        acc &= (1 << bits) - 1
    if bits:
        out.append(ALPHABET[(acc << (5 - bits)) & 31])
    text = "".join(out)
    if check:
        text += CHECK_ALPHABET[int.from_bytes(data, "big") % 37]
    return text


def decode_bytes(text: str, *, check: bool = False) -> bytes:
    """Decode text produced by encode_bytes, rejecting non-canonical padding."""
    body, symbol = _split_check(text, check)
    values = _decode_symbols(body)
    acc = 0
    bits = 0
    out = bytearray()
    for v in values:
        acc = (acc << 5) | v
        bits += 5
        if bits >= 8:
            bits -= 8
            out.append((acc >> bits) & 255)
        acc &= (1 << bits) - 1
    if acc != 0 or bits >= 5:
        raise CrockfordError("non-canonical padding")
    data = bytes(out)
    if symbol is not None:
        _verify(int.from_bytes(data, "big"), symbol)
    return data
