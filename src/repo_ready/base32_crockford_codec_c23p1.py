"""Crockford Base32 encoding and decoding of non-negative integers.

The data alphabet is ``0-9`` and ``A-Z`` without ``I``, ``L``, ``O`` and
``U``.  Encoding always yields canonical upper-case symbols.  Decoding is
case-insensitive, reads ``I`` and ``L`` as ``1`` and ``O`` as ``0``, and
ignores hyphens, as the Crockford specification describes.

An optional check symbol is the value modulo 37, written with the data
alphabet extended by ``*``, ``~``, ``$``, ``=`` and ``U``.  Those five extra
symbols are valid only in the check position.

Every other character, including whitespace and non-ASCII look-alikes, is
rejected with ``ValueError``.  Only the standard library is used.
"""

from __future__ import annotations

__all__ = [
    "ALPHABET",
    "CHECK_ALPHABET",
    "check_symbol",
    "decode",
    "encode",
]

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CHECK_ALPHABET = ALPHABET + "*~$=U"
_ALIASES = {"I": "1", "L": "1", "O": "0"}
_SEPARATOR = "-"


def _decode_table(alphabet: str) -> dict[str, int]:
    values = {symbol: value for value, symbol in enumerate(alphabet)}
    values.update({alias: values[symbol] for alias, symbol in _ALIASES.items()})
    # Lower-case keys are listed explicitly because ``str.upper`` on the input
    # would also accept non-ASCII characters such as the dotless i.
    values.update({symbol.lower(): value for symbol, value in values.items()})
    return values


_DATA_VALUES = _decode_table(ALPHABET)
_CHECK_VALUES = _decode_table(CHECK_ALPHABET)


def check_symbol(number: int) -> str:
    """Return the check symbol for ``number``."""
    _validate_number(number)
    return CHECK_ALPHABET[number % len(CHECK_ALPHABET)]


def encode(number: int, *, check: bool = False) -> str:
    """Encode a non-negative integer, optionally appending its check symbol.

    Raises ``ValueError`` when ``number`` is not a non-negative integer.
    """
    _validate_number(number)
    symbols = []
    remaining = number
    while True:
        remaining, value = divmod(remaining, len(ALPHABET))
        symbols.append(ALPHABET[value])
        if not remaining:
            break
    encoded = "".join(reversed(symbols))
    return encoded + check_symbol(number) if check else encoded


def decode(text: str, *, check: bool = False) -> int:
    """Decode ``text`` to a non-negative integer.

    With ``check=True`` the last symbol (hyphens aside) is read as a check
    symbol and verified.  Leading zeros are accepted.

    Raises ``ValueError`` when ``text`` is not a string, has no data symbols,
    contains an invalid character or fails check-symbol verification.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    symbols = [(index, char) for index, char in enumerate(text) if char != _SEPARATOR]
    check_entry = symbols.pop() if check and symbols else None
    if not symbols:
        raise ValueError("text has no data symbols")

    number = 0
    for index, char in symbols:
        number = number * len(ALPHABET) + _symbol_value(_DATA_VALUES, index, char)

    if check_entry is not None:
        index, char = check_entry
        if _symbol_value(_CHECK_VALUES, index, char) != number % len(CHECK_ALPHABET):
            raise ValueError("check symbol does not match")
    return number


def _symbol_value(values: dict[str, int], index: int, char: str) -> int:
    try:
        return values[char]
    except KeyError:
        raise ValueError(f"invalid character {char!r} at position {index}") from None


def _validate_number(number: int) -> None:
    if isinstance(number, bool) or not isinstance(number, int):
        raise ValueError("number must be an integer")
    if number < 0:
        raise ValueError("number must not be negative")
