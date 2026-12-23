"""Crockford Base32 encoding and decoding of non-negative integers.

Follows https://www.crockford.com/base32.html:

* ``encode`` emits upper-case symbols from :data:`ALPHABET` (no ``I``, ``L``,
  ``O`` or ``U``) with no leading zeros and no hyphens.
* ``decode`` is case-insensitive, reads ``I`` and ``L`` as ``1`` and ``O`` as
  ``0``, and ignores hyphens.
* The optional check symbol is the value modulo 37, written with
  :data:`CHECK_ALPHABET` and appended as the last symbol.

Every other character, including whitespace and non-ASCII look-alikes, is
rejected.  Only the standard library is used.
"""

from __future__ import annotations

__all__ = [
    "ALPHABET",
    "CHECK_ALPHABET",
    "decode",
    "encode",
]

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
# The five extra symbols are valid only in the check position.
CHECK_ALPHABET = ALPHABET + "*~$=U"


def _decode_table(symbols: str) -> dict[str, int]:
    # An explicit table rather than ``str.upper``, which would fold some
    # non-ASCII characters (such as U+017F) onto valid ASCII symbols.
    table: dict[str, int] = {}
    for value, symbol in enumerate(symbols):
        table[symbol] = table[symbol.lower()] = value
    for aliases, digit in (("IiLl", "1"), ("Oo", "0")):
        for alias in aliases:
            table[alias] = table[digit]
    return table


_DATA_VALUES = _decode_table(ALPHABET)
_CHECK_VALUES = _decode_table(CHECK_ALPHABET)


def encode(value: int, *, check: bool = False) -> str:
    """Encode the non-negative integer ``value``.

    With ``check=True`` the check symbol is appended.  Raises ``ValueError``
    when ``value`` is not a non-negative integer (``bool`` is not accepted).
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("value must be an integer")
    if value < 0:
        raise ValueError("value must be non-negative")
    symbols = []
    remaining = value
    while True:
        remaining, digit = divmod(remaining, len(ALPHABET))
        symbols.append(ALPHABET[digit])
        if not remaining:
            break
    encoded = "".join(reversed(symbols))
    if check:
        encoded += CHECK_ALPHABET[value % len(CHECK_ALPHABET)]
    return encoded


def decode(text: str, *, check: bool = False) -> int:
    """Decode ``text`` into a non-negative integer.

    With ``check=True`` the last symbol is read as the check symbol and
    verified.  Raises ``ValueError`` when ``text`` is not a string, has no data
    symbols, contains an invalid character or fails the check.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    # Positions refer to ``text`` as given, so hyphens are skipped, not removed.
    symbols = [(index, char) for index, char in enumerate(text) if char != "-"]
    check_symbol = symbols.pop() if check and symbols else None
    if not symbols:
        raise ValueError("text contains no data symbols")

    value = 0
    for index, char in symbols:
        value = value * len(ALPHABET) + _symbol_value(_DATA_VALUES, index, char)

    if check_symbol is not None:
        expected = value % len(CHECK_ALPHABET)
        if _symbol_value(_CHECK_VALUES, *check_symbol) != expected:
            raise ValueError("check symbol does not match")
    return value


def _symbol_value(table: dict[str, int], index: int, char: str) -> int:
    try:
        return table[char]
    except KeyError:
        raise ValueError(f"invalid character {char!r} at position {index}") from None
