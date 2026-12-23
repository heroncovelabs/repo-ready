"""Encode and decode non-negative integers with Crockford's Base32.

The alphabet is ``0123456789ABCDEFGHJKMNPQRSTVWXYZ``.  Encoding always emits
upper-case symbols without hyphens or leading zeros (zero encodes as ``"0"``).

Decoding follows Crockford's specification:

* input is case-insensitive;
* ``I`` and ``L`` read as ``1``, and ``O`` reads as ``0``;
* hyphens are ignored, and leading zeros are accepted;
* every other character, including whitespace and ``U``, is rejected.

The optional check symbol is the value modulo 37.  It extends the alphabet with
``*``, ``~``, ``$``, ``=`` and ``U`` (values 32 to 36), which are valid only in
the final (check) position.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

__all__ = ["ALPHABET", "CHECK_ALPHABET", "decode", "encode"]

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CHECK_ALPHABET = ALPHABET + "*~$=U"


def _decode_table(symbols: str) -> dict[str, int]:
    """Map each accepted character (both cases and aliases) to its value."""
    # Built explicitly: str.upper() would also accept non-ASCII look-alikes.
    table: dict[str, int] = {}
    for value, symbol in enumerate(symbols):
        table[symbol] = value
        table[symbol.lower()] = value
    for alias, digit in (("I", 1), ("L", 1), ("O", 0)):
        table[alias] = digit
        table[alias.lower()] = digit
    return table


_DATA_VALUES = _decode_table(ALPHABET)
_CHECK_VALUES = _decode_table(CHECK_ALPHABET)


def encode(value: int, *, checksum: bool = False) -> str:
    """Return the Crockford Base32 form of ``value``.

    With ``checksum=True`` the check symbol is appended.

    Raises:
        TypeError: if ``value`` is not an ``int`` (``bool`` is rejected).
        ValueError: if ``value`` is negative.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"value must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError("value must be non-negative")

    symbols: list[str] = []
    remaining = value
    while True:
        remaining, digit = divmod(remaining, len(ALPHABET))
        symbols.append(ALPHABET[digit])
        if remaining == 0:
            break

    encoded = "".join(reversed(symbols))
    if checksum:
        encoded += CHECK_ALPHABET[value % len(CHECK_ALPHABET)]
    return encoded


def decode(text: str, *, checksum: bool = False) -> int:
    """Return the integer represented by the Crockford Base32 string ``text``.

    With ``checksum=True`` the last non-hyphen character is treated as the check
    symbol and verified.

    Raises:
        TypeError: if ``text`` is not a ``str``.
        ValueError: if there are no data symbols, a character is invalid for its
            position, or the check symbol does not match.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")

    chars = [(index, char) for index, char in enumerate(text) if char != "-"]
    check: tuple[int, str] | None = None
    if checksum and chars:
        check = chars.pop()
    if not chars:
        raise ValueError("text contains no data symbols")

    value = 0
    for index, char in chars:
        digit = _DATA_VALUES.get(char)
        if digit is None:
            raise ValueError(f"invalid character {char!r} at index {index}")
        value = value * len(ALPHABET) + digit

    if check is not None:
        index, char = check
        expected = _CHECK_VALUES.get(char)
        if expected is None:
            raise ValueError(f"invalid check symbol {char!r} at index {index}")
        if value % len(CHECK_ALPHABET) != expected:
            raise ValueError(f"check symbol mismatch at index {index}")

    return value
