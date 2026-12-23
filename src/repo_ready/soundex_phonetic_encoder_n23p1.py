"""Compute standard American Soundex codes for ASCII alphabetic words.

Rules
-----
1. Keep the first letter (uppercased).
2. Map the remaining letters to digits::

       B F P V           -> 1
       C G J K Q S X Z   -> 2
       D T               -> 3
       L                 -> 4
       M N               -> 5
       R                 -> 6

3. Adjacent letters with the same digit collapse into one, including a
   letter that shares the first letter's digit.  ``H`` and ``W`` do not
   separate letters with the same digit; vowels (``A E I O U Y``) do.
4. Truncate or right-pad with ``0`` to exactly four characters.

Input must be a non-empty ``str`` made only of ASCII letters; anything else
raises :class:`TypeError` or :class:`ValueError`.  Only the Python standard
library is used.
"""

from __future__ import annotations

__all__ = ["soundex"]

_CODE_LENGTH = 4
_DIGITS: dict[str, str] = {
    letter: digit
    for letters, digit in (
        ("BFPV", "1"),
        ("CGJKQSXZ", "2"),
        ("DT", "3"),
        ("L", "4"),
        ("MN", "5"),
        ("R", "6"),
    )
    for letter in letters
}
_TRANSPARENT = frozenset("HW")


def _validate(word: object) -> str:
    if not isinstance(word, str):
        raise TypeError(f"word must be a str, got {type(word).__name__}")
    if not word:
        raise ValueError("word must not be empty")
    if not (word.isascii() and word.isalpha()):
        raise ValueError(f"word must contain only ASCII letters: {word!r}")
    return word.upper()


def soundex(word: str) -> str:
    """Return the four-character American Soundex code for ``word``.

    >>> soundex("Robert")
    'R163'
    >>> soundex("Ashcraft")
    'A261'
    """
    upper = _validate(word)
    first = upper[0]
    digits: list[str] = []
    previous = _DIGITS.get(first)
    for letter in upper[1:]:
        if letter in _TRANSPARENT:
            continue
        digit = _DIGITS.get(letter)
        if digit is not None and digit != previous:
            digits.append(digit)
            if len(digits) == _CODE_LENGTH - 1:
                break
        previous = digit
    return (first + "".join(digits)).ljust(_CODE_LENGTH, "0")
