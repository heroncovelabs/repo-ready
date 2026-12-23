"""Compute standard American Soundex codes for ASCII alphabetic words.

Pure standard library.  :func:`soundex` returns a four-character code: the
first letter of the word (upper-cased) followed by three digits, padded with
``0`` when the word yields fewer digits.

Rules (standard American Soundex):

- Consonant groups: ``B F P V`` -> 1; ``C G J K Q S X Z`` -> 2;
  ``D T`` -> 3; ``L`` -> 4; ``M N`` -> 5; ``R`` -> 6.
- ``A E I O U Y`` have no code and separate equal codes.
- ``H`` and ``W`` have no code but do not separate equal codes.
- Adjacent letters with the same code are coded once.  The first letter's
  own code counts as the preceding code, so ``Pfister`` -> ``P236``.

Input must be a non-empty ``str`` made only of ASCII letters; anything else
raises :class:`TypeError` (wrong type) or :class:`ValueError` (empty or
containing non-letters).
"""

from __future__ import annotations

__all__ = ["soundex"]

_ASCII_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

_CODES = {
    **dict.fromkeys("BFPV", "1"),
    **dict.fromkeys("CGJKQSXZ", "2"),
    **dict.fromkeys("DT", "3"),
    "L": "4",
    **dict.fromkeys("MN", "5"),
    "R": "6",
}

_SEPARATORS = frozenset("AEIOUY")
_TRANSPARENT = frozenset("HW")

SOUNDEX_LENGTH = 4


def _validate(word: object) -> str:
    if not isinstance(word, str):
        raise TypeError(f"word must be a str, got {type(word).__name__}")
    if not word:
        raise ValueError("word must not be empty")
    for char in word:
        if char not in _ASCII_LETTERS:
            raise ValueError(f"word must contain only ASCII letters, got {word!r}")
    return word.upper()


def soundex(word: str) -> str:
    """Return the four-character American Soundex code of ``word``.

    Raises :class:`TypeError` when ``word`` is not a string, and
    :class:`ValueError` when it is empty or contains a non-ASCII-letter.
    """
    upper = _validate(word)
    first = upper[0]
    previous = _CODES.get(first, "")
    digits: list[str] = []
    for char in upper[1:]:
        code = _CODES.get(char, "")
        if code:
            if code != previous:
                digits.append(code)
            previous = code
        elif char in _SEPARATORS:
            previous = ""
        # H and W are transparent: they neither code nor reset ``previous``.
    body = "".join(digits)[: SOUNDEX_LENGTH - 1]
    return (first + body).ljust(SOUNDEX_LENGTH, "0")
