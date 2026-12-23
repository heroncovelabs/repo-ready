"""Standard American Soundex encoding for ASCII alphabetic words.

Rules implemented (as used by the U.S. National Archives):

1. Keep the first letter, upper-cased.
2. Map the remaining consonants to digits; vowels (A, E, I, O, U, Y) are dropped.
3. Adjacent letters with the same digit collapse to one digit, including the
   first letter's own digit.
4. ``H`` and ``W`` do not separate letters: same-digit letters on either side
   of them still collapse. Vowels do separate them.
5. Pad with zeros or truncate to exactly four characters.
"""

from __future__ import annotations

__all__ = ["SOUNDEX_LENGTH", "soundex"]

SOUNDEX_LENGTH = 4

_CODES: dict[str, str] = {
    **dict.fromkeys("BFPV", "1"),
    **dict.fromkeys("CGJKQSXZ", "2"),
    **dict.fromkeys("DT", "3"),
    "L": "4",
    **dict.fromkeys("MN", "5"),
    "R": "6",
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

    Raises ``TypeError`` if ``word`` is not a string and ``ValueError`` if it
    is empty or contains anything other than ASCII letters.
    """
    letters = _validate(word)
    code = letters[0]
    previous = _CODES.get(letters[0], "")
    for letter in letters[1:]:
        if letter in _TRANSPARENT:
            continue
        digit = _CODES.get(letter, "")
        if digit and digit != previous:
            code += digit
            if len(code) == SOUNDEX_LENGTH:
                break
        previous = digit
    return code.ljust(SOUNDEX_LENGTH, "0")
