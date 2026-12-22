"""Standard American Soundex encoding for ASCII alphabetic words.

The encoding keeps the first letter, maps the remaining consonants to digits,
collapses adjacent letters with the same digit (also across ``H`` and ``W``,
but not across vowels), and pads or truncates the result to four characters.
"""

from __future__ import annotations

SOUNDEX_LENGTH = 4

_DIGITS: dict[str, str] = {
    **dict.fromkeys("BFPV", "1"),
    **dict.fromkeys("CGJKQSXZ", "2"),
    **dict.fromkeys("DT", "3"),
    "L": "4",
    **dict.fromkeys("MN", "5"),
    "R": "6",
}

# Letters that do not break a run of identical digits.
_TRANSPARENT = frozenset("HW")


def _validate_word(word: object) -> str:
    if not isinstance(word, str):
        raise TypeError(f"word must be a str, got {type(word).__name__}")
    if not word:
        raise ValueError("word must not be empty")
    if not (word.isascii() and word.isalpha()):
        raise ValueError(f"word must contain only ASCII letters: {word!r}")
    return word.upper()


def soundex(word: str) -> str:
    """Return the 4-character American Soundex code for ``word``.

    Matching is case-insensitive. Raises ``TypeError`` for non-string input
    and ``ValueError`` for empty strings or any non-ASCII-letter character.
    """
    letters = _validate_word(word)
    first = letters[0]
    code = [first]
    previous = _DIGITS.get(first, "")
    for letter in letters[1:]:
        if letter in _TRANSPARENT:
            continue
        digit = _DIGITS.get(letter, "")
        if digit and digit != previous:
            code.append(digit)
            if len(code) == SOUNDEX_LENGTH:
                break
        previous = digit
    return "".join(code).ljust(SOUNDEX_LENGTH, "0")
