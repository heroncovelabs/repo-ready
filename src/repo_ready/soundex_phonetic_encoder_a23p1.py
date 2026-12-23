"""Compute standard American Soundex codes for ASCII alphabetic words.

Pure standard library. ``soundex`` returns a four-character code: the first
letter of the word (upper-cased) followed by up to three digits, zero-padded
on the right.

Rules (standard American Soundex):

- Letters map to digits: B F P V -> 1; C G J K Q S X Z -> 2; D T -> 3;
  L -> 4; M N -> 5; R -> 6.
- A, E, I, O, U, Y map to no digit and separate identical adjacent codes.
- H and W map to no digit and do *not* separate identical adjacent codes.
- Adjacent letters with the same digit are coded once.
- The first letter's digit counts as the preceding code, so a following
  letter with the same digit is not repeated.

Invalid input is rejected explicitly: non-``str`` values raise ``TypeError``;
empty strings and strings containing anything other than ASCII letters raise
``ValueError``.
"""

from __future__ import annotations

__all__ = ["soundex"]

_SOUNDEX_LENGTH = 4

_LETTER_GROUPS: tuple[tuple[str, str], ...] = (
    ("BFPV", "1"),
    ("CGJKQSXZ", "2"),
    ("DT", "3"),
    ("L", "4"),
    ("MN", "5"),
    ("R", "6"),
    ("AEIOUYHW", "0"),
)

_LETTER_TO_DIGIT: dict[str, str] = {
    letter: digit for letters, digit in _LETTER_GROUPS for letter in letters
}


def soundex(word: str) -> str:
    """Return the four-character standard American Soundex code for ``word``.

    Case-insensitive. The result is always exactly four characters: a letter
    followed by three digits, padded with ``"0"`` when the word is short.

    Raises:
        TypeError: if ``word`` is not a ``str``.
        ValueError: if ``word`` is empty or contains a non-ASCII-letter
            character (digits, whitespace, punctuation, non-ASCII letters).
    """
    if not isinstance(word, str):
        raise TypeError(f"soundex() expects str, got {type(word).__name__}")
    if not word or not (word.isascii() and word.isalpha()):
        raise ValueError(f"soundex() expects a non-empty ASCII alphabetic word, got {word!r}")

    letters = word.upper()
    first = letters[0]
    previous = _LETTER_TO_DIGIT[first]
    digits: list[str] = []

    for letter in letters[1:]:
        if letter in "HW":
            # H and W are transparent: they neither code nor separate repeats.
            continue
        digit = _LETTER_TO_DIGIT[letter]
        if digit != "0" and digit != previous:
            digits.append(digit)
        previous = digit
        if len(digits) == _SOUNDEX_LENGTH - 1:
            break

    return (first + "".join(digits) + "0" * _SOUNDEX_LENGTH)[:_SOUNDEX_LENGTH]
