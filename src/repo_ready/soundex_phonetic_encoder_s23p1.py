"""Standard American Soundex encoding of ASCII alphabetic words.

Pure standard library.  :func:`soundex` returns a four-character code: the
first letter (upper-cased) followed by three digits, padded with ``0``.

Rules (standard American Soundex):

- B, F, P, V -> 1; C, G, J, K, Q, S, X, Z -> 2; D, T -> 3; L -> 4;
  M, N -> 5; R -> 6.
- A, E, I, O, U, Y carry no code and separate two equal codes.
- H and W carry no code but do not separate two equal codes.
- Adjacent letters with the same code collapse into one digit, including the
  code of the first letter.
- Only the first letter is kept as a letter; digits beyond three are dropped.

Inputs must be non-empty strings made only of ASCII letters; anything else
raises :class:`ValueError`.
"""

from __future__ import annotations

__all__ = ["soundex", "soundex_many"]

_CODES: dict[str, str] = {
    **dict.fromkeys("BFPV", "1"),
    **dict.fromkeys("CGJKQSXZ", "2"),
    **dict.fromkeys("DT", "3"),
    "L": "4",
    **dict.fromkeys("MN", "5"),
    "R": "6",
}

_SEPARATORS = frozenset("AEIOUY")
_TRANSPARENT = frozenset("HW")
_ASCII_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

CODE_LENGTH = 4


def _validate(word: object) -> str:
    if not isinstance(word, str):
        raise ValueError(f"word must be a string, got {word!r}")
    if not word:
        raise ValueError("word must not be empty")
    bad = [ch for ch in word if ch not in _ASCII_LETTERS]
    if bad:
        raise ValueError(f"word must contain only ASCII letters, got {word!r}")
    return word.upper()


def soundex(word: str) -> str:
    """Return the four-character American Soundex code of ``word``.

    Raises :class:`ValueError` when ``word`` is not a non-empty string made
    only of ASCII letters.
    """
    text = _validate(word)
    first = text[0]
    digits: list[str] = []
    previous = _CODES.get(first)
    for ch in text[1:]:
        if ch in _TRANSPARENT:
            continue
        code = _CODES.get(ch)
        if code is None:
            # Vowels and Y: no code, and they separate equal neighbours.
            previous = None
            continue
        if code != previous:
            digits.append(code)
        previous = code
        if len(digits) == CODE_LENGTH - 1:
            break
    return (first + "".join(digits)).ljust(CODE_LENGTH, "0")


def soundex_many(words: list[str] | tuple[str, ...]) -> list[str]:
    """Return the Soundex code of each word, in input order.

    Raises :class:`ValueError` if any word is invalid.
    """
    return [soundex(word) for word in words]
