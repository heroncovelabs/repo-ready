"""Standard American Soundex encoder for ASCII alphabetic words."""

from __future__ import annotations

from collections.abc import Iterable

_CODES: dict[str, str] = {
    **dict.fromkeys("BFPV", "1"),
    **dict.fromkeys("CGJKQSXZ", "2"),
    **dict.fromkeys("DT", "3"),
    "L": "4",
    **dict.fromkeys("MN", "5"),
    "R": "6",
}
_SKIP = frozenset("HW")  # do not separate letters with equal codes
_ASCII_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def soundex(word: str) -> str:
    """Return the 4-character American Soundex code of ``word``.

    Raises TypeError for non-str input and ValueError for empty strings or
    strings containing anything other than ASCII letters.
    """
    if not isinstance(word, str):
        raise TypeError("word must be a str")
    if not word:
        raise ValueError("word must not be empty")
    if any(ch not in _ASCII_LETTERS for ch in word):
        raise ValueError("word must contain only ASCII letters")
    text = word.upper()
    result = [text[0]]
    prev = _CODES.get(text[0], "")
    for ch in text[1:]:
        code = _CODES.get(ch, "")
        if code:
            if code != prev:
                result.append(code)
                if len(result) == 4:
                    break
            prev = code
        elif ch not in _SKIP:
            prev = ""  # vowels (and Y) separate duplicate codes
    return "".join(result).ljust(4, "0")


def soundex_many(words: Iterable[str]) -> list[str]:
    """Encode each word in order; the first invalid word raises."""
    return [soundex(w) for w in words]


def same_sound(a: str, b: str) -> bool:
    """Return True when both words share the same Soundex code."""
    return soundex(a) == soundex(b)
