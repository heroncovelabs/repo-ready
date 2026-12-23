"""Deterministic English plural/inflection suffix trimmer (Porter steps 1a/1b, lite).

Rules, applied in order to the lower-cased word (ASCII letters only):

1a (plurals): ``sses``->``ss``; ``ies``->``i``; ``ss`` unchanged;
   a trailing ``s`` is dropped when the word has a vowel before it.
1b (inflections): ``eed``->``ee`` when the stem has measure > 0;
   ``ed``/``ing`` are removed when the remaining stem contains a vowel,
   then ``at``/``bl``/``iz`` get ``e`` appended; a doubled final consonant
   (not ``l``, ``s``, ``z``) is collapsed to one letter.

Words of length <= 2 are returned unchanged.  Non-strings, empty strings and
words containing anything but ASCII letters raise ``ValueError``/``TypeError``.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = ["trim_suffix", "trim_words"]

_VOWELS = "aeiou"


def _is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _measure(stem: str) -> int:
    count = 0
    prev_vowel = False
    for i in range(len(stem)):
        vowel = not _is_consonant(stem, i)
        if prev_vowel and not vowel:
            count += 1
        prev_vowel = vowel
    return count


def _step_1a(word: str) -> str:
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies"):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s") and _has_vowel(word[:-1]):
        return word[:-1]
    return word


def _step_1b(word: str) -> str:
    if word.endswith("eed"):
        stem = word[:-3]
        return word[:-1] if _measure(stem) > 0 else word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if not _has_vowel(stem):
                return word
            if stem.endswith(("at", "bl", "iz")):
                return stem + "e"
            if (
                len(stem) >= 2
                and stem[-1] == stem[-2]
                and _is_consonant(stem, len(stem) - 1)
                and stem[-1] not in "lsz"
            ):
                return stem[:-1]
            return stem
    return word


def trim_suffix(word: str) -> str:
    """Return the trimmed form of ``word`` (lower-cased)."""
    if not isinstance(word, str):
        raise TypeError("word must be a str")
    if not word:
        raise ValueError("word must not be empty")
    if not (word.isascii() and word.isalpha()):
        raise ValueError(f"word must contain only ASCII letters: {word!r}")
    lowered = word.lower()
    if len(lowered) <= 2:
        return lowered
    return _step_1b(_step_1a(lowered))


def trim_words(words: Iterable[str]) -> list[str]:
    """Trim every word, preserving order; a bare string is rejected."""
    if isinstance(words, (str, bytes)):
        raise TypeError("words must be an iterable of str, not a single string")
    return [trim_suffix(w) for w in words]
