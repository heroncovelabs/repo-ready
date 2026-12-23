"""Trim English plural and inflectional suffixes (step 1 of the Porter stemmer).

``trim_suffix(word)`` normalizes one word and ``trim_suffixes(words)`` does the
same for an iterable of words, keeping their order and duplicates.  Only the
rules below are applied, so results are stems rather than dictionary words
(``ponies`` becomes ``poni``).

Definitions
-----------
The vowels are ``a``, ``e``, ``i``, ``o``, ``u``, plus ``y`` when it follows a
consonant.  Every other letter is a consonant.  The *measure* of a stem is the
number of times a run of vowels is followed by a run of consonants.

Rules
-----
Words of one or two letters are returned unchanged.  Otherwise the steps run in
order, and within a step only the first matching suffix is considered.

1. Plurals: ``sses`` -> ``ss``; ``ies`` -> ``i``; ``ss`` is kept; ``s`` is
   removed.
2. Past tense and gerunds: ``eed`` -> ``ee`` when the measure of the preceding
   stem is above zero; otherwise ``ed`` or ``ing`` is removed when the
   preceding stem contains a vowel.
3. Repair, only after ``ed`` or ``ing`` was removed: ``at``, ``bl`` and ``iz``
   gain an ``e``; else a double consonant other than ``l``, ``s`` or ``z``
   loses one letter; else a stem of measure one ending consonant-vowel-consonant
   (the last not ``w``, ``x`` or ``y``) gains an ``e``.
4. Final ``y``: it becomes ``i`` when the preceding stem contains a vowel.

Case
----
Rules match regardless of case and the letters that are kept retain theirs.  An
added or substituted letter is upper case when the letter before it (for added
``e``) or the letter it replaces (for ``y``) is upper case.

Errors
------
``TypeError`` when a word is not a string, or when ``words`` is a bare string,
bytes or not iterable.  ``ValueError`` when a word is empty or holds anything
other than ASCII letters (including surrounding whitespace).
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = ["trim_suffix", "trim_suffixes"]


def _is_consonant(word: str, index: int) -> bool:
    letter = word[index]
    if letter in "aeiou":
        return False
    if letter == "y":
        return index == 0 or not _is_consonant(word, index - 1)
    return True


def _shape(stem: str) -> str:
    """Return ``stem`` as a string of ``c`` (consonant) and ``v`` (vowel)."""
    shape = ""
    for index, letter in enumerate(stem):
        if letter == "y":
            shape += "v" if shape.endswith("c") else "c"
        else:
            shape += "c" if _is_consonant(stem, index) else "v"
    return shape


def _measure(stem: str) -> int:
    return _shape(stem).count("vc")


def _has_vowel(stem: str) -> bool:
    return "v" in _shape(stem)


def _trim_plural(word: str) -> str:
    lower = word.lower()
    if lower.endswith(("sses", "ies")):
        return word[:-2]
    if lower.endswith("s") and not lower.endswith("ss"):
        return word[:-1]
    return word


def _with_e(stem: str) -> str:
    return stem + ("E" if stem[-1].isupper() else "e")


def _repair(stem: str) -> str:
    lower = stem.lower()
    shape = _shape(lower)
    if lower.endswith(("at", "bl", "iz")):
        return _with_e(stem)
    if len(lower) > 1 and lower[-1] == lower[-2] and shape.endswith("c"):
        return stem if lower[-1] in "lsz" else stem[:-1]
    if _measure(lower) == 1 and shape.endswith("cvc") and lower[-1] not in "wxy":
        return _with_e(stem)
    return stem


def _trim_inflection(word: str) -> str:
    lower = word.lower()
    if lower.endswith("eed"):
        return word[:-1] if _measure(lower[:-3]) > 0 else word
    for suffix in ("ed", "ing"):
        if lower.endswith(suffix):
            if _has_vowel(lower[: -len(suffix)]):
                return _repair(word[: -len(suffix)])
            return word
    return word


def _replace_final_y(word: str) -> str:
    lower = word.lower()
    if lower.endswith("y") and _has_vowel(lower[:-1]):
        return word[:-1] + ("I" if word[-1].isupper() else "i")
    return word


def trim_suffix(word: str) -> str:
    """Return ``word`` with its plural and inflectional suffixes normalized.

    Raises ``TypeError`` for a non-string and ``ValueError`` for an empty word
    or one containing anything other than ASCII letters.
    """
    if not isinstance(word, str):
        raise TypeError(f"word must be a str, not {type(word).__name__}")
    if not (word.isascii() and word.isalpha()):
        raise ValueError(f"word must be a non-empty run of ASCII letters: {word!r}")
    if len(word) <= 2:
        return word
    return _replace_final_y(_trim_inflection(_trim_plural(word)))


def trim_suffixes(words: Iterable[str]) -> list[str]:
    """Apply :func:`trim_suffix` to every word, preserving order.

    Raises ``TypeError`` when ``words`` is a bare string, bytes or not
    iterable; errors from :func:`trim_suffix` propagate.
    """
    if isinstance(words, (str, bytes, bytearray)) or not isinstance(words, Iterable):
        raise TypeError(f"words must be an iterable of str, not {type(words).__name__}")
    return [trim_suffix(word) for word in words]
