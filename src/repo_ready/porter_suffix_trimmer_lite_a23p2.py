"""Trim English plural and inflectional suffixes (Porter algorithm, step 1).

Pure standard library. This is a "lite" trimmer: it applies only steps 1a, 1b
and 1c of M. F. Porter, "An algorithm for suffix stripping" (1980). Derivational
suffixes (steps 2-5) are left alone, so the result is a stem that need not be a
dictionary word (``ponies`` -> ``poni``, ``happy`` -> ``happi``).

Definitions:

- A vowel is ``a``, ``e``, ``i``, ``o``, ``u``, or a ``y`` that follows a
  consonant. Every other letter is a consonant.
- The measure ``m`` of a stem is the number of vowel-run/consonant-run pairs
  in it (``tr`` -> 0, ``trouble`` -> 1, ``private`` -> 2).

Rules, applied in order. Within a step only the longest matching suffix is
considered, even when its condition then fails.

Step 1a (plurals):

- ``sses`` -> ``ss``
- ``ies`` -> ``i``
- ``ss`` -> ``ss``
- ``s`` -> removed

Step 1b (past tense and gerunds):

- ``eed`` -> ``ee`` if the stem has ``m > 0``
- ``ed`` -> removed if the stem contains a vowel
- ``ing`` -> removed if the stem contains a vowel

When ``ed`` or ``ing`` was removed, the first matching cleanup applies:

- ``at``, ``bl``, ``iz`` -> append ``e``
- double consonant other than ``l``, ``s``, ``z`` -> drop the last letter
- ``m == 1`` and ending consonant-vowel-consonant, where the final consonant
  is not ``w``, ``x`` or ``y`` -> append ``e``

Step 1c:

- ``y`` -> ``i`` if the stem contains a vowel

Input handling: words made only of ASCII letters are lowercased. Words of one
or two letters are then returned without trimming. Any other string (empty, or
containing digits, punctuation, whitespace or non-ASCII characters) is returned
unchanged. Non-strings raise ``TypeError``.
"""

from __future__ import annotations

from typing import Iterable

__all__ = ["trim_suffix", "trim_suffixes"]


def _is_consonant(word: str, index: int) -> bool:
    if word[index] != "y":
        return word[index] not in "aeiou"
    # A run of "y"s alternates, so count back to the letter before it.
    before = index
    while before >= 0 and word[before] == "y":
        before -= 1
    # The first "y" is a consonant at the start of a word or after a vowel.
    first_is_consonant = before < 0 or word[before] in "aeiou"
    is_odd_position = (index - before) % 2 == 1
    return first_is_consonant if is_odd_position else not first_is_consonant


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _measure(stem: str) -> int:
    flags = [_is_consonant(stem, i) for i in range(len(stem))]
    return sum(1 for prev, cur in zip(flags, flags[1:]) if cur and not prev)


def _ends_double_consonant(word: str) -> bool:
    return (
        len(word) >= 2
        and word[-1] == word[-2]
        and _is_consonant(word, len(word) - 1)
    )


def _ends_cvc(word: str) -> bool:
    return (
        len(word) >= 3
        and _is_consonant(word, len(word) - 3)
        and not _is_consonant(word, len(word) - 2)
        and _is_consonant(word, len(word) - 1)
        and word[-1] not in "wxy"
    )


def _step_1a(word: str) -> str:
    if word.endswith(("sses", "ies")):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s"):
        return word[:-1]
    return word


def _step_1b(word: str) -> str:
    if word.endswith("eed"):
        return word[:-1] if _measure(word[:-3]) > 0 else word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            return _cleanup(stem) if _has_vowel(stem) else word
    return word


def _cleanup(stem: str) -> str:
    if stem.endswith(("at", "bl", "iz")):
        return stem + "e"
    if _ends_double_consonant(stem) and stem[-1] not in "lsz":
        return stem[:-1]
    if _measure(stem) == 1 and _ends_cvc(stem):
        return stem + "e"
    return stem


def _step_1c(word: str) -> str:
    if word.endswith("y") and _has_vowel(word[:-1]):
        return word[:-1] + "i"
    return word


def trim_suffix(word: str) -> str:
    """Return ``word`` with plural and inflectional suffixes normalized."""
    if not isinstance(word, str):
        raise TypeError("word must be a str")
    if not (word.isascii() and word.isalpha()):
        return word
    lowered = word.lower()
    if len(lowered) <= 2:
        return lowered
    return _step_1c(_step_1b(_step_1a(lowered)))


def trim_suffixes(words: Iterable[str]) -> list[str]:
    """Apply :func:`trim_suffix` to each word, preserving order and duplicates."""
    if isinstance(words, str):
        raise TypeError("words must be an iterable of str, not a single str")
    return [trim_suffix(word) for word in words]
