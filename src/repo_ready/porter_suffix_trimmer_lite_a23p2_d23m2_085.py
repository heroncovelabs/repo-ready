"""Deterministic English plural/inflectional suffix trimmer (Porter step 1a/1b subset).

Rules, applied to the lowercased word in order:

1a. ``sses`` -> ``ss``; ``ies`` -> ``i``; ``ss`` -> ``ss``; trailing ``s`` removed.
1b. ``eed`` -> ``ee`` when the stem has measure > 0; otherwise ``ed``/``ing``
    is removed when the remaining stem contains a vowel. After removal:
    ``at``/``bl``/``iz`` gain ``e``; a double consonant (not l, s, z) is
    reduced to one; a measure-1 stem ending consonant-vowel-consonant
    (last not w, x, y) gains ``e``.

Input must be a ``str`` of ASCII letters only (``TypeError`` / ``ValueError`` otherwise).
"""

from __future__ import annotations

from typing import Iterable, List

__all__ = ["trim_suffix", "trim_words", "measure"]


def _is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def measure(stem: str) -> int:
    """Return the number of vowel-consonant sequences in ``stem``."""
    count = 0
    prev_vowel = False
    for i in range(len(stem)):
        cons = _is_consonant(stem, i)
        if cons and prev_vowel:
            count += 1
        prev_vowel = not cons
    return count


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _double_consonant(stem: str) -> bool:
    return len(stem) >= 2 and stem[-1] == stem[-2] and _is_consonant(stem, len(stem) - 1)


def _cvc(stem: str) -> bool:
    n = len(stem)
    return (
        n >= 3
        and _is_consonant(stem, n - 3)
        and not _is_consonant(stem, n - 2)
        and _is_consonant(stem, n - 1)
        and stem[-1] not in "wxy"
    )


def _step_1a(word: str) -> str:
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies"):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s"):
        return word[:-1]
    return word


def _step_1b(word: str) -> str:
    if word.endswith("eed"):
        stem = word[:-3]
        return word[:-1] if measure(stem) > 0 else word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if not _has_vowel(stem):
                return word
            if stem.endswith(("at", "bl", "iz")):
                return stem + "e"
            if _double_consonant(stem) and stem[-1] not in "lsz":
                return stem[:-1]
            if measure(stem) == 1 and _cvc(stem):
                return stem + "e"
            return stem
    return word


def trim_suffix(word: str) -> str:
    """Normalize one word; deterministic and case-insensitive (output lowercase)."""
    if not isinstance(word, str):
        raise TypeError("word must be a str")
    if not word:
        raise ValueError("word must not be empty")
    if not (word.isascii() and word.isalpha()):
        raise ValueError(f"word must contain only ASCII letters: {word!r}")
    return _step_1b(_step_1a(word.lower()))


def trim_words(words: Iterable[str]) -> List[str]:
    """Normalize each word in order; a bare ``str`` is rejected."""
    if isinstance(words, (str, bytes)):
        raise TypeError("words must be an iterable of str, not a single string")
    return [trim_suffix(w) for w in words]
