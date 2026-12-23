"""Trim English plural and inflectional suffixes with a fixed, documented rule set.

``trim_suffix(word)`` returns the normalized form of one English word and
``trim_suffixes(words)`` applies it to an iterable of words.  The result is a
pure function of the input: nothing is read from disk, no locale or clock is
consulted and no randomness is involved.

Input
-----
A ``str``.  Surrounding whitespace is stripped and the word is case-folded to
lower case.  After that it must consist only of ASCII letters ``a``-``z``.

Rules
-----
Plural step (applied first, at most one rule fires):

1. ``sses`` -> ``ss``                       (caresses -> caress)
2. ``ies`` -> ``i`` when the word has at least 4 letters   (ponies -> poni)
3. words ending in ``ss``, ``us`` or ``is`` are unchanged  (class, status, analysis)
4. a final ``s`` is removed when the word has more than 3 letters  (cats -> cat)

Inflectional step (applied to the output of the plural step):

5. ``eed`` -> ``ee`` when the stem before ``eed`` contains a vowel (agreed -> agree);
   otherwise the word is unchanged (feed stays feed).
6. ``ed`` or ``ing`` is removed when the stem has at least 2 letters and
   contains a vowel (walked -> walk, walking -> walk); otherwise the word is
   unchanged (bed, sing, string stay as they are).

A vowel is one of ``a e i o u``, or ``y`` when it is not the first letter of
the stem.  No other fix-up (such as undoubling ``hopp``) is applied.

Errors
------
``TypeError`` when a word is not a string or ``words`` is a bare string or not
iterable.  ``ValueError`` when a word is blank after stripping or contains a
character outside ``a``-``z``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

__all__ = ["trim_suffix", "trim_suffixes"]

_WORD = re.compile(r"[a-z]+")
_VOWELS = frozenset("aeiou")


def trim_suffix(word: str) -> str:
    """Return ``word`` with plural and inflectional suffixes normalized.

    Raises ``TypeError`` for a non-string and ``ValueError`` for a blank word
    or one with characters outside ``a``-``z``.
    """
    if not isinstance(word, str):
        raise TypeError(f"word must be a string, got {type(word).__name__}")
    cleaned = word.strip().lower()
    if not cleaned:
        raise ValueError("word must not be blank")
    if _WORD.fullmatch(cleaned) is None:
        raise ValueError("word must contain only ASCII letters a-z")
    return _inflection_step(_plural_step(cleaned))


def trim_suffixes(words: Iterable[str]) -> list[str]:
    """Return the normalized form of each word in ``words``, in order.

    Raises ``TypeError`` when ``words`` is a bare string or not iterable, and
    propagates the errors of :func:`trim_suffix` for an invalid word.
    """
    if isinstance(words, (str, bytes, bytearray)) or not isinstance(words, Iterable):
        raise TypeError("words must be an iterable of strings")
    return [trim_suffix(word) for word in words]


def _plural_step(word: str) -> str:
    """Apply the plural rules (1-4) and return the result."""
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies") and len(word) >= 4:
        return word[:-2]
    if word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("s") and len(word) > 3:
        return word[:-1]
    return word


def _inflection_step(word: str) -> str:
    """Apply the inflectional rules (5-6) and return the result."""
    if word.endswith("eed"):
        stem = word[:-3]
        return stem + "ee" if _has_vowel(stem) else word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if len(stem) >= 2 and _has_vowel(stem):
                return stem
            return word
    return word


def _has_vowel(stem: str) -> bool:
    """Return whether ``stem`` contains a vowel under the documented rule."""
    if any(letter in _VOWELS for letter in stem):
        return True
    return "y" in stem[1:]
