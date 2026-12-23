"""Deterministic English plural and inflectional suffix normalization.

``stem_word(word)`` applies the first step of the Porter stemming algorithm
(Porter, 1980), which removes plural and past/progressive inflections, and
nothing else.  ``stem_words(words)`` applies it to every item of an iterable.
The output depends only on the input: no locale, clock or random source is
consulted.

Rules
-----
The input is lower-cased first, then the rules are applied in this order.

Step 1a (plurals)
- ``sses`` -> ``ss``            (caresses -> caress)
- ``ies``  -> ``i``             (ponies -> poni)
- ``ss``   -> ``ss``            (caress stays caress)
- ``s``    -> ``""``            (cats -> cat)

Step 1b (past tense and progressive)
- ``eed`` -> ``ee`` when the stem before ``eed`` has measure > 0
  (agreed -> agree; feed stays feed because its stem ``f`` has measure 0).
  A word ending in ``eed`` never falls through to the ``ed`` rule.
- ``ed`` or ``ing`` is removed when the remaining stem contains a vowel,
  then the clean-up rules below run on that stem.

Clean-up after removing ``ed`` or ``ing``
- stem ends in ``at``, ``bl`` or ``iz``: append ``e``  (conflated -> conflate)
- stem ends in a double consonant other than ``l``, ``s`` or ``z``:
  drop the last letter  (hopping -> hop)
- measure of stem is exactly 1 and stem ends consonant-vowel-consonant
  where the last letter is not ``w``, ``x`` or ``y``: append ``e``
  (filing -> file)

Definitions
- A vowel is ``a e i o u``, or ``y`` when preceded by a consonant.
- The measure ``m`` of a stem counts vowel-run to consonant-run transitions
  in its ``[C](VC)^m[V]`` form.

Errors
------
``TypeError`` when a word is not a string.  ``ValueError`` when a word is
empty or contains anything other than ASCII letters.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = ["stem_word", "stem_words"]

_VOWELS = frozenset("aeiou")


def stem_word(word: str) -> str:
    """Return ``word`` lower-cased with the plural and inflectional rules applied.

    Raises ``TypeError`` for a non-string and ``ValueError`` for an empty
    word or one containing non-ASCII-letter characters.
    """
    if not isinstance(word, str):
        raise TypeError(f"word must be a string, got {type(word).__name__}")
    lowered = word.lower()
    if not lowered:
        raise ValueError("word must not be empty")
    if not (lowered.isascii() and lowered.isalpha()):
        raise ValueError(f"word must contain only ASCII letters: {word!r}")
    return _step_1b(_step_1a(lowered))


def stem_words(words: Iterable[str]) -> list[str]:
    """Return the stemmed form of every word in ``words``, in input order.

    Raises ``TypeError`` when ``words`` is a bare string or not iterable, and
    the same errors as :func:`stem_word` for any invalid item.
    """
    if isinstance(words, str) or not isinstance(words, Iterable):
        raise TypeError("words must be an iterable of strings")
    return [stem_word(word) for word in words]


def _step_1a(word: str) -> str:
    """Normalize plural endings."""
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
    """Normalize ``eed``, ``ed`` and ``ing`` endings."""
    if word.endswith("eed"):
        stem = word[:-3]
        return stem + "ee" if _measure(stem) > 0 else word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if any(_vowel_flags(stem)):
                return _clean_up(stem)
            return word
    return word


def _clean_up(stem: str) -> str:
    """Repair a stem left behind after removing ``ed`` or ``ing``."""
    if stem.endswith(("at", "bl", "iz")):
        return stem + "e"
    if _ends_double_consonant(stem) and stem[-1] not in "lsz":
        return stem[:-1]
    if _measure(stem) == 1 and _ends_cvc(stem):
        return stem + "e"
    return stem


def _vowel_flags(word: str) -> list[bool]:
    """Return, per letter, whether it acts as a vowel."""
    flags: list[bool] = []
    for index, letter in enumerate(word):
        if letter in _VOWELS:
            flags.append(True)
        elif letter == "y":
            flags.append(index > 0 and not flags[index - 1])
        else:
            flags.append(False)
    return flags


def _measure(stem: str) -> int:
    """Return the Porter measure ``m`` of ``stem``."""
    runs: list[bool] = []
    for flag in _vowel_flags(stem):
        if not runs or runs[-1] != flag:
            runs.append(flag)
    return sum(1 for before, after in zip(runs, runs[1:]) if before and not after)


def _ends_double_consonant(stem: str) -> bool:
    """Return True when ``stem`` ends with two identical consonants."""
    if len(stem) < 2 or stem[-1] != stem[-2]:
        return False
    return not _vowel_flags(stem)[-1]


def _ends_cvc(stem: str) -> bool:
    """Return True when ``stem`` ends consonant-vowel-consonant, last not w, x, y."""
    if len(stem) < 3 or stem[-1] in "wxy":
        return False
    return _vowel_flags(stem)[-3:] == [False, True, False]
