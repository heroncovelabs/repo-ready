"""Trim English plural and inflectional suffixes with a fixed rule set.

``trimInflectionalSuffix(word)`` applies the first two steps of the Porter
stemming algorithm (Porter, 1980) to one word.  Nothing is read from disk or
the network and no clock or random source is consulted, so the result depends
only on the input word.

Rules
-----
Input is one non-empty word of ASCII letters; it is lower-cased first.

Step 1a (plurals), first matching rule wins:

1. ``sses`` -> ``ss``            (``caresses`` -> ``caress``)
2. ``ies``  -> ``i``             (``ponies`` -> ``poni``)
3. ``ss``   -> unchanged         (``caress`` -> ``caress``)
4. ``s``    -> removed          (``cats`` -> ``cat``)

Step 1b (``-eed``, ``-ed``, ``-ing``):

1. ``eed`` -> ``ee`` when the stem before ``eed`` has measure > 0
   (``agreed`` -> ``agree``); otherwise the word is kept.
2. ``ed`` or ``ing`` is removed when the remaining stem contains a vowel
   (``plastered`` -> ``plaster``, ``sing`` stays ``sing``).  Then, in order:

   a. ``at``, ``bl`` or ``iz`` at the end gains ``e``
      (``conflated`` -> ``conflate``, ``troubled`` -> ``trouble``);
   b. a double consonant other than ``l``, ``s`` or ``z`` is shortened
      (``hopping`` -> ``hop``);
   c. a stem of measure 1 ending consonant-vowel-consonant, where the last
      consonant is not ``w``, ``x`` or ``y``, gains ``e``
      (``hoping`` -> ``hope``).

Letters ``a e i o u`` are vowels; ``y`` is a consonant at the start of a word
or after a vowel, and a vowel after a consonant.  The measure ``m`` of a stem
is the number of vowel-to-consonant transitions in ``[C](VC)^m[V]``.

Errors
------
``TypeError`` when ``word`` is not a string.  ``ValueError`` when ``word`` is
empty or contains anything other than ASCII letters (no spaces, digits,
punctuation or non-ASCII letters).  The result may be empty only for ``"s"``.
"""

from __future__ import annotations

__all__ = ["trimInflectionalSuffix", "trim_inflectional_suffix"]

_VOWELS = frozenset("aeiou")


def _consonant_flags(word: str) -> list[bool]:
    """Return, for each letter of ``word``, whether it is a consonant."""
    flags: list[bool] = []
    for index, letter in enumerate(word):
        if letter in _VOWELS:
            flags.append(False)
        elif letter == "y":
            flags.append(index == 0 or not flags[index - 1])
        else:
            flags.append(True)
    return flags


def _measure(stem: str) -> int:
    """Return the number of vowel-to-consonant transitions in ``stem``."""
    count = 0
    in_vowel_run = False
    for is_consonant in _consonant_flags(stem):
        if is_consonant:
            if in_vowel_run:
                count += 1
            in_vowel_run = False
        else:
            in_vowel_run = True
    return count


def _has_vowel(stem: str) -> bool:
    """Return whether ``stem`` contains at least one vowel."""
    return not all(_consonant_flags(stem))


def _ends_double_consonant(word: str) -> bool:
    """Return whether ``word`` ends with two identical consonants."""
    if len(word) < 2 or word[-1] != word[-2]:
        return False
    return _consonant_flags(word)[-1]


def _ends_cvc(word: str) -> bool:
    """Return whether ``word`` ends consonant-vowel-consonant (not w, x, y)."""
    if len(word) < 3 or word[-1] in "wxy":
        return False
    return _consonant_flags(word)[-3:] == [True, False, True]


def _step_1a(word: str) -> str:
    """Apply the plural rules of Porter step 1a."""
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies"):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s"):
        return word[:-1]
    return word


def _fix_after_removal(stem: str) -> str:
    """Restore or shorten the stem after ``ed``/``ing`` was removed."""
    if stem.endswith(("at", "bl", "iz")):
        return stem + "e"
    if _ends_double_consonant(stem) and stem[-1] not in "lsz":
        return stem[:-1]
    if _measure(stem) == 1 and _ends_cvc(stem):
        return stem + "e"
    return stem


def _step_1b(word: str) -> str:
    """Apply the ``-eed``, ``-ed`` and ``-ing`` rules of Porter step 1b."""
    if word.endswith("eed"):
        return word[:-1] if _measure(word[:-3]) > 0 else word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if not _has_vowel(stem):
                return word
            return _fix_after_removal(stem)
    return word


def trimInflectionalSuffix(word: str) -> str:
    """Return ``word`` lower-cased with its plural and inflectional suffix normalized.

    Raises ``TypeError`` for a non-string and ``ValueError`` for an empty word
    or one containing anything other than ASCII letters.
    """
    if not isinstance(word, str):
        raise TypeError(f"word must be a string, got {type(word).__name__}")
    if not word:
        raise ValueError("word must not be empty")
    if not word.isascii() or not word.isalpha():
        raise ValueError("word must contain only ASCII letters")
    return _step_1b(_step_1a(word.lower()))


#: Snake-case spelling of :func:`trimInflectionalSuffix`.
trim_inflectional_suffix = trimInflectionalSuffix
