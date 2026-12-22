"""Deterministic English plural and inflectional suffix trimming.

A lightweight implementation of steps 1a and 1b of the Porter (1980) stemming
algorithm, which normalise plural ``-s`` forms and the ``-ed`` / ``-ing``
inflections.  The rules, applied in order, are:

Step 1a (plurals; the first matching rule wins):
    ``sses`` -> ``ss``   caresses  -> caress
    ``ies``  -> ``i``    ponies    -> poni
    ``ss``   -> ``ss``   caress    -> caress
    ``s``    -> ````     cats      -> cat

Step 1b (inflections; the first matching suffix wins):
    (m > 0) ``eed`` -> ``ee``   agreed    -> agree,  feed -> feed
    (*v*)   ``ed``  -> ````     plastered -> plaster, bled -> bled
    (*v*)   ``ing`` -> ````     motoring  -> motor,  sing -> sing

If the ``ed`` or ``ing`` rule removed a suffix, the stem is tidied up:
    ``at`` -> ``ate``, ``bl`` -> ``ble``, ``iz`` -> ``ize``
    (*d and not *l, *s, *z) -> drop one letter   hopping -> hop
    (m = 1 and *o)          -> append ``e``      filing  -> file

Conditions: ``m`` is the Porter measure of the stem, ``*v*`` means the stem
contains a vowel, ``*d`` means it ends in a double consonant and ``*o`` means
it ends consonant-vowel-consonant where the final consonant is not w, x or y.

Words of two letters or fewer are returned unchanged.  Input must be a
non-empty string of ASCII letters; it is lower-cased before trimming.
"""

from __future__ import annotations

from collections.abc import Iterable

_VOWELS = frozenset("aeiou")
_STEP_1A_RULES: tuple[tuple[str, str], ...] = (
    ("sses", "ss"),
    ("ies", "i"),
    ("ss", "ss"),
    ("s", ""),
)
_STEP_1B_REPAIRS: tuple[tuple[str, str], ...] = (
    ("at", "ate"),
    ("bl", "ble"),
    ("iz", "ize"),
)


def _is_consonant(word: str, index: int) -> bool:
    letter = word[index]
    if letter in _VOWELS:
        return False
    if letter == "y":
        return index == 0 or not _is_consonant(word, index - 1)
    return True


def measure(stem: str) -> int:
    """Return the Porter measure ``m`` of ``stem`` in ``[C](VC){m}[V]``."""
    _validate_letters(stem, allow_empty=True)
    stem = stem.lower()
    count = 0
    previous_is_vowel = False
    for index in range(len(stem)):
        is_vowel = not _is_consonant(stem, index)
        if previous_is_vowel and not is_vowel:
            count += 1
        previous_is_vowel = is_vowel
    return count


def _contains_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, index) for index in range(len(stem)))


def _ends_double_consonant(stem: str) -> bool:
    return (
        len(stem) >= 2
        and stem[-1] == stem[-2]
        and _is_consonant(stem, len(stem) - 1)
    )


def _ends_cvc(stem: str) -> bool:
    if len(stem) < 3:
        return False
    last = len(stem) - 1
    return (
        _is_consonant(stem, last - 2)
        and not _is_consonant(stem, last - 1)
        and _is_consonant(stem, last)
        and stem[last] not in "wxy"
    )


def _step_1a(word: str) -> str:
    for suffix, replacement in _STEP_1A_RULES:
        if word.endswith(suffix):
            return word[: -len(suffix)] + replacement
    return word


def _step_1b_repair(stem: str) -> str:
    for suffix, replacement in _STEP_1B_REPAIRS:
        if stem.endswith(suffix):
            return stem[: -len(suffix)] + replacement
    if _ends_double_consonant(stem) and stem[-1] not in "lsz":
        return stem[:-1]
    if measure(stem) == 1 and _ends_cvc(stem):
        return stem + "e"
    return stem


def _step_1b(word: str) -> str:
    if word.endswith("eed"):
        stem = word[:-3]
        return stem + "ee" if measure(stem) > 0 else word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            return _step_1b_repair(stem) if _contains_vowel(stem) else word
    return word


def _validate_letters(word: object, *, allow_empty: bool) -> None:
    if not isinstance(word, str):
        raise TypeError(f"word must be a str, got {type(word).__name__}")
    if not word and not allow_empty:
        raise ValueError("word must not be empty")
    if word and not (word.isascii() and word.isalpha()):
        raise ValueError(f"word must contain only ASCII letters: {word!r}")


def trim_suffix(word: str) -> str:
    """Return ``word`` lower-cased with plural and inflectional suffixes trimmed.

    Raises:
        TypeError: if ``word`` is not a string.
        ValueError: if ``word`` is empty or contains non-ASCII-letter characters.
    """
    _validate_letters(word, allow_empty=False)
    word = word.lower()
    if len(word) <= 2:
        return word
    return _step_1b(_step_1a(word))


def trim_suffixes(words: Iterable[str]) -> list[str]:
    """Apply :func:`trim_suffix` to each word, preserving input order.

    Raises:
        TypeError: if ``words`` is a bare string or any item is not a string.
        ValueError: if any word is empty or contains non-ASCII-letter characters.
    """
    if isinstance(words, str):
        raise TypeError("words must be an iterable of str, not a single str")
    return [trim_suffix(word) for word in words]
