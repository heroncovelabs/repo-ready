"""Estimate character-class pool size and Shannon entropy for a string.

Two figures are offered for a non-blank ``str``:

- :func:`character_pool_size` sums the sizes of the character classes the
  string draws from: lowercase ASCII letters (26), uppercase ASCII letters
  (26), ASCII digits (10) and symbols (``string.punctuation`` plus the space,
  33).  A class counts only when at least one of its characters occurs.
- :func:`shannon_entropy_bits` returns ``len(text) * H``, where ``H`` is the
  Shannon entropy in bits per character of the observed character distribution.

:func:`estimate_entropy` bundles both figures together with the brute-force
bound ``length * log2(pool_size)``.

Inputs that are not ``str`` raise :class:`TypeError`.  Empty or
whitespace-only strings and strings containing characters outside the classes
above (non-ASCII or control characters) raise :class:`ValueError`.  Only the
Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import math
import string
from collections import Counter
from dataclasses import dataclass

__all__ = [
    "CLASS_SIZES",
    "EntropyEstimate",
    "character_pool_size",
    "estimate_entropy",
    "shannon_entropy_bits",
]

_LOWERCASE = frozenset(string.ascii_lowercase)
_UPPERCASE = frozenset(string.ascii_uppercase)
_DIGITS = frozenset(string.digits)
_SYMBOLS = frozenset(string.punctuation + " ")

CLASS_SIZES: dict[str, int] = {
    "lowercase": 26,
    "uppercase": 26,
    "digits": 10,
    "symbols": 33,
}


@dataclass(frozen=True)
class EntropyEstimate:
    """Entropy figures for one string.

    ``brute_force_bits`` is ``length * log2(pool_size)``; ``shannon_bits`` is
    ``length * H`` with ``H`` the Shannon entropy per character.
    """

    length: int
    pool_size: int
    shannon_bits_per_char: float
    shannon_bits: float
    brute_force_bits: float


def _validate(text: object) -> str:
    """Return ``text`` if it is a usable string, otherwise raise."""
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("text must not be empty or whitespace-only")
    for char in text:
        if char not in _LOWERCASE | _UPPERCASE | _DIGITS | _SYMBOLS:
            raise ValueError(f"unsupported character: {char!r}")
    return text


def character_pool_size(text: str) -> int:
    """Return the summed size of the character classes present in ``text``.

    Raises:
        TypeError: ``text`` is not a ``str``.
        ValueError: ``text`` is empty, whitespace-only, or contains an
            unsupported character.
    """
    checked = _validate(text)
    chars = set(checked)
    pool = 0
    if chars & _LOWERCASE:
        pool += CLASS_SIZES["lowercase"]
    if chars & _UPPERCASE:
        pool += CLASS_SIZES["uppercase"]
    if chars & _DIGITS:
        pool += CLASS_SIZES["digits"]
    if chars & _SYMBOLS:
        pool += CLASS_SIZES["symbols"]
    return pool


def _shannon_entropy_per_char(checked: str) -> float:
    """Return the Shannon entropy in bits per character of ``checked``."""
    total = len(checked)
    entropy = 0.0
    for count in Counter(checked).values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def shannon_entropy_bits(text: str) -> float:
    """Return ``len(text)`` times the Shannon entropy per character, in bits.

    A string made of one repeated character yields ``0.0``.

    Raises:
        TypeError: ``text`` is not a ``str``.
        ValueError: ``text`` is empty, whitespace-only, or contains an
            unsupported character.
    """
    checked = _validate(text)
    per_char = _shannon_entropy_per_char(checked)
    return len(checked) * per_char if per_char > 0.0 else 0.0


def estimate_entropy(text: str) -> EntropyEstimate:
    """Return all entropy figures for ``text``.

    Raises:
        TypeError: ``text`` is not a ``str``.
        ValueError: ``text`` is empty, whitespace-only, or contains an
            unsupported character.
    """
    checked = _validate(text)
    pool = character_pool_size(checked)
    per_char = _shannon_entropy_per_char(checked)
    length = len(checked)
    return EntropyEstimate(
        length=length,
        pool_size=pool,
        shannon_bits_per_char=per_char if per_char > 0.0 else 0.0,
        shannon_bits=length * per_char if per_char > 0.0 else 0.0,
        brute_force_bits=length * math.log2(pool),
    )
