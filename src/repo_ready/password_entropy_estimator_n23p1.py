"""Character-class pool size and Shannon entropy estimates for password strings.

``character_pool_size`` sums the sizes of the character classes a string draws
from: ASCII lowercase (26), ASCII uppercase (26), ASCII digits (10) and ASCII
symbols, meaning punctuation plus the space character (33).  Every distinct
character outside those classes (non-ASCII letters, tabs, emoji, ...) adds one
to the pool.

``shannon_entropy_bits`` measures the observed per-character Shannon entropy
of the string, and ``estimate_entropy`` bundles both measures together with
their whole-string totals.

Empty and whitespace-only strings are rejected with ``ValueError``, and
non-string inputs with ``TypeError``.  Results depend only on the input, so
identical strings always yield identical estimates.  Only the standard library
is used.
"""

from __future__ import annotations

import math
import string
from collections import Counter
from dataclasses import dataclass

__all__ = [
    "DIGIT_POOL",
    "LOWERCASE_POOL",
    "SYMBOL_POOL",
    "UPPERCASE_POOL",
    "EntropyEstimate",
    "character_pool_size",
    "estimate_entropy",
    "shannon_entropy_bits",
]

LOWERCASE_POOL = len(string.ascii_lowercase)
UPPERCASE_POOL = len(string.ascii_uppercase)
DIGIT_POOL = len(string.digits)
_SYMBOLS = frozenset(string.punctuation + " ")
SYMBOL_POOL = len(_SYMBOLS)

_LOWERCASE = frozenset(string.ascii_lowercase)
_UPPERCASE = frozenset(string.ascii_uppercase)
_DIGITS = frozenset(string.digits)


@dataclass(frozen=True)
class EntropyEstimate:
    """Entropy measures for a single string."""

    length: int
    pool_size: int
    pool_bits: float
    shannon_bits_per_char: float
    shannon_bits_total: float


def _validate(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("text must not be empty or whitespace-only")
    return text


def character_pool_size(text: str) -> int:
    """Return the size of the character pool that ``text`` draws from."""
    chars = set(_validate(text))
    pool = 0
    for class_chars, class_size in (
        (_LOWERCASE, LOWERCASE_POOL),
        (_UPPERCASE, UPPERCASE_POOL),
        (_DIGITS, DIGIT_POOL),
        (_SYMBOLS, SYMBOL_POOL),
    ):
        if chars & class_chars:
            pool += class_size
    others = chars - _LOWERCASE - _UPPERCASE - _DIGITS - _SYMBOLS
    return pool + len(others)


def shannon_entropy_bits(text: str) -> float:
    """Return the Shannon entropy of ``text`` in bits per character."""
    counts = Counter(_validate(text))
    length = len(text)
    entropy = 0.0
    for count in sorted(counts.values()):
        probability = count / length
        entropy -= probability * math.log2(probability)
    # A single repeated character yields -0.0; normalise it to 0.0.
    return entropy + 0.0


def estimate_entropy(text: str) -> EntropyEstimate:
    """Return the pool-based and Shannon entropy estimates for ``text``."""
    pool_size = character_pool_size(text)
    bits_per_char = shannon_entropy_bits(text)
    length = len(text)
    return EntropyEstimate(
        length=length,
        pool_size=pool_size,
        pool_bits=length * math.log2(pool_size),
        shannon_bits_per_char=bits_per_char,
        shannon_bits_total=length * bits_per_char,
    )
