"""Estimate character-class pool size and Shannon entropy for strings."""

from __future__ import annotations

import math
from collections import Counter

__all__ = [
    "LOWER_POOL",
    "UPPER_POOL",
    "DIGIT_POOL",
    "SYMBOL_POOL",
    "OTHER_POOL",
    "pool_size",
    "shannon_entropy_per_char",
    "shannon_entropy_bits",
    "pool_entropy_bits",
]

LOWER_POOL = 26
UPPER_POOL = 26
DIGIT_POOL = 10
SYMBOL_POOL = 33  # printable ASCII punctuation plus space
OTHER_POOL = 128  # any non-ASCII character


def _validate(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not text.strip():
        raise ValueError("text must not be empty or whitespace-only")


def pool_size(text: str) -> int:
    """Sum of the sizes of the character classes present in ``text``."""
    _validate(text)
    lower = upper = digit = symbol = other = False
    for ch in text:
        if "a" <= ch <= "z":
            lower = True
        elif "A" <= ch <= "Z":
            upper = True
        elif "0" <= ch <= "9":
            digit = True
        elif ord(ch) < 128:
            symbol = True
        else:
            other = True
    return (
        (LOWER_POOL if lower else 0)
        + (UPPER_POOL if upper else 0)
        + (DIGIT_POOL if digit else 0)
        + (SYMBOL_POOL if symbol else 0)
        + (OTHER_POOL if other else 0)
    )


def shannon_entropy_per_char(text: str) -> float:
    """Shannon entropy in bits per character of the observed distribution."""
    _validate(text)
    n = len(text)
    h = -sum((c / n) * math.log2(c / n) for c in Counter(text).values())
    return h + 0.0  # normalise -0.0


def shannon_entropy_bits(text: str) -> float:
    """Total Shannon entropy in bits (per-character entropy times length)."""
    return shannon_entropy_per_char(text) * len(text)


def pool_entropy_bits(text: str) -> float:
    """Entropy upper bound: ``len(text) * log2(pool_size)``."""
    return len(text) * math.log2(pool_size(text))
