"""Estimate the strength of a password-like string from two angles.

``character_pool_size`` sums the sizes of the character classes the string
draws from: lowercase ASCII letters (26), uppercase ASCII letters (26), ASCII
digits (10) and ASCII symbols including space (33).  Characters outside ASCII
have no fixed alphabet, so each *distinct* one adds 1 to the pool.

``shannon_entropy_bits`` measures the empirical Shannon entropy of the string
itself, in bits per character, from the observed character frequencies.

``estimate_entropy`` combines both into an :class:`EntropyEstimate`.  Inputs
must be non-empty strings with at least one non-whitespace character;
anything else raises.  Only the standard library is used, and identical input
always yields identical output.
"""

from __future__ import annotations

import math
import string
from collections import Counter
from dataclasses import dataclass

__all__ = [
    "DIGIT_POOL",
    "LOWER_POOL",
    "SYMBOL_POOL",
    "UPPER_POOL",
    "EntropyEstimate",
    "character_classes",
    "character_pool_size",
    "estimate_entropy",
    "shannon_entropy_bits",
]

LOWER_POOL = 26
UPPER_POOL = 26
DIGIT_POOL = 10
SYMBOL_POOL = 33

_SYMBOLS = frozenset(string.punctuation + " ")
_CLASS_ORDER = ("lower", "upper", "digit", "symbol", "other")
_CLASS_POOLS = {
    "lower": LOWER_POOL,
    "upper": UPPER_POOL,
    "digit": DIGIT_POOL,
    "symbol": SYMBOL_POOL,
}


@dataclass(frozen=True)
class EntropyEstimate:
    """Combined pool-based and Shannon entropy figures for one string."""

    length: int
    classes: tuple[str, ...]
    pool_size: int
    pool_bits: float
    shannon_bits_per_char: float
    shannon_bits_total: float


def _validate(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not text:
        raise ValueError("text must not be empty")
    if text.isspace():
        raise ValueError("text must not be whitespace-only")
    return text


def _classify(char: str) -> str:
    if char in string.ascii_lowercase:
        return "lower"
    if char in string.ascii_uppercase:
        return "upper"
    if char in string.digits:
        return "digit"
    if char in _SYMBOLS:
        return "symbol"
    return "other"


def character_classes(text: str) -> tuple[str, ...]:
    """Return the character classes present in ``text`` in a fixed order."""
    present = {_classify(char) for char in _validate(text)}
    return tuple(name for name in _CLASS_ORDER if name in present)


def character_pool_size(text: str) -> int:
    """Return the brute-force alphabet size implied by ``text``."""
    text = _validate(text)
    present = {_classify(char) for char in text}
    pool = sum(size for name, size in _CLASS_POOLS.items() if name in present)
    pool += len({char for char in text if _classify(char) == "other"})
    return pool


def shannon_entropy_bits(text: str) -> float:
    """Return the empirical Shannon entropy of ``text`` in bits per character."""
    text = _validate(text)
    length = len(text)
    entropy = 0.0
    for count in sorted(Counter(text).values()):
        probability = count / length
        entropy -= probability * math.log2(probability)
    return entropy


def estimate_entropy(text: str) -> EntropyEstimate:
    """Return pool-based and Shannon entropy estimates for ``text``."""
    text = _validate(text)
    length = len(text)
    pool_size = character_pool_size(text)
    per_char = shannon_entropy_bits(text)
    return EntropyEstimate(
        length=length,
        classes=character_classes(text),
        pool_size=pool_size,
        pool_bits=length * math.log2(pool_size),
        shannon_bits_per_char=per_char,
        shannon_bits_total=length * per_char,
    )
