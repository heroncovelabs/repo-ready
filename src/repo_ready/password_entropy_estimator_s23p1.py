"""Deterministic, offline entropy estimate for password-like strings.

``estimate_password_entropy`` reports two complementary measures:

- the character-class pool: the sum of the sizes of every class present, and
  ``pool_bits = length * log2(pool_size)``;
- the Shannon entropy of the string's own character frequencies, per character
  and in total (``shannon_bits = length * shannon_bits_per_char``).

The classes are ASCII lowercase (26), ASCII uppercase (26), ASCII digits (10),
ASCII punctuation (32) and the ASCII space (1). Every other character, such as
a non-ASCII letter or a tab, belongs to the ``other`` class, whose size is the
number of distinct such characters in the string.

Neither measure detects dictionary words or patterns, so both are estimates
rather than a guarantee of password strength. Input is measured exactly as
given: it is never stripped or normalized.
"""

from __future__ import annotations

import math
import string
from collections import Counter
from dataclasses import dataclass

_CLASSES: tuple[tuple[str, frozenset[str]], ...] = (
    ("lowercase", frozenset(string.ascii_lowercase)),
    ("uppercase", frozenset(string.ascii_uppercase)),
    ("digits", frozenset(string.digits)),
    ("punctuation", frozenset(string.punctuation)),
    ("space", frozenset(" ")),
)
_OTHER_CLASS = "other"


@dataclass(frozen=True)
class EntropyEstimate:
    """Entropy measures for one string; bit values are not rounded.

    ``classes`` lists the classes present, always in the order ``lowercase``,
    ``uppercase``, ``digits``, ``punctuation``, ``space``, ``other``.
    """

    length: int
    classes: tuple[str, ...]
    pool_size: int
    pool_bits: float
    shannon_bits_per_char: float
    shannon_bits: float


def estimate_password_entropy(password: str) -> EntropyEstimate:
    """Return the pool size and entropy estimates for ``password``.

    Raises :class:`TypeError` if ``password`` is not a string and
    :class:`ValueError` if it is empty or consists only of whitespace.
    Error messages never include the input.
    """
    if not isinstance(password, str):
        raise TypeError(f"password must be a str, not {type(password).__name__}")
    if not password:
        raise ValueError("password must not be empty")
    if password.isspace():
        raise ValueError("password must not be whitespace-only")

    length = len(password)
    counts = Counter(password)
    remaining = set(counts)

    classes: list[str] = []
    pool_size = 0
    for name, members in _CLASSES:
        if remaining & members:
            classes.append(name)
            pool_size += len(members)
            remaining -= members
    if remaining:
        classes.append(_OTHER_CLASS)
        pool_size += len(remaining)

    shannon_bits = math.fsum(count * math.log2(length / count) for count in counts.values())

    return EntropyEstimate(
        length=length,
        classes=tuple(classes),
        pool_size=pool_size,
        pool_bits=length * math.log2(pool_size),
        shannon_bits_per_char=shannon_bits / length,
        shannon_bits=shannon_bits,
    )
