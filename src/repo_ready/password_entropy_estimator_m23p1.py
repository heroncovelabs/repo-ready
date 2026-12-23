"""Estimate character-class pool size and entropy bits for a string.

:func:`estimate_entropy` returns an :class:`EntropyEstimate` with two
different measures, both in bits:

* ``shannon_entropy_bits``: the Shannon entropy of the string's own character
  frequencies, ``H = sum(p * log2(1 / p))`` per character, times its length.
  A string that repeats one character scores 0.
* ``pool_entropy_bits``: ``length * log2(pool_size)``, the search space if
  every character were drawn uniformly at random from the classes present.

``pool_size`` is the sum of the sizes of the classes present: ASCII lowercase
(26), uppercase (26), digits (10), symbols (ASCII punctuation and the space,
33) and ``other``.  The ``other`` class covers everything else, including
non-ASCII characters and control characters; its size of 100 is a nominal
assumption, not a count of the characters it can hold.

Neither measure detects dictionary words or patterns, so both can overstate
the strength of a human-chosen password.  Lengths count Unicode code points,
and the input is not normalized or stripped.  The input itself is never stored
in the result.
"""

from __future__ import annotations

import math
import string
from collections import Counter
from dataclasses import dataclass

# (class name, members, pool size), in reporting order.
_ASCII_CLASSES = (
    ("lowercase", frozenset(string.ascii_lowercase), 26),
    ("uppercase", frozenset(string.ascii_uppercase), 26),
    ("digits", frozenset(string.digits), 10),
    ("symbols", frozenset(string.punctuation + " "), 33),
)
_OTHER_POOL_SIZE = 100


@dataclass(frozen=True)
class EntropyEstimate:
    """Pool size and entropy figures for one string."""

    length: int
    unique_characters: int
    character_classes: tuple[str, ...]
    pool_size: int
    shannon_bits_per_character: float
    shannon_entropy_bits: float
    pool_entropy_bits: float

    def to_dict(self) -> dict[str, object]:
        return {
            "length": self.length,
            "unique_characters": self.unique_characters,
            "character_classes": list(self.character_classes),
            "pool_size": self.pool_size,
            "shannon_bits_per_character": self.shannon_bits_per_character,
            "shannon_entropy_bits": self.shannon_entropy_bits,
            "pool_entropy_bits": self.pool_entropy_bits,
        }


def estimate_entropy(text: str) -> EntropyEstimate:
    """Return the :class:`EntropyEstimate` for ``text``.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``ValueError`` if it
    is empty or contains only whitespace.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty or whitespace-only")

    counts = Counter(text)
    length = len(text)
    classes: list[str] = []
    pool_size = 0
    unclassified = set(counts)
    for name, members, size in _ASCII_CLASSES:
        if not members.isdisjoint(counts):
            classes.append(name)
            pool_size += size
            unclassified -= members
    if unclassified:
        classes.append("other")
        pool_size += _OTHER_POOL_SIZE

    # fsum is exact before rounding, so character order cannot change the result.
    bits_per_character = math.fsum(
        (count / length) * math.log2(length / count) for count in counts.values()
    )
    return EntropyEstimate(
        length=length,
        unique_characters=len(counts),
        character_classes=tuple(classes),
        pool_size=pool_size,
        shannon_bits_per_character=bits_per_character,
        shannon_entropy_bits=bits_per_character * length,
        pool_entropy_bits=length * math.log2(pool_size),
    )
