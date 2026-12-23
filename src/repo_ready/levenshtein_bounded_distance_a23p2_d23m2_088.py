"""Exact Levenshtein edit distance with an optional early cutoff.

``levenshtein_distance`` counts the minimum number of single-character
insertions, deletions and substitutions that turn one string into another.
When ``max_distance`` is given, only a diagonal band of the dynamic-programming
table is evaluated and the computation stops as soon as every value in a row
exceeds the bound; ``None`` is returned when the true distance is larger than
``max_distance``.

``levenshtein_similarity`` normalizes the distance into ``[0.0, 1.0]`` as
``1 - distance / max(len(a), len(b))``; two empty strings are identical and
score ``1.0``.

Invalid input (non-string operands, non-integer or negative bounds) raises
``TypeError`` or ``ValueError`` explicitly.  Only the standard library is used.
"""

from __future__ import annotations

__all__ = [
    "levenshtein_distance",
    "levenshtein_similarity",
]


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _require_max_distance(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"max_distance must be an int or None, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"max_distance must be non-negative, got {value}")
    return value


def levenshtein_distance(a: str, b: str, max_distance: int | None = None) -> int | None:
    """Return the Levenshtein distance between ``a`` and ``b``.

    If ``max_distance`` is given and the distance exceeds it, return ``None``
    instead.  Without a bound the exact distance is always returned.
    """
    a = _require_str("a", a)
    b = _require_str("b", b)
    limit = _require_max_distance(max_distance)

    # Iterate over the longer string so each row spans the shorter one.
    if len(a) < len(b):
        a, b = b, a
    rows, cols = len(a), len(b)
    if limit is None:
        limit = rows
    if rows - cols > limit:
        return None

    # Any value above ``limit`` is clamped to ``over`` so it stays comparable.
    over = limit + 1
    previous = [j if j <= limit else over for j in range(cols + 1)]
    for i in range(1, rows + 1):
        current = [over] * (cols + 1)
        if i <= limit:
            current[0] = i
        char = a[i - 1]
        # Cells with |i - j| > limit always exceed the bound, so skip them.
        for j in range(max(1, i - limit), min(cols, i + limit) + 1):
            cost = 0 if char == b[j - 1] else 1
            value = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            current[j] = value if value <= limit else over
        if min(current) > limit:
            return None
        previous = current

    distance = previous[cols]
    return distance if distance <= limit else None


def levenshtein_similarity(a: str, b: str) -> float:
    """Return ``1 - distance / max(len(a), len(b))`` in ``[0.0, 1.0]``."""
    a = _require_str("a", a)
    b = _require_str("b", b)
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    distance = levenshtein_distance(a, b)
    assert distance is not None  # unbounded calls always return a distance
    return 1.0 - distance / longest
