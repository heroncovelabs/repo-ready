"""Levenshtein edit distance with an optional early cutoff and a similarity score.

Pure standard library. Public API:

- ``levenshtein_distance(a, b, max_distance=None)``: exact number of
  single-character insertions, deletions and substitutions needed to turn
  ``a`` into ``b``. When ``max_distance`` is given and the true distance is
  greater than it, the function stops early and returns ``max_distance + 1``
  as a sentinel meaning "exceeds the bound".
- ``levenshtein_similarity(a, b)``: normalized score in ``[0.0, 1.0]`` equal to
  ``1 - distance / max(len(a), len(b))``; two empty strings score ``1.0``.

Invalid input raises ``TypeError`` (wrong types) or ``ValueError`` (negative
bounds).
"""

from __future__ import annotations

__all__ = ["levenshtein_distance", "levenshtein_similarity"]


def _check_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _check_max_distance(max_distance: object) -> int | None:
    if max_distance is None:
        return None
    if isinstance(max_distance, bool) or not isinstance(max_distance, int):
        raise TypeError(
            f"max_distance must be an int or None, not {type(max_distance).__name__}"
        )
    if max_distance < 0:
        raise ValueError(f"max_distance must be >= 0, got {max_distance}")
    return max_distance


def levenshtein_distance(a: str, b: str, max_distance: int | None = None) -> int:
    """Return the Levenshtein distance between ``a`` and ``b``.

    If ``max_distance`` is provided and the exact distance exceeds it, returns
    ``max_distance + 1`` instead of the exact value. Otherwise the exact
    distance is returned.
    """
    _check_text("a", a)
    _check_text("b", b)
    bound = _check_max_distance(max_distance)

    # Keep the shorter string as the row dimension to minimise memory.
    if len(a) < len(b):
        a, b = b, a
    if bound is not None and len(a) - len(b) > bound:
        return bound + 1
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            value = min(
                previous[j] + 1,  # deletion
                current[j - 1] + 1,  # insertion
                previous[j - 1] + cost,  # substitution
            )
            current.append(value)
            if value < row_min:
                row_min = value
        if bound is not None and row_min > bound:
            return bound + 1
        previous = current

    result = previous[-1]
    if bound is not None and result > bound:
        return bound + 1
    return result


def levenshtein_similarity(a: str, b: str) -> float:
    """Return a normalized similarity in ``[0.0, 1.0]``.

    ``1.0`` means identical strings; ``0.0`` means the distance equals the
    length of the longer string. Two empty strings are considered identical.
    """
    _check_text("a", a)
    _check_text("b", b)
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein_distance(a, b) / longest
