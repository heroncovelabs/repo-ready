"""Exact Levenshtein edit distance with an optional early cutoff.

The Levenshtein distance between two strings is the minimum number of
single-character insertions, deletions and substitutions that turn one into
the other.  :func:`levenshtein_distance` computes it exactly with a two-row
dynamic programme, using O(min(len(a), len(b))) memory.

When ``max_distance`` is given the computation stops as soon as the answer is
known to exceed it: either the length difference already does, or every cell
of a completed row is above the bound (row minima never decrease, so the final
distance cannot come back under it).  In that case the function returns
``max_distance + 1`` as a sentinel meaning "greater than the bound"; any other
result is the exact distance.

:func:`normalized_similarity` maps the distance onto ``[0.0, 1.0]`` as
``1 - distance / max(len(a), len(b))``, with two empty strings scoring ``1.0``.

Inputs must be ``str``; no normalisation (case folding, Unicode composition) is
applied, so comparison is by code point.  Only the Python standard library is
used and results are fully deterministic.
"""

from __future__ import annotations

__all__ = ["levenshtein_distance", "normalized_similarity"]


def _check_text(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")


def _check_max_distance(max_distance: object) -> None:
    if max_distance is None:
        return
    if isinstance(max_distance, bool) or not isinstance(max_distance, int):
        raise TypeError(f"max_distance must be an int or None, got {type(max_distance).__name__}")
    if max_distance < 0:
        raise ValueError(f"max_distance must be non-negative, got {max_distance}")


def levenshtein_distance(a: str, b: str, *, max_distance: int | None = None) -> int:
    """Return the Levenshtein distance between ``a`` and ``b``.

    Args:
        a: First string.
        b: Second string.
        max_distance: Optional non-negative ``int`` bound.  When the exact
            distance is ``<= max_distance`` it is returned unchanged.  When it
            is greater, ``max_distance + 1`` is returned instead, and the
            computation may stop early.  ``None`` (the default) computes the
            exact distance.

    Raises:
        TypeError: If ``a`` or ``b`` is not a ``str``, or ``max_distance`` is
            neither ``None`` nor an ``int`` (``bool`` is rejected).
        ValueError: If ``max_distance`` is negative.
    """
    _check_text("a", a)
    _check_text("b", b)
    _check_max_distance(max_distance)

    if a == b:
        return 0

    # Keep ``a`` as the longer string so each row is as short as possible.
    if len(a) < len(b):
        a, b = b, a
    rows, cols = len(a), len(b)

    if max_distance is not None and rows - cols > max_distance:
        return max_distance + 1
    if cols == 0:
        return rows

    previous = list(range(cols + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i] + [0] * cols
        for j in range(1, cols + 1):
            substitution = previous[j - 1] + (char_a != b[j - 1])
            current[j] = min(previous[j] + 1, current[j - 1] + 1, substitution)
        if max_distance is not None and min(current) > max_distance:
            return max_distance + 1
        previous = current

    distance = previous[cols]
    if max_distance is not None and distance > max_distance:
        return max_distance + 1
    return distance


def normalized_similarity(a: str, b: str) -> float:
    """Return ``1 - distance / max(len(a), len(b))`` as a float in ``[0.0, 1.0]``.

    Identical strings, including two empty strings, score ``1.0``.  A string
    compared with an empty one scores ``0.0``.

    Raises:
        TypeError: If ``a`` or ``b`` is not a ``str``.
    """
    _check_text("a", a)
    _check_text("b", b)

    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein_distance(a, b) / longest
