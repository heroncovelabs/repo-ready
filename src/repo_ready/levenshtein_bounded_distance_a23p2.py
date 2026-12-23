"""Exact Levenshtein edit distance with an optional early cutoff.

Pure standard library.  :func:`levenshtein_distance` returns the number of
single-character insertions, deletions and substitutions needed to turn
``left`` into ``right``.  When ``max_distance`` is given the computation stops
as soon as the distance is known to exceed it, and the sentinel value
``max_distance + 1`` is returned instead of the exact distance.

:func:`similarity_score` normalises the distance to the range ``[0.0, 1.0]``:
``1 - distance / max(len(left), len(right))``, where two empty strings are
identical (score ``1.0``).
"""

from __future__ import annotations

__all__ = ["levenshtein_distance", "similarity_score"]


def _validate_text(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    return value


def _validate_max_distance(max_distance: object) -> int | None:
    if max_distance is None:
        return None
    if isinstance(max_distance, bool) or not isinstance(max_distance, int):
        raise TypeError(
            f"max_distance must be an int or None, got {type(max_distance).__name__}"
        )
    if max_distance < 0:
        raise ValueError(f"max_distance must be >= 0, got {max_distance}")
    return max_distance


def levenshtein_distance(
    left: str, right: str, *, max_distance: int | None = None
) -> int:
    """Return the Levenshtein distance between ``left`` and ``right``.

    Without ``max_distance`` the exact distance is returned.  With
    ``max_distance`` the exact distance is returned when it is at most
    ``max_distance``; otherwise ``max_distance + 1`` is returned, signalling
    "more than the limit" without computing the full distance.

    Raises :class:`TypeError` for non-string arguments or a non-int
    ``max_distance``, and :class:`ValueError` for a negative ``max_distance``.
    """
    a = _validate_text(left, "left")
    b = _validate_text(right, "right")
    limit = _validate_max_distance(max_distance)

    if a == b:
        return 0
    if limit is not None and abs(len(a) - len(b)) > limit:
        return limit + 1
    if len(a) < len(b):
        a, b = b, a
    if not b:
        distance = len(a)
        return distance if limit is None or distance <= limit else limit + 1

    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            cost = 0 if char_a == char_b else 1
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            )
        if limit is not None and min(current) > limit:
            return limit + 1
        previous = current

    distance = previous[-1]
    if limit is not None and distance > limit:
        return limit + 1
    return distance


def similarity_score(left: str, right: str) -> float:
    """Return a normalised similarity in ``[0.0, 1.0]``.

    The score is ``1 - distance / max(len(left), len(right))``; ``1.0`` means
    identical and ``0.0`` means no character alignment at all.  Two empty
    strings are identical and score ``1.0``.

    Raises :class:`TypeError` for non-string arguments.
    """
    a = _validate_text(left, "left")
    b = _validate_text(right, "right")
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein_distance(a, b) / longest
