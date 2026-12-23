"""Exact Levenshtein edit distance with an optional max-distance cutoff.

The distance counts the minimum number of single-character insertions,
deletions and substitutions needed to turn one string into another.  When a
``max_distance`` bound is given, computation stops as soon as the bound is
provably exceeded and ``None`` is returned instead of the exact distance.
"""

from __future__ import annotations

__all__ = ["levenshtein_distance", "levenshtein_similarity"]


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _require_bound(max_distance: object) -> int | None:
    if max_distance is None:
        return None
    if isinstance(max_distance, bool) or not isinstance(max_distance, int):
        raise TypeError(
            f"max_distance must be an int or None, got {type(max_distance).__name__}"
        )
    if max_distance < 0:
        raise ValueError(f"max_distance must be non-negative, got {max_distance}")
    return max_distance


def levenshtein_distance(
    source: str, target: str, max_distance: int | None = None
) -> int | None:
    """Return the Levenshtein distance between ``source`` and ``target``.

    If ``max_distance`` is given and the distance exceeds it, return ``None``.
    Raises ``TypeError`` for non-string inputs or a non-integer bound and
    ``ValueError`` for a negative bound.
    """
    source = _require_str("source", source)
    target = _require_str("target", target)
    bound = _require_bound(max_distance)

    if bound is not None and abs(len(source) - len(target)) > bound:
        return None
    if source == target:
        return 0

    # Iterate over the longer string so the row buffer is the shorter one.
    if len(source) < len(target):
        source, target = target, source

    previous = list(range(len(target) + 1))
    for i, source_char in enumerate(source, start=1):
        current = [i]
        for j, target_char in enumerate(target, start=1):
            cost = 0 if source_char == target_char else 1
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            )
        # Row minima never decrease, so the bound is already exceeded.
        if bound is not None and min(current) > bound:
            return None
        previous = current

    distance = previous[-1]
    if bound is not None and distance > bound:
        return None
    return distance


def levenshtein_similarity(source: str, target: str) -> float:
    """Return a similarity score in ``[0.0, 1.0]`` based on edit distance.

    The score is ``1 - distance / max(len(source), len(target))``; two empty
    strings are considered identical and score ``1.0``.
    """
    source = _require_str("source", source)
    target = _require_str("target", target)
    longest = max(len(source), len(target))
    if longest == 0:
        return 1.0
    distance = levenshtein_distance(source, target)
    assert distance is not None
    return 1.0 - distance / longest
