"""Exact Levenshtein edit distance with an optional early cutoff.

:func:`levenshtein_distance` counts the minimum number of single-character
insertions, deletions and substitutions that turn one string into another.
Given ``max_distance`` it stops as soon as the answer is known to exceed that
bound and returns ``None`` instead, which keeps fuzzy matching against long
candidate lists cheap.  :func:`levenshtein_similarity` normalises the distance
into a score in ``[0.0, 1.0]`` where ``1.0`` means the strings are identical.

Strings are compared by code point with no case folding or Unicode
normalisation, so results are fully deterministic.  Non-string inputs raise
``TypeError``; a negative ``max_distance`` raises ``ValueError``.
"""

from __future__ import annotations


def levenshtein_distance(
    source: str, target: str, *, max_distance: int | None = None
) -> int | None:
    """Return the edit distance between ``source`` and ``target``.

    When ``max_distance`` is given and the distance is larger than it,
    ``None`` is returned; otherwise the exact distance is returned.
    """
    _check_text(source, "source")
    _check_text(target, "target")
    if max_distance is not None:
        if isinstance(max_distance, bool) or not isinstance(max_distance, int):
            raise TypeError("max_distance must be an int or None")
        if max_distance < 0:
            raise ValueError("max_distance must be non-negative")

    source, target = _strip_common_affixes(source, target)
    if len(source) < len(target):
        source, target = target, source
    # The length difference is a lower bound on the distance.
    if max_distance is not None and len(source) - len(target) > max_distance:
        return None
    if not target:
        return len(source)

    previous = list(range(len(target) + 1))
    for row, source_char in enumerate(source, start=1):
        current = [row]
        for column, target_char in enumerate(target, start=1):
            substitution = previous[column - 1] + (source_char != target_char)
            current.append(min(previous[column] + 1, current[column - 1] + 1, substitution))
        # Row minima never decrease, so once every cell exceeds the bound
        # the final distance must as well.
        if max_distance is not None and min(current) > max_distance:
            return None
        previous = current

    distance = previous[-1]
    if max_distance is not None and distance > max_distance:
        return None
    return distance


def levenshtein_similarity(source: str, target: str) -> float:
    """Return ``1 - distance / max(len(source), len(target))``.

    Two empty strings are identical and score ``1.0``.
    """
    _check_text(source, "source")
    _check_text(target, "target")
    longest = max(len(source), len(target))
    if longest == 0:
        return 1.0
    distance = levenshtein_distance(source, target)
    assert distance is not None
    return 1.0 - distance / longest


def _check_text(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")


def _strip_common_affixes(source: str, target: str) -> tuple[str, str]:
    """Drop the shared prefix and suffix, which never affect the distance."""
    limit = min(len(source), len(target))
    start = 0
    while start < limit and source[start] == target[start]:
        start += 1
    end = 0
    while end < limit - start and source[-1 - end] == target[-1 - end]:
        end += 1
    return source[start : len(source) - end], target[start : len(target) - end]
