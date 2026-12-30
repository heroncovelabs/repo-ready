"""POSIX-style glob matching for repository-relative paths (variant d30a-042).

Public API:

- :func:`match_path` tests one repository-relative path against one glob.
- :func:`parse_pattern` turns a raw rule line into a :class:`GlobPattern`,
  recognising a leading ``!`` as negation.
- :func:`select_paths` applies an ordered list of rules to many paths using
  gitignore-style *last matching rule wins* semantics and returns the selected
  paths sorted in code-point order without duplicates.

Glob syntax (matched one ``/``-separated segment at a time):

- ``*`` matches any run of characters within one segment, ``?`` exactly one,
  and ``[...]`` / ``[!...]`` a character class;
- a segment that is exactly ``**`` matches zero or more whole segments;
- ``**`` used inside a larger segment is malformed.

Paths and patterns must be relative POSIX paths: no leading ``/``, no empty,
``.`` or trailing segments, no backslashes or control characters.  A ``..``
segment is rejected with :class:`TraversalError`.  Malformed input raises
:class:`PathGlobError` (a ``ValueError``); wrong Python types raise
``TypeError``.  The module uses only the standard library.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "MAX_LENGTH",
    "MAX_SEGMENTS",
    "GlobPattern",
    "PathGlobError",
    "TraversalError",
    "match_path",
    "parse_pattern",
    "select_paths",
]

MAX_LENGTH = 4096
"""Longest accepted pattern or path, in characters."""

MAX_SEGMENTS = 128
"""Most ``/``-separated segments accepted in a pattern or path."""

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"


class PathGlobError(ValueError):
    """Raised for malformed patterns or paths."""


class TraversalError(PathGlobError):
    """Raised when a pattern or path contains a ``..`` segment."""


@dataclass(frozen=True)
class GlobPattern:
    """A validated rule: ``text`` is the glob body, ``negated`` flags ``!``."""

    text: str
    negated: bool = False

    def __post_init__(self) -> None:
        _check_pattern_body(self.text)
        if not isinstance(self.negated, bool):
            raise TypeError("negated must be a bool")


def parse_pattern(raw: str) -> GlobPattern:
    """Parse one rule line such as ``"src/**/*.py"`` or ``"!src/gen/*"``."""
    _check_str(raw, "pattern")
    negated = raw.startswith(_NEGATION)
    body = raw[1:] if negated else raw
    return GlobPattern(text=body, negated=negated)


def match_path(pattern: str, path: str) -> bool:
    """Return True when the whole ``path`` matches the glob ``pattern``.

    ``pattern`` must be a non-negated glob body; a leading ``!`` is rejected
    here because negation only has meaning inside :func:`select_paths`.
    """
    _check_str(pattern, "pattern")
    _check_str(path, "path")
    if pattern.startswith(_NEGATION):
        raise PathGlobError("negated pattern is only valid in select_paths")
    _check_pattern_body(pattern)
    _check_path(path)
    return _match_segments(tuple(pattern.split(_SEPARATOR)), tuple(path.split(_SEPARATOR)))


def select_paths(patterns: Sequence[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, unique paths selected by the ordered ``patterns``.

    A path is selected when the last rule that matches it is a positive rule.
    Negated rules (``!glob``) therefore re-exclude paths matched by earlier
    rules, and a later positive rule re-includes them.  Empty ``patterns`` or
    ``paths`` yield an empty tuple.
    """
    if isinstance(patterns, str) or not isinstance(patterns, Sequence):
        raise TypeError("patterns must be a sequence of str")
    if isinstance(paths, str) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of str")

    rules = [parse_pattern(raw) for raw in patterns]
    segment_rules = [(tuple(rule.text.split(_SEPARATOR)), rule.negated) for rule in rules]

    unique: set[str] = set()
    for path in paths:
        _check_path(path)
        unique.add(path)

    selected: list[str] = []
    for path in sorted(unique):
        segments = tuple(path.split(_SEPARATOR))
        included = False
        for rule_segments, negated in segment_rules:
            if _match_segments(rule_segments, segments):
                included = not negated
        if included:
            selected.append(path)
    return tuple(selected)


def _check_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")


def _check_common(value: str, name: str) -> list[str]:
    """Shared checks for patterns and paths; returns the split segments."""
    if not value:
        raise PathGlobError(f"{name} must not be empty")
    if len(value) > MAX_LENGTH:
        raise PathGlobError(f"{name} longer than {MAX_LENGTH} characters")
    for char in value:
        if char == "\\" or ord(char) < 32 or ord(char) == 127:
            raise PathGlobError(f"{name} contains a backslash or control character: {value!r}")
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{name} must be relative: {value!r}")
    segments = value.split(_SEPARATOR)
    if len(segments) > MAX_SEGMENTS:
        raise PathGlobError(f"{name} has more than {MAX_SEGMENTS} segments")
    for segment in segments:
        if segment == "..":
            raise TraversalError(f"{name} escapes the root with '..': {value!r}")
        if segment in ("", "."):
            raise PathGlobError(f"{name} has an empty or '.' segment: {value!r}")
    return segments


def _check_path(path: object) -> None:
    _check_str(path, "path")
    assert isinstance(path, str)
    _check_common(path, "path")


def _check_pattern_body(pattern: object) -> None:
    _check_str(pattern, "pattern")
    assert isinstance(pattern, str)
    if pattern == _NEGATION:
        raise PathGlobError("pattern must not be empty after '!'")
    segments = _check_common(pattern, "pattern")
    for segment in segments:
        if segment != _RECURSIVE and _RECURSIVE in segment:
            raise PathGlobError(f"'**' must be a whole segment: {pattern!r}")
        if "[" in segment and "]" not in segment[segment.index("[") + 1 :]:
            raise PathGlobError(f"unclosed '[' in pattern: {pattern!r}")


@lru_cache(maxsize=4096)
def _match_segment_tuples(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    """Dynamic programme over (pattern index, path index)."""
    memo: dict[tuple[int, int], bool] = {}

    def go(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if i == len(pattern):
            result = j == len(path)
        elif pattern[i] == _RECURSIVE:
            result = go(i + 1, j) or (j < len(path) and go(i, j + 1))
        elif j == len(path):
            result = False
        else:
            result = fnmatchcase(path[j], pattern[i]) and go(i + 1, j + 1)
        memo[key] = result
        return result

    return go(0, 0)


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    return _match_segment_tuples(pattern, path)
