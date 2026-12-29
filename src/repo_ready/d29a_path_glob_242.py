"""POSIX glob matching for repository-relative paths (variant d29a-242).

Patterns use ``/`` separators and are matched one segment at a time: ``*``,
``?`` and ``[...]`` never cross ``/``.  A segment that is exactly ``**``
matches zero or more path segments.  A pattern prefixed with ``!`` is a
negation rule.

:func:`select_paths` applies rules in order, gitignore-style: for each path
the last rule that matches it decides whether it is selected.  The result is
a sorted tuple of unique paths, so output never depends on input order.

Paths and patterns are validated strictly.  Absolute paths, empty segments,
``.`` segments, ``..`` (traversal) segments and NUL characters raise
:class:`PathGlobError`.  Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "match_path",
    "parse_pattern",
    "parse_rules",
    "select_paths",
]

_SEP = "/"
_RECURSIVE = "**"
_NEGATE = "!"
_TRAVERSAL = ".."
_CURRENT = "."


class PathGlobError(ValueError):
    """Raised for malformed patterns, malformed paths or wrong input types."""


@dataclass(frozen=True)
class GlobRule:
    """A validated pattern and whether it negates earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise PathGlobError(f"pattern must be a str, got {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        _validate_segments(self.pattern, kind="pattern")


def _validate_segments(text: str, *, kind: str) -> tuple[str, ...]:
    """Return the ``/``-split segments of ``text`` or raise :class:`PathGlobError`."""
    if not text:
        raise PathGlobError(f"{kind} must not be empty")
    if "\x00" in text:
        raise PathGlobError(f"{kind} must not contain NUL characters: {text!r}")
    if text.startswith(_SEP):
        raise PathGlobError(f"{kind} must be relative: {text!r}")
    segments = tuple(text.split(_SEP))
    for segment in segments:
        if segment == _TRAVERSAL:
            raise PathGlobError(f"{kind} must not traverse upwards: {text!r}")
        if segment == "":
            raise PathGlobError(f"{kind} has an empty segment: {text!r}")
        if segment == _CURRENT:
            raise PathGlobError(f"{kind} has a '.' segment: {text!r}")
    return segments


def parse_pattern(text: str) -> GlobRule:
    """Parse one rule string; a leading ``!`` marks it as a negation."""
    if not isinstance(text, str):
        raise PathGlobError(f"rule must be a str, got {type(text).__name__}")
    negated = text.startswith(_NEGATE)
    body = text[1:] if negated else text
    return GlobRule(pattern=body, negated=negated)


def parse_rules(patterns: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse an ordered iterable of rule strings into :class:`GlobRule` tuples."""
    if isinstance(patterns, (str, bytes)):
        raise PathGlobError("patterns must be an iterable of str, not a single string")
    return tuple(parse_pattern(item) for item in patterns)


@lru_cache(maxsize=4096)
def _match_segments(patterns: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    if not patterns:
        return not parts
    head, rest = patterns[0], patterns[1:]
    if head == _RECURSIVE:
        return any(_match_segments(rest, parts[i:]) for i in range(len(parts) + 1))
    if not parts:
        return False
    return fnmatchcase(parts[0], head) and _match_segments(rest, parts[1:])


def match_path(pattern: str, path: str) -> bool:
    """Return True if ``path`` matches the glob ``pattern`` (no negation)."""
    if not isinstance(pattern, str) or not isinstance(path, str):
        raise PathGlobError("pattern and path must be str")
    pattern_parts = _validate_segments(pattern, kind="pattern")
    path_parts = _validate_segments(path, kind="path")
    return _match_segments(pattern_parts, path_parts)


def select_paths(
    paths: Iterable[str],
    rules: Iterable[str | GlobRule],
) -> tuple[str, ...]:
    """Return the sorted, unique paths selected by the ordered ``rules``.

    A path is selected when the last rule matching it is a positive rule.
    Paths matched by no rule are not selected.  Rule strings are parsed with
    :func:`parse_pattern`; :class:`GlobRule` instances are used as given.
    """
    if isinstance(paths, (str, bytes)):
        raise PathGlobError("paths must be an iterable of str, not a single string")
    parsed: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            parsed.append(rule)
        else:
            parsed.append(parse_pattern(rule))
    selected: set[str] = set()
    for path in paths:
        if not isinstance(path, str):
            raise PathGlobError(f"path must be a str, got {type(path).__name__}")
        _validate_segments(path, kind="path")
        state = False
        for rule in parsed:
            if match_path(rule.pattern, path):
                state = not rule.negated
        if state:
            selected.add(path)
    return tuple(sorted(selected))
