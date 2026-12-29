"""POSIX-style glob matching for repository-relative paths.

Patterns and paths are relative, ``/``-separated strings.  Matching works one
path segment at a time: ``*``, ``?`` and ``[...]`` never cross ``/``, and a
segment that is exactly ``**`` matches zero or more whole segments, so
``src/**/*.py`` matches ``src/a.py`` and ``src/x/y/a.py``.

A rule may be negated with a leading ``!``: :func:`select_paths` walks the
rules in order and the last rule that matches a path decides whether it is
kept.  A literal leading ``!`` is written as ``\\!``.

Absolute paths, empty segments, ``.`` and ``..`` segments (traversal), and NUL
characters are rejected with :class:`PathGlobError`.  Results are always
returned sorted and de-duplicated.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"
_ESCAPED_NEGATION = "\\!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules, or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it excludes matching paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        validate_pattern(self.pattern)
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a string, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must be a non-empty string")
    if "\x00" in value:
        raise PathGlobError(f"{what} must not contain NUL characters")
    if value.startswith("/"):
        raise PathGlobError(f"{what} must be relative, not absolute: {value!r}")
    return value


def _check_segments(value: str, what: str) -> tuple[str, ...]:
    segments = tuple(value.split("/"))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment: {value!r}")
        if segment in _TRAVERSAL_SEGMENTS:
            raise PathGlobError(f"{what} must not traverse with {segment!r}: {value!r}")
    return segments


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob, otherwise raise."""
    text = _check_text(pattern, "pattern")
    for segment in _check_segments(text, "pattern"):
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole path segment: {text!r}")
    return text


def validate_path(path: object) -> str:
    """Return ``path`` if it is a clean repository-relative path, otherwise raise."""
    text = _check_text(path, "path")
    _check_segments(text, "path")
    return text


def parse_rule(text: object) -> GlobRule:
    """Parse one rule string such as ``"src/**/*.py"`` or ``"!src/gen/**"``."""
    if not isinstance(text, str):
        raise PathGlobError(f"rule must be a string, not {type(text).__name__}")
    if text.startswith(_ESCAPED_NEGATION):
        return GlobRule(text[1:], negated=False)
    if text.startswith(_NEGATION):
        return GlobRule(text[1:], negated=True)
    return GlobRule(text, negated=False)


@lru_cache(maxsize=4096)
def _match_segments(patterns: tuple[str, ...], names: tuple[str, ...]) -> bool:
    if not patterns:
        return not names
    head, rest = patterns[0], patterns[1:]
    if head == _RECURSIVE:
        return any(_match_segments(rest, names[i:]) for i in range(len(names) + 1))
    if not names or not fnmatchcase(names[0], head):
        return False
    return _match_segments(rest, names[1:])


def match_path(pattern: str, path: str) -> bool:
    """Return True if the glob ``pattern`` matches the whole ``path``."""
    pattern_text = validate_pattern(pattern)
    path_text = validate_path(path)
    return _match_segments(tuple(pattern_text.split("/")), tuple(path_text.split("/")))


def select_paths(paths: Iterable[str], rules: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, unique ``paths`` kept by the ordered ``rules``.

    A path is kept when the last rule matching it is a positive rule.  Paths
    that no rule matches are dropped.
    """
    if isinstance(paths, str) or isinstance(rules, str):
        raise PathGlobError("paths and rules must be iterables of strings, not a single string")
    candidates = sorted({validate_path(path) for path in paths})
    parsed = tuple(parse_rule(rule) for rule in rules)
    kept: list[str] = []
    for path in candidates:
        keep = False
        for rule in parsed:
            if match_path(rule.pattern, path):
                keep = not rule.negated
        if keep:
            kept.append(path)
    return tuple(kept)
