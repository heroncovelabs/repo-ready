"""POSIX-style glob matching for repository-relative paths.

Patterns and paths are always relative and always use ``/`` as separator.

* ``*``, ``?`` and ``[...]`` match within a single path segment and never
  cross ``/``.  Like POSIX shells, they do not match a leading ``.`` unless the
  pattern segment itself starts with a literal ``.``.
* A segment that is exactly ``**`` matches zero or more whole segments, with
  the same leading-dot restriction.
* A pattern prefixed with ``!`` is a negation rule.  Rules are evaluated in
  order and the last rule that matches a path decides whether it is kept, so
  ``["src/**/*.py", "!src/gen/**"]`` keeps Python files except generated ones.

Absolute paths, ``..`` segments, empty segments, backslashes and NUL characters
are rejected with :class:`PathGlobError`.  Results are always sorted and
de-duplicated.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "filter_paths",
    "glob_match",
    "normalize_relpath",
    "parse_rule",
]

_RECURSIVE = "**"
_NEGATION = "!"
_CURRENT = "."
_PARENT = ".."
_FORBIDDEN_CHARS = frozenset("\\\x00")


class PathGlobError(ValueError):
    """Raised for malformed patterns, malformed paths or malformed records."""


def _split_segments(text: str, kind: str) -> tuple[str, ...]:
    """Validate ``text`` and split it into its non-``.`` segments."""
    if not isinstance(text, str):
        raise PathGlobError(f"{kind} must be a string, got {type(text).__name__}")
    if not text.strip():
        raise PathGlobError(f"{kind} must be a non-empty string")
    if text != text.strip():
        raise PathGlobError(f"{kind} must not have leading or trailing whitespace: {text!r}")
    if any(char in _FORBIDDEN_CHARS for char in text):
        raise PathGlobError(f"{kind} contains a backslash or NUL character: {text!r}")
    if text.startswith("/"):
        raise PathGlobError(f"{kind} must be relative, got {text!r}")

    segments: list[str] = []
    for segment in text.split("/"):
        if segment == "":
            raise PathGlobError(f"{kind} has an empty segment: {text!r}")
        if segment == _PARENT:
            raise PathGlobError(f"{kind} must not contain '..': {text!r}")
        if segment == _CURRENT:
            continue
        segments.append(segment)
    if not segments:
        raise PathGlobError(f"{kind} names no path segment: {text!r}")
    return tuple(segments)


def normalize_relpath(path: str) -> str:
    """Return ``path`` as a canonical POSIX relative path.

    ``./`` segments are dropped.  Absolute paths, ``..`` segments, empty
    segments, backslashes and paths naming nothing raise :class:`PathGlobError`.
    """
    return "/".join(_split_segments(path, "path"))


@lru_cache(maxsize=4096)
def _segment_matches(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        return False
    return fnmatchcase(name, pattern)


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head = pattern[0]
    if head == _RECURSIVE:
        for index in range(len(path) + 1):
            if _match_segments(pattern[1:], path[index:]):
                return True
            if index == len(path) or path[index].startswith("."):
                break
        return False
    if not path:
        return False
    if not _segment_matches(head, path[0]):
        return False
    return _match_segments(pattern[1:], path[1:])


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the non-negated glob ``pattern``.

    Both arguments are validated; a leading ``!`` in ``pattern`` is rejected
    here because negation is only meaningful in :func:`filter_paths`.
    """
    if isinstance(pattern, str) and pattern.startswith(_NEGATION):
        raise PathGlobError(f"pattern must not be negated here: {pattern!r}")
    pattern_segments = _split_segments(pattern, "pattern")
    path_segments = _split_segments(path, "path")
    return _match_segments(pattern_segments, path_segments)


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern, optionally negated with ``!``.

    ``pattern`` is stored in canonical form without the ``!`` prefix.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        if not isinstance(self.pattern, str):
            raise PathGlobError("pattern must be a string")
        if self.pattern.startswith(_NEGATION):
            raise PathGlobError(f"pattern must not start with '!': {self.pattern!r}")
        canonical = "/".join(_split_segments(self.pattern, "pattern"))
        object.__setattr__(self, "pattern", canonical)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern."""
        return glob_match(self.pattern, path)


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` such as ``"src/**/*.py"`` or ``"!src/gen/**"``."""
    if not isinstance(text, str):
        raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    return GlobRule(pattern=body, negated=negated)


def filter_paths(
    rules: Iterable[str | GlobRule],
    paths: Iterable[str],
) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths kept by ``rules``.

    Rules are evaluated in order; for each path the last matching rule decides.
    A path matched by no rule is dropped, and a path matched only by negated
    rules is dropped too.  Strings in ``rules`` are parsed with
    :func:`parse_rule`.  Empty ``rules`` or ``paths`` give an empty tuple.
    """
    if isinstance(rules, str) or isinstance(paths, str):
        raise PathGlobError("rules and paths must be iterables of strings, not a single string")

    parsed: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            parsed.append(rule)
        elif isinstance(rule, str):
            parsed.append(parse_rule(rule))
        else:
            raise PathGlobError(f"rule must be a string or GlobRule, got {type(rule).__name__}")

    normalized: set[str] = set()
    for path in paths:
        normalized.add(normalize_relpath(path))

    kept: list[str] = []
    for path in sorted(normalized):
        decision = False
        for rule in parsed:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            kept.append(path)
    return tuple(kept)
